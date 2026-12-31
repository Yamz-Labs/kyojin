"""Packed (2..8 bit) static KV store and the attention over it, for any GQA attention whose state is the static [., cap, .] store.

The format and the kernels are the 1.x quantized cache (exllamav3 CacheLayer_quant, served tree): per token, channels in groups of 32
(Hadamard-32 rotated inside the kernels), int32 bit planes + one fp16 scale per group. Decode / verify rows (T <= 16) run the split-K
flash-decoding kernels with online dequant (CUDA: qdec.cu through NVRTC on sm_80+ or the Triton split kernel; ROCm: the HIP / Triton
twins of the same tree); prefill chunks run the 1.x packed-cache prefill. At k4v4 a decode step reads ~0.30x the KV bytes of fp16
(n_kv * hd * (k_bits + v_bits) / 8 + 2 scales per 32 channels, per token), the lever at long context.

State layout (same axis-1 capacity contract as the fp16 store, so kv/live.ensure_rows, the GraphDecode recapture key and StaticKV rewind
work unchanged):
    kk [1, cap, n_kv*hd/32*k_bits] int32, vv [1, cap, n_kv*hd/32*v_bits] int32, sk / sv [1, cap, n_kv*hd/32] fp16, n = live rows
    _kvx = ("sk", "sv") (extra rows grown with kk / vv), _kvpage = 256 (cap is a whole number of pages), _kvfmt = (k_bits, v_bits)
One sequence per state: the page table [1, cap / 256] is the identity map.

Config (read when a state is first allocated, so an in-process A/B can switch it per session):
    KYOJIN_KV_BITS = "K,V" (e.g. "4,4") or "K" -> packed store; unset / "16" / "0" / "off" -> fp16 store (the default).
"""
from __future__ import annotations

import importlib
import os

from kyojin_core.backends import caps
from kyojin_core.kv.contract import KVPoolCaps
from kyojin_core.graph.exl3_block import widened
from kyojin_core.graph.gqa_block import reads_selected
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv.live import PAGE, page_ceil as page_cap

KV_CAPS = KVPoolCaps(paged=True, packed=True, light_rewind=True)

_BT = {}                                                             # (device, pages) -> the identity page table of a flat store


def _torch_mod():
    return importlib.import_module("kyojin_core.backends.torch_kv.qc_static")


def kernels():
    """(quant_writer, triton_paged): the device kernels of the store (backends/torch_kv/qc_static)"""
    return _torch_mod().kernels()


def ring_write(ctx, kq, vq, seq, T) -> None:
    """the KVWIN exact-ring write kernel"""
    _torch_mod().ring_write(ctx, kq, vq, seq, T)


def _h16(o, x):
    return o.contiguous(o.cast(x, "float16"))


def alloc(state: dict, cap: int, n_kv: int, head_dim: int, kb: int, vb: int, dev) -> None:
    cap, o = page_cap(cap), get_ops("torch")
    g = n_kv * head_dim // 32
    state["kk"] = o.zeros((1, cap, g * kb), "int32", dev)
    state["vv"] = o.zeros((1, cap, g * vb), "int32", dev)
    state["sk"] = o.zeros((1, cap, g), "float16", dev)
    state["sv"] = o.zeros((1, cap, g), "float16", dev)
    state["_kvx"], state["_kvpage"], state["_kvfmt"] = ("sk", "sv"), PAGE, (kb, vb)
    from kyojin_core.kv import kvwin
    kvwin.attach(state, n_kv, head_dim, dev)                       # KYOJIN_KVWIN=S:W: exact sink + window ring next to the pool


def _paged(state):
    cap = state["kk"].shape[1]
    if cap % PAGE:
        raise ValueError(f"packed KV cap {cap} is not a whole number of {PAGE}-row pages")
    pages = cap // PAGE
    dev = state["kk"].device
    bt = _BT.get((dev, pages))
    if bt is None:
        o = get_ops("torch")
        bt = _BT[(dev, pages)] = o.arange(0, pages, dev, o.dtype("int32")).reshape(1, pages)
    v = lambda t: t.reshape(pages, PAGE, t.shape[-1])          # a view of the store: the writers fill it in place
    return v(state["kk"]), v(state["sk"]), v(state["vv"]), v(state["sv"]), bt


def write(state: dict, k_new, v_new, n0, *, n_kv: int, head_dim: int):
    """quantize the T new rows into positions n0 .. n0 + T - 1 of the packed store; -> the paged views, the page table and seq [1] int32"""
    ext, _ = kernels()
    T = k_new.shape[0]
    qk, sk, qv, sv, bt = _paged(state)
    dev, o = state["kk"].device, get_ops("torch")
    if o.is_tensor(n0):
        seq = o.cast(o.to(n0.reshape(-1)[:1], dev), "int32")
    else:
        seq = o.zeros((1,), "int32", dev) + int(n0)                # built on the device: legal inside a graph capture
    kq = _h16(o, k_new.reshape(1, T, n_kv, head_dim))
    vq = _h16(o, v_new.reshape(1, T, n_kv, head_dim))
    ext.quant_cache_paged(kq, qk, sk, vq, qv, sv, seq, bt, PAGE, T)
    return qk, sk, qv, sv, bt, seq


def attend(state: dict, q, k_new, v_new, n0, *, n_head: int, n_kv: int, head_dim: int, scale: float | None = None, past: int | None = None):
    """write the T new rows at positions n0 .. n0 + T - 1 (n0: [1] device tensor or int), then causal attention of the T query rows over
    rows [0, n0 + T) of the packed store. q [T, n_head * hd], k_new / v_new [T, n_kv * hd] (any float dtype) -> [T, n_head * hd] fp32.
    Capture-safe for T <= 16 when n0 is a device tensor (no host sync, no shape change)."""
    _, tp = kernels()
    T, o = q.shape[0], get_ops("torch")
    kb, vb = state["_kvfmt"]
    qk, sk, qv, sv, bt, seq = write(state, k_new, v_new, n0, n_kv=n_kv, head_dim=head_dim)
    qh = _h16(o, q.reshape(1, T, n_head, head_dim))
    kw = dict(k_cache=qk, v_cache=qv, block_table=bt, cache_seqlens=seq, softmax_scale=scale, qc=(sk, sv, kb, vb), n_kv_heads=n_kv)
    if past is None and not o.is_tensor(n0):
        past = int(n0)
    if T > 16 and past is not None and 128 < head_dim <= 256:
        kw["max_kv_len"] = past
    ring = None
    if state.get("_kvwin") is not None:
        from kyojin_core.kv import kvwin
        r = state["_kvwin"]
        hn = int(state.get("n", 0)) if o.is_tensor(n0) else int(n0)      # host row count (a device n0 is the capture path: state["n"] is the host mirror)
        kq, vq = _h16(o, k_new.reshape(1, T, n_kv, head_dim)), _h16(o, v_new.reshape(1, T, n_kv, head_dim))
        ring_write(kvwin.KVWinCtx(r, r.slots), kq, vq, seq, T)       # the ring keeps filling even while it is cold
        ring = kvwin.ctx_for(state, hn, kq if T > 16 else None, vq if T > 16 else None)
        if ring is not None:
            kw["ring"] = ring
    run = tp.paged_attn_triton_decode if T <= 16 else tp.paged_attn_triton_prefill
    return o.cast(run(qh, **kw).reshape(T, n_head * head_dim), "float32")


def attend_arena(A, q, k_new, v_new, pos, *, n_head: int, n_kv: int, head_dim: int, scale: float | None = None, rows: int = 1):
    """decode rows of B sessions over the slot arena (graph/arena.py): q [B, n_head * hd], k_new / v_new [B, n_kv * hd], pos [B] (each row's length before
    this token). Row i reaches its session's own store through the address row of A.slots[i] (from the padding page, any distance) and pages bt_all[A.slots[i]];
    the write + the split-K decode run once for all rows, capture-safe (every input is a device tensor)."""
    from kyojin_core.backends.torch_static_store import StoreBase
    o, t = get_ops("torch"), A.t
    stores = tuple(StoreBase(t[k], 1 << 48) for k in ("kk", "sk", "vv", "sv"))   # graph/arena.POOL, the columns of t["tab"]
    bt = o.gather(A.bt_all, A.slots, 0)
    return _attend_batch(q, k_new, v_new, pos, stores, bt, state_fmt(t), n_head, n_kv, head_dim, scale, int(rows), A.max_kv,
                         sess=o.gather(t["tab"], A.slots, 0))


def attend_sessions(states, q, k_new, v_new, pos, *, n_head: int, n_kv: int, head_dim: int, scale: float | None = None, rows: int = 1):
    """attend_arena's launches over the separate stores of N sessions (one format), each reached through a device table of addresses; None = no table"""
    from kyojin_core.backends.torch_static_store import session_table
    views = [_paged(s) for s in states]
    stores, tab = session_table([[v[i] for v in views] for i in range(4)], q.device)
    if tab is None:
        return None
    N, pages = len(states), max(v[4].shape[1] for v in views)
    bt = _BT.get((q.device, pages, N))
    if bt is None:
        bt = _BT[(q.device, pages, N)] = max((v[4] for v in views), key=lambda b: b.shape[1]).repeat(N, 1)
    return _attend_batch(q, k_new, v_new, pos, stores, bt, states[0]["_kvfmt"], n_head, n_kv, head_dim, scale, rows, None, sess=tab)


def _attend_batch(q, k_new, v_new, pos, stores, bt, fmt, n_head, n_kv, head_dim, scale, M, max_kv, **sess):
    """M rows of each of B sessions (1 = plain decode, k + 1 = a speculative verify, causal within the rows): one write and one split-K decode"""
    ext, tp = kernels()
    o, B, (qk, sk, qv, sv) = get_ops("torch"), q.shape[0] // M, stores
    seq = o.cast(pos.reshape(-1)[::M], "int32")              # each session's length before its first row
    kq = _h16(o, k_new.reshape(B, M, n_kv, head_dim))
    vq = _h16(o, v_new.reshape(B, M, n_kv, head_dim))
    ext.quant_cache_paged(kq, qk, sk, vq, qv, sv, seq, bt, PAGE, M, **sess)
    qh = _h16(o, q.reshape(B, M, n_head, head_dim))
    out = tp.paged_attn_triton_decode(qh, qk, qv, bt, seq, qc=(sk, sv, *fmt), n_kv_heads=n_kv, softmax_scale=scale, max_kv_len=max_kv, **sess)
    return widened(out.reshape(B * M, n_head * head_dim))


def ensure(state: dict, need: int, n0: int, n_kv: int, head_dim: int, device, fmt) -> None:
    """the static store {kk, vv} with room for `need` rows, sized by LIVE length: created (fmt = (k_bits, v_bits): packed, None = fp16 [n_kv, cap, hd];
    a packed `fmt` replaces an fp16 store), else grown keeping its n0 rows"""
    from kyojin_core.kv.live import ensure_rows, lane_cap
    if fmt is not None and not is_packed(state):
        state.pop("kk", None), state.pop("vv", None)
    if "kk" not in state:
        cap = lane_cap(need, 0, state.get("max_ctx"))
        if fmt is not None:
            alloc(state, cap, n_kv, head_dim, *fmt, device)
        else:
            o, shape = get_ops("torch"), (n_kv, cap, head_dim)
            state["kk"], state["vv"] = o.zeros(shape, "float16", device), o.zeros(shape, "float16", device)
    elif state["kk"].shape[1] < need:
        ensure_rows(state, ("kk", "vv"), need, n0)


def ensure_store(state: dict, q, n0: int, need: int, n_head: int, n_kv: int, head_dim: int, *, tq: bool = True, packed: bool = True) -> None:
    """make sure `state` holds a store with room for `need` rows: KYOJIN_TQ TurboQuant store first (kv/tq_static.py), else the packed (KYOJIN_KV_BITS)
    or plain fp16 one (tq / packed False: not for this call). Callers dispatch on TQ.is_tq(state) / is_packed(state) afterwards."""
    from kyojin_core.kv import tq_static as TQ
    if tq and "kk" not in state and not TQ.is_tq(state):
        cfg = TQ.config()
        if TQ.supported(n_head, n_kv, head_dim, cfg):
            TQ.alloc(state, TQ.initial_cap(need), n_kv, head_dim, cfg, q.device)
    if TQ.is_tq(state):
        return
    fmt = None if "kk" in state or not packed else bits()
    if fmt is not None and not supported(n_kv, head_dim, q.device):
        fmt = None
    ensure(state, need, n0, n_kv, head_dim, q.device, fmt)


def attend_relbias(ap, q, k_new, v_new, tab, sinks, pos, *, n_head: int, n_kv: int, head_dim: int, ext: int, state: dict, gate=None, pf_tile=None):
    """a global (no window) relbias + sink layer on the packed static store (KYOJIN_KV_BITS), the op of every runtime that takes it; `ap` = the
    device kernel set (attn_static_qc, attn_prefill, attn_prefill_lr): rows written packed at their positions; T <= 8 with device positions:
    grouped split-K over the packed rows (capture-safe, gate in the combine); prefill: rows [0, pos0 + T) dequantised to fp16 once
    (kv/qc_sparse.dequant), then the fp16 flash kernel (a factored bias, R @ tbl: the low-rank kernel). -> fp32 [T, nh * hd]"""
    from kyojin_core.kv import qc_sparse
    o = get_ops("torch")
    T = q.shape[0]
    capturing = caps.capturing()
    dec = T <= 8 and o.is_tensor(pos) and caps.on_accel(pos)
    pos0 = need = None
    if not capturing:
        pos0 = int(pos.reshape(-1)[0]) if o.is_tensor(pos) else int(pos[0] if isinstance(pos, (list, tuple)) else pos)
        need = pos0 + T
        ensure(state, need, state.get("n", 0), n_kv, head_dim, q.device, bits())
    lr = tab if hasattr(tab, "materialize") else None
    if dec:
        write(state, k_new, v_new, pos.reshape(-1), n_kv=n_kv, head_dim=head_dim)
        tb = lr.materialize() if lr is not None else tab
        a = ap.attn_static_qc(q.reshape(T, n_head, head_dim), state, tb, sinks, pos.reshape(-1), ext, gate=gate)
    else:
        write(state, k_new, v_new, pos0, n_kv=n_kv, head_dim=head_dim)
        K, V = qc_sparse.dequant(state, need, n_kv=n_kv, head_dim=head_dim)
        qh = q.reshape(T, n_head, head_dim).half().contiguous()
        if lr is not None:
            a = ap.attn_prefill_lr(qh, K, V, lr.R, lr.tbl, sinks.float().contiguous(), pos0, 0, False, 0, ext)       # its own tile: 128 rows cost 45x 32 (sm_86, 8K chunk)
        else:
            a = ap.attn_prefill(qh, K, V, None if tab is None else tab.contiguous(), sinks.float().contiguous(), pos0, 0, False, 0, ext, **(pf_tile or {}))
        a = a.float().reshape(T, n_head * head_dim)
        if gate is not None:
            a = a * gate.float().reshape(T, n_head * head_dim).sigmoid()
    if not capturing:
        state["n"] = need
    return a.float().reshape(T, n_head * head_dim)


def gqa_static(state: dict, q, k_new, v_new, pos, *, n_head: int, n_kv: int, head_dim: int, allow=None):
    """the whole op on a packed state (allocated / grown by live length here): any backend whose attn_gqa state is a plain dict.
    allow (a QSA / kpool selection: PoolRows, a list of them, or a bool mask [T, N]): attention over the selected rows only
    (kv/qc_rows.py), the new rows written to the packed store first."""
    T = q.shape[0]
    n0 = int(state.get("n", 0))
    need = n0 + T
    ensure(state, need, n0, n_kv, head_dim, q.device, bits())
    p0 = pos if get_ops("torch").is_tensor(pos) and caps.on_accel(pos) else n0
    if allow is None:
        a = attend(state, q, k_new, v_new, p0, n_head=n_head, n_kv=n_kv, head_dim=head_dim)
    else:
        from kyojin_core.kv import qc_rows
        write(state, k_new, v_new, p0, n_kv=n_kv, head_dim=head_dim)
        a = qc_rows.attend_sel(state, q, n0, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim)
    if not caps.capturing():
        state["n"] = need
    return a


def bits():
    """(k_bits, v_bits) from KYOJIN_KV_BITS, or None for the fp16 store"""
    s = os.environ.get("KYOJIN_KV_BITS", "").strip().lower()
    if s in ("", "0", "16", "off", "fp16", "none"):
        return None
    p = [int(x) for x in s.replace("/", ",").split(",") if x.strip()]
    kb, vb = p[0], (p[1] if len(p) > 1 else p[0])
    if not (2 <= kb <= 8 and 2 <= vb <= 8):
        raise ValueError(f"KYOJIN_KV_BITS={s!r}: bits must be 2..8 (or 16 = fp16)")
    return kb, vb


def supported(n_kv: int, head_dim: int, dev) -> bool:
    return head_dim > 0 and head_dim % 32 == 0 and head_dim <= 512 and caps.on_accel(dev)


def is_packed(state) -> bool:
    return isinstance(state, dict) and "_kvfmt" in state


def state_fmt(t):
    """(k bits, v bits) of an arena KV (the planes per 32-value group: kk words = g * kb)"""
    return t["_fmt"]


def kv_bytes_per_token(n_kv: int, head_dim: int, kb: int, vb: int) -> int:
    g = n_kv * head_dim // 32
    return g * 4 * (kb + vb) + g * 2 * 2


def check_graph(graph, backend=None) -> list:
    """load-time gate of KYOJIN_KV_BITS (graph_engine.load_pack): a full-attention attn_gqa layer (no window / sinks) the packed store
    cannot hold raises ValueError here, never per request. Windowed / sink layers keep the fp16 store (returned as notes).
    No-op when KYOJIN_KV_BITS is off or the backend has no packed attention (no QcAttnMixin)."""
    kv = bits()
    if kv is None or (backend is not None and not isinstance(backend, QcAttnMixin)):
        return []
    notes, bad = [], []
    for n in getattr(graph, "nodes", ()):
        if n.block != "attn_gqa":
            continue
        p = n.params
        hd, nkv = int(p.get("head_dim") or 0), int(p.get("n_kv") or 0)
        if p.get("window") or "sinks" in n.weights:
            notes.append(f"{n.id}: window / sinks -> fp16 KV")
        elif not (hd > 0 and hd % 32 == 0 and hd <= 512 and nkv > 0):
            bad.append(f"{n.id} (n_kv {nkv}, head_dim {hd})")
    if bad:
        raise ValueError(f"KYOJIN_KV_BITS={kv[0]},{kv[1]}: the packed KV cache needs head_dim % 32 == 0 and <= 512 on every full-attention "
                         f"layer; {len(bad)} layer(s) cannot be held: {', '.join(bad[:4])}{' ...' if len(bad) > 4 else ''}. "
                         f"Serve this model with KYOJIN_KV_BITS unset (or --k-bits 16).")
    return notes


def relbias_ok(state, n_kv: int, head_dim: int, q) -> bool:
    """a global (no window) relbias + sink layer runs on the packed store (attend_relbias): already packed, or a fresh
    state while KYOJIN_KV_BITS asks for it and the layout fits its Triton tiles (accelerator, head_dim caps.tile_width)"""
    if is_packed(state):
        return True
    return (state.get("kk") is None and caps.on_accel(q) and caps.tile_width(head_dim) and bits() is not None
            and supported(n_kv, head_dim, q.device))


def default_skip(graph) -> str:
    """why a runtime's DEFAULT packed store (graph_engine.apply_kv_default) does not serve this graph ("" = it does). A caller's
    KYOJIN_KV_BITS is never second-guessed here."""
    full, sel = 0, 0
    for n in getattr(graph, "nodes", ()):
        p = n.params
        if n.block == "attn_gqa" and not p.get("window") and "sinks" not in n.weights:
            full += 1
            sel += len(getattr(n, "ins", ())) > 4                       # q, k, v, pos [, allow]
    if not full:
        return "no full-attention GQA layer"
    if sel:
        return f"{sel} selection-sparse attention layer(s): only the selected rows are read"
    return ""


class QcAttnMixin:
    """attn_gqa on the packed static store when KYOJIN_KV_BITS asks for it (GPU tensors, no window / sinks, head_dim % 32 == 0), with or
    without an `allow` selection (QSA / kpool indexers: kv/qc_rows.py); every other call goes to the next class. A packed state never
    reaches the next class (it would read the bit-plane words as an fp16 store). Mix it before the reference:
    `class B(QcAttnMixin, ..., TorchRef)`. Load-time layout gate: check_graph."""

    def kv_dense_store(self):
        """no packed (KYOJIN_KV_BITS) or TurboQuant (KYOJIN_TQ) store: the tree verify mask applies"""
        from kyojin_core.kv import tq_static as TQ
        return bits() is None and TQ.config() is None

    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        if state is not None and is_packed(state):
            if window or sinks is not None:
                raise ValueError("packed KV state on a windowed / sink attention call (check_graph keeps those layers fp16)")
            return gqa_static(state, q, k_new, v_new, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, allow=allow)
        if state is not None and not window and sinks is None and caps.on_accel(q) and \
                ("k" not in state and "kk" not in state and bits() is not None and supported(n_kv, head_dim, q.device)):
            return gqa_static(state, q, k_new, v_new, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, allow=allow)
        if window and state is not None and sinks is None and "k" not in state and not state.get("_ring") and caps.on_accel(q):
            from kyojin_core.backends import window_rows
            y = window_rows.attend(self, q, k_new, v_new, pos, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, window=window, state=state)
            if y is not None:
                return y
            o = get_ops("torch")
            if o.dtype_of(k_new) == "float32":                        # the first rows set a ring's dtype: fp16 as every full layer, whatever the hidden stream
                k_new, v_new = o.cast(k_new, "float16"), o.cast(v_new, "float16")
        return super().attn_gqa(q, k_new, v_new, pos, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, window=window, sinks=sinks, state=state)

    def attn_gqa_batch(self, q, k_new, v_new, pos, allow=None, **kw):
        """one decode row of each of N sessions in one launch (graph/batch); None = the per-session loop"""
        from kyojin_core.backends.torch_static_store import sessions_row
        return sessions_row(self, q, k_new, v_new, pos, allow, **kw)
    attn_gqa_batch.arena, attn_gqa_batch.arena_rows = True, 16      # the most `attend_arena` takes (q_len <= 16)
    attn_gqa_batch.arena_window = lambda be: True
    attn_gqa_batch.arena_selected = lambda be, p: reads_selected(p)


try:                                                                  # speculative rewind of a packed state: move n back (rows past n are dead)
    from kyojin_core.spec.state_iface import CounterKV, register as _register_kind

    class PackedKV(CounterKV):
        name = "packed_kv"
        caps = KV_CAPS

        def matches(self, state):
            return is_packed(state)

        def cut(self, state, n):
            from kyojin_core.kv import kvwin
            kvwin.note_rewind(state, int(state.get("n", 0)), n)
            state["n"] = n

    _register_kind(PackedKV())
except ImportError:
    pass
