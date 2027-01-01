# SPDX-License-Identifier: MIT
"""Block drafter that reads the target's latent MLA K/V (the DFly2 layout, bound by config keys `draft.*` and the pack's `dfly.*` tensors).

One pass drafts a block of Q tokens from [anchor, mask x (Q - 1)]:
  - the anchor's embedding is fused with the target's final hidden state of the last committed row (also added, under its own gates, to the
    next two rows);
  - dense gated-MLA layers, each over the key rows the target's layer `draft.kv_layers[i]` holds (read only) plus the block's own causal
    rows, both through the draft layer's own up-projection;
  - slot by slot, the target's output head plus a low-rank correction keyed by the previous token picks the token, and a confidence
    head scores it.
The head keeps no K/V of its own and writes nothing into the target's. Drafts are verified by the target, so it can only change speed.
A pass runs only the block rows it drafts (the block is causal: row j reads rows 0 .. j).
Differs from the reference in one way: a layer attends every committed key, not the positions the target's indexer selected (the same set
while the context is no longer than the indexer's top-k), so the pass grows with the context. `draft.key_window` / KYOJIN_DRAFT_KEY_WINDOW
(rows, 0 = every key, the default) bounds it to the last rows. Reference: transformers / exllamav3 hy_v4 DFly2.1."""
from __future__ import annotations

import math

import weakref

import numpy as np

from kyojin_core import settings
from kyojin_core._env import env_int
from kyojin_core.backends import caps, draft_attn as DA
from kyojin_core.backends.draft_attn import _get_merge_with_own, _merge_block_size, _triton_ok  # noqa: F401  (read here by name)
from kyojin_core.engine.sampler_params import law
from kyojin_core.engine.state_iface import DraftHeadIface
from kyojin_core.graph.mla_state import key_rows
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import _version as _weight_version
from kyojin_core.kv import mla_q8 as MQ
from kyojin_core.spec.heads.context_drafter import ContextDrafter, RankedDrafts, TracedPasses

KEEP = 32                                     # hidden rows kept, so a rewind of a few rows still has its anchor state
_FLOAT_DTYPES = ("float32", "float16", "bfloat16")
_QHEAD_SPARE = 1 << 30


def rms(o, x, w, eps):
    """RMSNorm in fp32"""
    return o.rms32(x, o.cast(w, "float32"), eps)


def mm(o, a, m):
    """a @ m.T in the weight's dtype, fp32 out"""
    return o.cast(o.linear(o.cast(a, o.dtype_of(m)), m), "float32")


def rope_pairs(o, x, pos, base, cs=None):
    """x [..., T, d] rotated on adjacent channel pairs at positions pos [T] (fp32); reuses cs = (cos, sin) when provided"""
    if cs is None:
        dev = o.device_of(x)
        step = o.cast(o.arange(0, x.shape[-1] // 2, dev), "float32") * (2 / x.shape[-1])
        ang = o.cast(pos, "float32")[:, None] / o.exp(step * math.log(base))
        c, s = o.cos(ang), o.sin(ang)
    else:
        c, s = cs
    a, b = o.cast(x[..., 0::2], "float32"), o.cast(x[..., 1::2], "float32")
    return o.stack((a * c - b * s, a * s + b * c), -1).reshape(x.shape)


def _view_sig(v):
    k_buf, ks = v[1], v[2]
    ks_sig = None if ks is None else (ks.data_ptr(), tuple(ks.shape), tuple(ks.stride()), ks.dtype)
    return (k_buf.data_ptr(), tuple(k_buf.shape), tuple(k_buf.stride()), k_buf.dtype, ks_sig)


def _silu_mul(o, g, u):
    y = o.silu_mul(g, u) if hasattr(o, "silu_mul") else None
    return o.silu(g) * u if y is None else y


class SharedKvState:
    def __init__(self):
        self.n_ctx, self.h, self.trunk = 0, None, None
        self.anchored = False                  # n_ctx is an absolute position (a lane that joins at a prefix hit starts counting at 0)


class SharedKvHead(TracedPasses, RankedDrafts, DraftHeadIface):
    drafter_name = "mtp"
    CANDIDATES = 8                             # of a slot of a ranked draft (spec/draft_rank): the best by the drafter, one of them picked with the noise
    OPS = "torch"
    taps = ("hidden",)
    MAX_GRAPHS = 8
    MAX_GRAPHS_CEIL = 32
    _users = None

    def add_user(self, drafter) -> None:
        if self._users is None:
            self._users = weakref.WeakSet()
        self._users.add(drafter)

    def graph_cap(self) -> int:
        return max(self.MAX_GRAPHS, min(2 * len(self._users or ()), self.MAX_GRAPHS_CEIL))

    def __init__(self, cfg: dict, weights, device=None, kind: str = "torch", be=None):
        self.cfg, self.OPS, self.be = cfg, kind, be
        self.layers = [int(i) for i in cfg["draft.kv_layers"]]
        self.block = int(cfg["draft.slots"])                              # drafts of one pass
        self.mask_id = int(cfg["draft.mask_token_id"])
        self.eps = float(cfg["draft.eps"])
        self.rank_dim = int(cfg["attention.kv_lora_rank"])
        self.rope_base = float(cfg["rope.freq_base"])
        heads = cfg["attention.head_count"]
        self.heads = [int(heads[i] if isinstance(heads, list) else heads) for i in self.layers]
        self.P = int(cfg["rope.dimension_count"])
        self.key_window = env_int("KYOJIN_DRAFT_KEY_WINDOW", int(cfg.get("draft.key_window", 0)), lo=0)    # committed rows attended, 0 = all
        w = lambda name: self._tensor(weights, name, device)
        self.emb, self.lm = w("embed.weight"), w("head.weight")
        self.vocab = int(getattr(self.lm, "shape", self.emb.shape)[0])    # a bound EXL3 linear shows no shape
        o = get_ops(kind)
        self.compile_on, self.ranks = o.TRACES, not o.TRACES       # a traced pass drafts its top-1 (_rank_inputs reads torch generators)
        self.dev = o.device_of(self.emb)
        self.f = {k: w(f"dfly.fusion.{k}") for k in ("enorm.weight", "hnorm.weight", "proj.weight", "gate", "gate1", "gate2")}
        names = ("input_norm", "attn.q_a", "attn.q_a_norm", "attn.q_b", "attn.kv_a", "attn.kv_a_norm", "attn.kv_b", "attn.gate", "attn.o",
                 "attn.post_norm", "ffn_norm", "mlp.gate", "mlp.up", "mlp.down")
        self.L = [dict({n: w(f"dfly.{i}.{n}.weight") for n in names}, sinks=w(f"dfly.{i}.attn.sinks")) for i in range(len(self.layers))]
        self.tail = {n: w(f"dfly.{n}") for n in ("final_norm.weight", "lc.hidden_norm.weight", "lc.embed_norm.weight", "lc.gate.weight",
                                                  "lc.up.weight", "lc.down.weight", "lc.out.weight", "lc.slot_scale", "conf.weight", "conf.bias")}
        # Fast-path caches (zero-overhead fallback when weights are mutated or outside accelerator)
        self._dt = self._infer_compute_dtype(o)
        self._rope_freqs: dict = {}
        self._rope_tbl: dict = {}
        self._nw: dict = {}
        self._up_cache: dict = {}
        self._mask_cache: dict = {}
        self._cur_cs = None
        self._qhead = None
        self._dvocab = self.vocab
        self._lc_out = None
        self._has_triton = None
        self._g = None
        self._g_pool = None
        self._capt = None

    def _infer_compute_dtype(self, o) -> str:
        probe = self.L[0]["mlp.gate"] if self.L else self.emb
        if o.is_tensor(probe):
            dt = o.dtype_of(probe)
            if dt in _FLOAT_DTYPES:
                return dt
        if o.is_tensor(self.emb):
            dt = o.dtype_of(self.emb)
            if dt in _FLOAT_DTYPES:
                return dt
        return "float32"

    def _tensor(self, weights, name, device):
        t = weights(name)
        if t is None:
            raise KeyError(f"shared-KV draft head: the pack lacks {name}")
        return t if device is None else get_ops(self.OPS).to(t, device)

    # ---- caches & fast primitives
    def _norm_w(self, o, w):
        key = id(w)
        ver = _weight_version(w)
        hit = self._nw.get(key)
        if hit is not None and hit[0] is w and hit[1] == ver:
            return hit[2]
        wf = o.contiguous(o.cast(w, "float32"))
        if o.TRACES:
            o.eval(wf)                             # a constant of every compiled pass
        if o.TRACES or not (o.is_tensor(w) and o.capturing(w)):
            self._nw[key] = (w, ver, wf)
        return wf

    def _rms(self, o, x, w):
        return o.rms32(x, self._norm_w(o, w), self.eps)

    def _rope_freqs_of(self, o, dev, d: int):
        key = (str(dev), int(d), self.rope_base)
        freqs = self._rope_freqs.get(key)
        if freqs is None:
            step = o.cast(o.arange(0, d // 2, dev), "float32") * (2.0 / d)
            freqs = o.exp(step * math.log(self.rope_base))
            self._rope_freqs[key] = freqs
        return freqs

    def _ensure_rope(self, o, dev, d: int, need: int):
        if d <= 0:
            return None
        key = (str(dev), int(d), self.rope_base)
        tbl = self._rope_tbl.get(key)
        if tbl is not None and tbl[0].shape[0] >= need:
            return tbl
        cap = max(4096, 1 << max(0, int(need) - 1).bit_length())
        if tbl is not None:
            cap = max(cap, int(tbl[0].shape[0]) * 2)
        freqs = self._rope_freqs_of(o, dev, d)
        pos = o.cast(o.arange(0, cap, dev), "float32")
        ang = pos[:, None] / freqs[None, :]
        tbl = (o.cos(ang), o.sin(ang))
        self._rope_tbl[key] = tbl
        return tbl

    def _rope_cs(self, o, pos, dev, d: int):
        if d <= 0:
            return None
        key = (str(dev), int(d), self.rope_base)
        tbl = self._rope_tbl.get(key)
        capturing = o.is_tensor(pos) and o.capturing(pos)
        if tbl is not None and capturing:
            return tbl[0][pos], tbl[1][pos]
        if not capturing:
            if o.is_tensor(pos):
                n_pos = int(pos.numel()) if hasattr(pos, "numel") else int(pos.size)
                need = int(pos.max().item()) + 1 if n_pos else 0
            else:
                need = max((int(p) for p in pos), default=-1) + 1
            if tbl is None or need > int(tbl[0].shape[0]):
                tbl = self._ensure_rope(o, dev, d, max(1, need))
            return tbl[0][pos], tbl[1][pos]
        freqs = self._rope_freqs_of(o, dev, d)
        ang = o.cast(pos, "float32")[:, None] / freqs[None, :]
        return o.cos(ang), o.sin(ang)

    def _rope_apply(self, o, x, pos, cs):
        c, s = cs
        if x.ndim == 3:
            c, s = c[:, None, :], s[:, None, :]
        return rope_pairs(o, x, pos, self.rope_base, cs=(c, s))

    def _kv_b_views(self, kv_b, H: int, nope: int, R: int):
        key = id(kv_b)
        ver = _weight_version(kv_b)
        hit = self._up_cache.get(key)
        if hit is not None and hit[0] is kv_b and hit[1] == ver and hit[2] == (H, nope, R):
            return hit[3], hit[4]
        up = kv_b.reshape(H, -1, R)
        up_k, up_v_t = up[:, :nope], up[:, nope:].swapaxes(-1, -2)
        self._up_cache[key] = (kv_b, ver, (H, nope, R), up_k, up_v_t)
        return up_k, up_v_t

    def _causal_mask(self, o, T: int, dev):
        key = (str(dev), int(T))
        m = self._mask_cache.get(key)
        if m is None:
            r = o.arange(0, T, dev)
            m = r[None] > r[:, None]
            self._mask_cache[key] = m
        return m

    def _lin(self, o, a, w, out_dtype=None):
        """a @ w.T routed through backend quantized / block_exp linears when available, staying in compute dtype unless out_dtype is set."""
        od = self._dt if out_dtype is None else out_dtype
        be = self.be
        if be is not None:
            lc = getattr(be, "linear_cast", None) if self.OPS == "torch" else None
            if lc is not None:
                a_dt = o.dtype_of(a) if o.is_tensor(a) else None
                w_dt = o.dtype_of(w) if (o.is_tensor(w) and o.dtype_of(w) in _FLOAT_DTYPES) else self._dt
                xr = o.dtype(w_dt) if (a_dt == "float32" and w_dt != "float32") else None
                if a_dt is not None and a_dt != w_dt and xr is None and w_dt in _FLOAT_DTYPES:
                    a = o.cast(a, w_dt)
                return lc(a, weight=w, xround=xr, out_dtype=o.dtype(od))
            lin = getattr(be, "linear", None)
            if lin is not None:
                w_dt = o.dtype_of(w) if (o.is_tensor(w) and o.dtype_of(w) in _FLOAT_DTYPES) else self._dt
                y = lin(o.cast(a, w_dt), weight=w)
                return y if o.dtype_of(y) == od else o.cast(y, od)
        w_dt = o.dtype_of(w)
        y = o.linear(o.cast(a, w_dt), w)
        return y if o.dtype_of(y) == od else o.cast(y, od)

    def _ensure_qhead(self, o, ref=None):
        if self._qhead is not None or self.be is None:
            return self._qhead or None
        if ref is not None and o.is_tensor(ref) and o.capturing(ref):
            return None
        q8_fn = getattr(self.be, "draft_head_q8", None)
        q8_log = getattr(self.be, "draft_head_logits", None)
        if q8_fn is None or q8_log is None or not o.is_tensor(self.lm) or not caps.on_accel(self.lm):
            self._qhead = False
            return None
        if o.dtype_of(self.lm) not in ("bfloat16", "float16") or int(self.lm.shape[1]) % 64 != 0:
            self._qhead = False
            return None
        V, D = int(self.lm.shape[0]), int(self.lm.shape[1])
        hs_cache = getattr(self.be, "_head_screen", None)
        has_screen = False
        if isinstance(hs_cache, dict):
            k0 = ((self.lm.data_ptr(), _weight_version(self.lm), tuple(self.lm.shape), self.lm.dtype, self.lm.device), ("screen", V))
            ent = hs_cache.get(k0)
            has_screen = ent is not None and ent[1] is not None
        if not has_screen and caps.alloc_free_bytes(self.lm.device) < V * D + _QHEAD_SPARE:
            self._qhead = False
            return None
        q = q8_fn(self.lm, V, bits=4)
        if q is not None:
            from kyojin_core.spec.heads.draft_vocab import cut_rows
            cut_fn = getattr(self.be, "draft_head_rows", None)
            n_cut = cut_rows(V)
            lc_out = self.tail.get("lc.out.weight")
            if cut_fn is not None and n_cut and o.is_tensor(lc_out) and int(lc_out.shape[0]) == V:
                q_cut = cut_fn(q, n_cut)
                if q_cut is not None:
                    q, self._dvocab, self._lc_out = q_cut, n_cut, lc_out[:n_cut]
        self._qhead = q if q is not None else False
        return self._qhead or None

    def _lm_logits(self, o, flat):
        if self.be is not None:
            qh = self._ensure_qhead(o, flat)
            if qh is not None:
                return o.cast(self.be.draft_head_logits(o.cast(flat, self._dt), qh), "float32")
            lm_fn = getattr(self.be, "lm_head", None)
            if lm_fn is not None:
                return o.cast(lm_fn(o.cast(flat, self._dt), vocab=self.vocab, softcap=0.0, weight=self.lm), "float32")
        return self._lin(o, flat, self.lm, out_dtype="float32")

    def _mla_splitk_ok(self, i: int, k_buf, ks) -> bool:
        if self.OPS != "torch" or self._dt not in ("float16", "bfloat16"):
            return False
        if self._has_triton is None:
            self._has_triton = _triton_ok()
        if not self._has_triton or not caps.on_accel(k_buf):
            return False
        if k_buf.ndim != 2 or int(k_buf.shape[1]) != self.rank_dim + self.P or int(k_buf.stride(1)) != 1:
            return False
        if self.key_window > 0 and ks is not None:
            return False
        return DA.latent_row_ok(self.heads[i], self.rank_dim, self.P, self._dt, k_buf, ks)

    def _mla_partials(self, q_j, k_buf, ks, kv_pos, scale: float, R: int):
        """Committed KV split-K partials (pm, pl, pa) over [0, kv_pos + 1) (or last key_window rows); zero cast, zero dequant, capture-safe.
        The block rows of a session share their position, so T x H heads of one row give the same partials and a program that reads 64 heads
        stages each key once for two block rows."""
        T, H = q_j.shape[0], q_j.shape[1]
        pm, pl, pa = DA.latent_partials(q_j.reshape(1, T * H, -1), k_buf, ks, kv_pos[:1], scale, R, self.key_window)
        return pm.reshape(T, H, -1), pl.reshape(T, H, -1), pa.reshape(T, H, *pa.shape[2:])

    def _graph_ok(self) -> bool:
        if not settings.shared_kv_graph():
            return False
        if self._capt is None:
            o = get_ops(self.OPS)
            safe = getattr(self.be, "capture_safe", None)
            self._capt = bool(not o.TRACES and caps.on_accel(self.dev) and caps.current().accel and caps.expandable_active()
                              and (safe() if callable(safe) else True))
        return self._capt

    # ---- state
    def new_state(self) -> SharedKvState:
        return SharedKvState()

    def _evict_trunk_graphs(self, trunk) -> None:
        if not self._g or trunk is None:
            return
        state = getattr(trunk, "state", None)
        if not isinstance(state, dict):
            return
        ptrs = set()
        for li in self.layers:
            kv = state.get(f"kv{li}")
            if isinstance(kv, dict):
                for name in ("k", "ks"):
                    t = kv.get(name)
                    if t is not None and hasattr(t, "data_ptr"):
                        ptrs.add(t.data_ptr())
        if not ptrs:
            return
        for k in [k for k in self._g if any(sig[0] in ptrs or (sig[4] is not None and sig[4][0] in ptrs) for sig in k[7])]:
            del self._g[k]

    def clear(self, st) -> None:
        self._evict_trunk_graphs(st.trunk)
        st.n_ctx, st.h, st.anchored = 0, None, False

    def truncate(self, st, c: int) -> None:
        drop = st.n_ctx - int(c)
        if drop > 0:
            st.h = None if st.h is None or drop >= st.h.shape[0] else st.h[:-drop]
            st.n_ctx = int(c)

    def observe(self, st, taps, pos0=None) -> None:
        o, n = get_ops(self.OPS), int(taps.shape[0])
        p0 = st.n_ctx if pos0 is None else int(pos0)
        keep = o.own_copy(taps[-KEEP:])                                    # graph outputs are static buffers
        if st.h is not None and p0 == st.n_ctx and keep.shape[0] < KEEP:
            keep = o.concat((st.h, keep))[-KEEP:]
        st.h, st.n_ctx, st.anchored = keep, p0 + n, st.anchored or pos0 is not None

    def warm(self, n_taps: int, depth: int) -> None:
        """Precompute RoPE table, fp32 norm/sink weights, causal masks, and (on GPU) quantized head / block_exp linears."""
        o = get_ops(self.OPS)
        Q = max(1, min(int(depth), self.block))
        self._ensure_rope(o, self.dev, self.P, 4096)
        for s in range(1, Q + 1):
            self._causal_mask(o, s, self.dev)
        for k in ("enorm.weight", "hnorm.weight", "gate", "gate1", "gate2"):
            self._norm_w(o, self.f[k])
        for i, layer in enumerate(self.L):
            for k in ("input_norm", "attn.q_a_norm", "attn.kv_a_norm", "attn.post_norm", "ffn_norm", "sinks"):
                self._norm_w(o, layer[k])
            self._kv_b_views(layer["attn.kv_b"], self.heads[i],
                             int(layer["attn.q_b"].shape[0]) // self.heads[i] - self.P, self.rank_dim)
        for k in ("final_norm.weight", "lc.hidden_norm.weight", "lc.embed_norm.weight", "lc.slot_scale", "conf.bias"):
            self._norm_w(o, self.tail[k])
        if caps.on_accel(self.dev) and self.be is not None:
            self._ensure_qhead(o)
            dt = self._dt
            with o.nograd():
                for w in [self.f["proj.weight"], *(layer[k] for layer in self.L for k in ("attn.q_a", "attn.q_b", "attn.kv_a", "attn.gate", "attn.o", "mlp.gate", "mlp.up", "mlp.down")),
                          self.tail["lc.gate.weight"], self.tail["lc.up.weight"], self.tail["lc.down.weight"], self.tail["lc.out.weight"], self.tail["conf.weight"]]:
                    if o.is_tensor(w) and w.ndim == 2:
                        self._lin(o, o.zeros((Q, int(w.shape[1])), dt, self.dev), w, out_dtype=dt)

    # ---- the pass
    def _keys(self, st, i: int, pos: int):
        """(latent [L, R], roped key [L, P]) of the target layer: the committed rows, the last key_window of them when set (only those are
        read or cast); None when its store cannot be read so"""
        state = st.trunk.state.get(f"kv{self.layers[i]}") if st.trunk is not None else None
        k = key_rows(state)
        if k is None or int(k.shape[0]) < pos:
            return None
        o = get_ops(self.OPS)
        lo = max(0, pos - self.key_window) if self.key_window else 0
        k = k[lo:pos]
        if MQ.is_q8(state):                                                 # int8 codes: rows read back through their group scales
            if int(state["ks"].shape[0]) < pos:
                return None
            k = MQ.dequant(k, state["ks"][lo:pos], *state["_q8"], "float32")
        return o.cast(k[:, :self.rank_dim], "float32"), o.cast(k[:, self.rank_dim:], "float32")

    def _key_views(self, st, i: int, pos: int):
        """Zero-copy raw KV view ("view", k_buf, ks | None, lo, end_pos, q8_meta | None, None) of target layer i; None if unavailable."""
        state = st.trunk.state.get(f"kv{self.layers[i]}") if st.trunk is not None else None
        k = key_rows(state)
        if k is None or int(k.shape[0]) < pos:
            return None
        lo = max(0, pos - self.key_window) if self.key_window else 0
        if MQ.is_q8(state):
            ks = state.get("ks")
            if ks is None or int(ks.shape[0]) < pos:
                return None
            return ("view", k, ks, lo, pos, state["_q8"], None)
        return ("view", k, None, lo, pos, None, None)

    def _layer(self, i: int, x, keys, pos):
        """one draft layer over x [N * Q, D] fp32: the Q block rows of each of N sessions (keys[j] = session j's committed keys or raw view) at
        positions pos [N * Q]; a row sees its session's committed keys and block rows up to itself. Projections and MLP run once for all sessions."""
        o = get_ops(self.OPS)
        w, H, R, P, N, dt = self.L[i], self.heads[i], self.rank_dim, self.P, len(keys), self._dt
        TN, dev = x.shape[0], o.device_of(x)
        T = TN // N
        cs = self._cur_cs
        if cs is None or cs[0].shape[0] != TN:
            cs = self._rope_cs(o, pos, dev, P)
        h = self._rms(o, x, w["input_norm"])
        qa = self._rms(o, self._lin(o, h, w["attn.q_a"], out_dtype=dt), w["attn.q_a_norm"])
        q = self._lin(o, qa, w["attn.q_b"], out_dtype=dt).reshape(TN, H, -1)
        nope = q.shape[-1] - P
        kva = self._lin(o, h, w["attn.kv_a"], out_dtype=dt)
        own_lat_f = self._rms(o, kva[:, :R], w["attn.kv_a_norm"])
        own_lat_dt = own_lat_f if o.dtype_of(own_lat_f) == dt else o.cast(own_lat_f, dt)
        own_kpe = o.cast(self._rope_apply(o, kva[:, R:R + P], pos, cs), dt) if P > 0 else None
        up_k, up_v_t = self._kv_b_views(w["attn.kv_b"], H, nope, R)
        up_dt = o.dtype_of(up_k)
        q_nope_in = q[..., :nope] if o.dtype_of(q) == up_dt else o.cast(q[..., :nope], up_dt)
        q_nope = o.bmm(q_nope_in.swapaxes(0, 1), up_k)                      # [H, TN, R]
        q_nope_t = q_nope.swapaxes(0, 1)
        if o.dtype_of(q_nope_t) != dt:
            q_nope_t = o.cast(q_nope_t, dt)
        q_full = q_nope_t if P == 0 else o.concat((q_nope_t, o.cast(self._rope_apply(o, q[..., nope:], pos, cs), dt)), -1)
        scale = (nope + P) ** -0.5
        sink_f32 = self._norm_w(o, w["sinks"])
        hidden = self._causal_mask(o, T, dev)
        ys = []
        sinks_bc = None
        for j, entry in enumerate(keys):
            a, b = j * T, (j + 1) * T
            is_view = isinstance(entry, tuple) and len(entry) == 7 and entry[0] == "view"
            if is_view:
                _, k_buf, ks, lo, end_pos, q8_meta, kv_pos_t = entry
                if self._mla_splitk_ok(i, k_buf, ks):
                    q_j = q_full[a:b]
                    if kv_pos_t is None:
                        kv_pos_t = DA.row_positions(T, end_pos, k_buf.device)
                    pm, pl, pa = self._mla_partials(q_j, k_buf, ks, kv_pos_t, scale, R)
                    v = DA.merge_own_block(_get_merge_with_own(), q_j, (pm, pl, pa), own_lat_dt[a:b], None if P == 0 else own_kpe[a:b],
                                           own_lat_f[a:b], hidden, sink_f32, scale).swapaxes(0, 1)
                    v_in = v if o.dtype_of(v) == up_dt else o.cast(v, up_dt)
                    ys.append(o.bmm(v_in, up_v_t).swapaxes(0, 1).reshape(T, -1))
                    continue
                k_sl = k_buf[lo:end_pos]
                if ks is not None:
                    k_sl = MQ.dequant(k_sl, ks[lo:end_pos], *q8_meta, dt)
                elif o.dtype_of(k_sl) != dt:
                    k_sl = o.cast(k_sl, dt)
                klat = k_sl[:, :R]
                k_all = klat if P == 0 else k_sl
                last = kv_pos_t
            else:
                last = None
                klat, kkpe = entry
                if o.dtype_of(klat) != dt:
                    klat = o.cast(klat, dt)
                k_all = klat if P == 0 else o.concat((klat, kkpe if o.dtype_of(kkpe) == dt else o.cast(kkpe, dt)), -1)
            if sinks_bc is None:
                sinks_bc = o.broadcast(sink_f32.reshape(H, 1, 1), (H, T, 1))
            q_j = q_full[a:b].swapaxes(0, 1)                                # [H, T, R + P]
            own_k = own_lat_dt[a:b] if P == 0 else o.concat((own_lat_dt[a:b], own_kpe[a:b]), -1)
            q_s = q_j * scale if dt == "float16" else q_j
            sc_ctx = o.cast(q_s @ k_all.swapaxes(0, 1), "float32")
            if last is not None:                                            # a traced pass reads the whole buffer: only the committed rows (of the window) count
                r = o.arange(0, k_all.shape[0], dev)
                sc_ctx = o.where((r > last) | (r <= last - self.key_window) if self.key_window else r > last, float("-inf"), sc_ctx)
            sc_own = o.where(hidden[None], float("-inf"), o.cast(q_s @ own_k.swapaxes(0, 1), "float32"))
            s = o.concat((sc_ctx, sc_own), -1)
            if dt != "float16":
                s = s * scale
            p = o.softmax(o.concat((s, sinks_bc), -1), -1)[..., :-1]
            n0 = klat.shape[0]
            v = o.cast(p[..., :n0], dt) @ klat + o.cast(p[..., n0:], dt) @ own_lat_dt[a:b]
            v_in = v if o.dtype_of(v) == up_dt else o.cast(v, up_dt)
            ys.append(o.bmm(v_in, up_v_t).swapaxes(0, 1).reshape(T, -1))
        y = ys[0] if N == 1 else o.concat(ys)
        gate = o.cast(self._lin(o, h, w["attn.gate"], out_dtype=dt), "float32")
        y = o.cast(o.cast(y, "float32") * o.sigmoid(gate), dt)
        x = x + self._rms(o, self._lin(o, y, w["attn.o"], out_dtype=dt), w["attn.post_norm"])
        h = self._rms(o, x, w["ffn_norm"])
        a = _silu_mul(o, self._lin(o, h, w["mlp.gate"], out_dtype=dt), self._lin(o, h, w["mlp.up"], out_dtype=dt))
        return x + self._lin(o, a, w["mlp.down"], out_dtype="float32")

    def _in_step_views(self, st, pos: int):
        """Zero-copy raw KV views of every draft layer when the head is in step with the text, else None."""
        if st.h is not None and not st.anchored and st.n_ctx < pos:
            st.n_ctx = pos
        if st.h is None or pos != st.n_ctx or pos < 1:
            return None
        views = [self._key_views(st, i, pos) for i in range(len(self.layers))]
        if any(v is None for v in views):
            return None
        st.anchored = True
        return views

    def _in_step(self, st, pos: int):
        """the committed keys of every draft layer when the head is in step with the text, else None"""
        if st.h is not None and not st.anchored and st.n_ctx < pos:
            st.n_ctx = pos                     # the last row fed is the last committed one (a wrong guess only costs acceptance)
        if st.h is None or pos != st.n_ctx or pos < 1:
            return None
        keys = [self._keys(st, i, pos) for i in range(len(self.layers))]
        if any(k is None for k in keys):
            return None
        st.anchored = True
        return keys

    def _block_states_impl(self, o, anc_t, last_h, keys, at, N: int, Q: int, cs):
        f, t = self.f, self.tail
        seed = o.cast(self.emb[anc_t], "float32")
        last = o.cast(last_h, "float32")
        both = o.concat((self._rms(o, seed, f["enorm.weight"]), self._rms(o, last, f["hnorm.weight"])), -1)
        fused = self._lin(o, both, f["proj.weight"], out_dtype="float32")
        mask = o.cast(self.emb[self.mask_id:self.mask_id + 1], "float32")
        rows = [seed + self._norm_w(o, f["gate"]) * fused]
        rows += [mask + self._norm_w(o, f[g]) * fused for g in ("gate1", "gate2")][:Q - 1]
        if Q > 3:
            rows += [o.broadcast(mask, (N, mask.shape[-1]))] * (Q - 3)
        x = o.stack(rows, 1).reshape(N * Q, -1)
        prev_cs, self._cur_cs = self._cur_cs, cs
        try:
            for i in range(len(self.layers)):
                x = self._layer(i, x, [k[i] for k in keys], at)
        finally:
            self._cur_cs = prev_cs
        return self._rms(o, x, t["final_norm.weight"]).reshape(N, Q, -1)

    def _tail_conf(self, o, h, anc_t, N: int, n: int, rank=None):
        """(tokens [N, n], confidence [N, n]) of the block rows h. rank = (the Exp(1) race [N, n, V] each slot's draw will run, [N, 3] a lane (a, b,
        temperature)): each token is the candidate with the best a log q + b r, r = -temperature log race (draft_rank.foresee, taken along the chain),
        and (ids, q, r) [N, n, CANDIDATES] come back too. A lane with (1, 0, 0) takes its top-1"""
        t, D = self.tail, h.shape[-1]
        flat = h[:, :n].reshape(N * n, D)
        base = self._lm_logits(o, flat).reshape(N, n, -1)
        lc_out = self._lc_out if (self._lc_out is not None and int(base.shape[-1]) == int(self._lc_out.shape[0])) else t["lc.out.weight"]
        hn = self._rms(o, flat, t["lc.hidden_norm.weight"]).reshape(N, n, D)
        slot_scale = self._norm_w(o, t["lc.slot_scale"])
        conf_bias = self._norm_w(o, t["conf.bias"])
        out, conf, prev = [], [], anc_t
        ids, qs, rs = [], [], []
        for s in range(n):                  # the Markov chain stays on the device: one host read for every session and slot
            c = o.concat((hn[:, s], self._rms(o, self.emb[prev], t["lc.embed_norm.weight"])), -1)
            a = _silu_mul(o, self._lin(o, c, t["lc.gate.weight"]), self._lin(o, c, t["lc.up.weight"]))
            low = self._lin(o, a, t["lc.down.weight"], out_dtype="float32") * slot_scale[s]
            lg = base[:, s] + self._lin(o, low, lc_out, out_dtype="float32")
            if rank is None:
                prev = o.argmax(lg, -1)
            else:
                race, coef = rank
                v, i = o.top_sorted(lg, min(self.CANDIDATES, int(lg.shape[-1])))
                r = -coef[:, 2:] * o.log(o.clip(o.take_along(race[:, s], i, -1), 1e-20, 1e30))
                j = o.argmax(coef[:, :1] * v + coef[:, 1:2] * r, -1)
                prev = o.take_along(i, j[:, None], -1)[:, 0]
                ids.append(i)
                qs.append(o.softmax(v, -1))
                rs.append(r)
            out.append(prev)
            z = self._lin(o, o.concat((h[:, s], low), -1), t["conf.weight"], out_dtype="float32") + conf_bias
            conf.append(o.sigmoid(z).reshape(N))
        if rank is None:
            return o.stack(out, 1), o.stack(conf, 1)
        return o.stack(out, 1), o.stack(conf, 1), o.stack(ids, 1), o.stack(qs, 1), o.stack(rs, 1)

    def _rank_inputs(self, o, picks, n: int):
        """the ranking of one pass over len(picks) lanes (None: a lane that drafts its top-1): (race rows [n, V] | None a lane, [(a, b, temperature)]);
        None where no lane has noise to rank with (greedy, or no draw of the request's generator yet)"""
        if not self.ranks or self.trust is None or not any(p is not None for p in picks):
            return None
        self._ensure_qhead(o)
        V = self._dvocab if self._qhead else self.vocab
        race, coef = [None] * len(picks), [(1.0, 0.0, 0.0)] * len(picks)
        for j, p in enumerate(picks):
            width = getattr(p, "_V", 0)                      # of the target's noise rows: 0 before its first draw
            if p is not None and width >= V:
                race[j] = p.noise(range(n), width, self.dev)[:, :V]
                coef[j] = (float(self.trust.ab[0]), float(self.trust.ab[1]), law(p.sp)[0])
        return None if all(x is None for x in race) else (race, coef)

    def _rank_tensors(self, o, rank):
        race, coef = rank
        like = next(x for x in race if x is not None)
        none = o.zeros(tuple(like.shape), "float32", self.dev) + 1.0
        return o.stack([none if x is None else x for x in race], 0), o.to(o.asarray(coef, "float32"), self.dev)

    def block_states(self, sts, anchors, keys, poss, n_rows=None):
        """the normed block rows [N, Q, D] of one draft pass over N sessions in step (keys[j] = _in_step or _in_step_views of session j);
        n_rows: only the first Q = n_rows of the block (None: all of it)"""
        o, N = get_ops(self.OPS), len(sts)
        Q = self.block if n_rows is None else max(1, min(int(n_rows), self.block))
        anc_t = o.as_long(anchors, self.dev)
        last_h = sts[0].h[-1:] if N == 1 else o.concat([st.h[-1:] for st in sts])
        at = o.as_long([p + j for p in poss for j in range(Q)], self.dev)
        cs = None
        if self.P > 0:
            need = max(int(p) + Q for p in poss)
            tbl = self._ensure_rope(o, self.dev, self.P, need)
            cs = (tbl[0][at], tbl[1][at])
        return self._block_states_impl(o, anc_t, last_h, keys, at, N, Q, cs)

    def _run_captured(self, o, sts_live, anc_live, views_live, poss_live, n: int, h_dtype, tbl_cap: int, rank=None):
        N, D = len(sts_live), int(sts_live[0].h.shape[-1])
        if self._g is None:
            self._g = {}
        layer_sigs = tuple(_view_sig(views_live[j][i]) for j in range(N) for i in range(len(self.layers)))
        V = 0 if rank is None else int(next(x for x in rank[0] if x is not None).shape[-1])
        key = (N, n, h_dtype, self.key_window, self._dt, tbl_cap, id(self._qhead) if self._qhead else 0, layer_sigs, V)
        for k in [k for k in self._g if k[5] != tbl_cap]:
            del self._g[k]
        got = self._g.pop(key, None)
        if got is None:
            cap = self.graph_cap()
            while len(self._g) >= cap:
                self._g.pop(next(iter(self._g)))
            anc_buf = o.zeros((N,), "int64", self.dev)
            last_h_buf = o.zeros((N, D), h_dtype, self.dev)
            kv_pos_buf = o.zeros((N * n,), "int64", self.dev)
            at_buf = o.zeros((N * n,), "int64", self.dev)
            rank_bufs = None if rank is None else (o.zeros((N, n, V), "float32", self.dev), o.zeros((N, 3), "float32", self.dev))
            static_views = [
                [("view", views_live[j][i][1], views_live[j][i][2], views_live[j][i][3], views_live[j][i][4], views_live[j][i][5],
                  kv_pos_buf[j * n:(j + 1) * n]) for i in range(len(self.layers))]
                for j in range(N)
            ]

            def body():
                cs = None
                if self.P > 0:
                    tbl = self._rope_tbl[(str(self.dev), int(self.P), self.rope_base)]
                    cs = (tbl[0][at_buf], tbl[1][at_buf])
                h = self._block_states_impl(o, anc_buf, last_h_buf, static_views, at_buf, N, n, cs)
                return self._tail_conf(o, h, anc_buf, N, n, rank_bufs)

            def _pool():
                self._g_pool = o.capture_pool(self.dev, self._g, self._g_pool)
                return self._g_pool

            pool = _pool if hasattr(o, "capture_pool") else None
            gf = o.graph_fn(body, lambda: key, lambda: (), pool=pool)
            got = (gf, (anc_buf, last_h_buf, kv_pos_buf, at_buf), rank_bufs)
        self._g[key] = got
        gf, (anc_buf, last_h_buf, kv_pos_buf, at_buf), rank_bufs = got
        if rank is not None:
            race_buf, coef_buf = rank_bufs
            for j, x in enumerate(rank[0]):
                if x is None:
                    race_buf[j].fill_(1.0)
                else:
                    race_buf[j].copy_(x)
            coef_buf.copy_(o.asarray(rank[1], "float32"))
        anc_buf.copy_(o.as_long(anc_live, None))
        last_h = sts_live[0].h[-1:] if N == 1 else o.concat([st.h[-1:] for st in sts_live])
        last_h_buf.copy_(last_h)
        kv_pos_buf.copy_(o.as_long([p - 1 for p in poss_live for _ in range(n)], None))
        at_buf.copy_(o.as_long([p + j for p in poss_live for j in range(n)], None))
        return gf.run()

    def _run_traced(self, o, sts, anchors, views, poss, n: int):
        """the pass of a traced table, compiled per (sessions, rows, key buffer sizes): it reads whole buffers, so no shape follows the context"""
        N, K = len(sts), len(self.layers)
        bufs = [v[1] for lane in views for v in lane]

        def body(anc, last_h, pos, *bufs):
            at = (pos[:, None] + o.arange(0, n, self.dev)).reshape(N * n)
            cs = None
            if self.P > 0:
                ang = o.cast(at, "float32")[:, None] * o.rope_inv(self.P, self.rope_base)
                cs = (o.cos(ang), o.sin(ang))
            keys = [[("view", b, None, 0, b.shape[0], None, pos[j] - 1) for b in bufs[j * K:(j + 1) * K]] for j in range(N)]
            return self._tail_conf(o, self._block_states_impl(o, anc, last_h, keys, at, N, n, cs), anc, N, n)

        run = self.compiled((N, n, *(int(b.shape[0]) for b in bufs)), body)
        got = run(o.as_long(anchors, self.dev), o.concat([st.h[-1:] for st in sts]), o.as_long(poss, self.dev), *bufs)
        o.eval(*got)
        return got

    def draft_conf_many(self, sts, anchors, poss, depth: int):
        """(tokens, probabilities) per session from one block pass; a session out of step drafts nothing"""
        o = get_ops(self.OPS)
        n = min(int(depth), self.block)
        toks, ps = [[] for _ in sts], [[] for _ in sts]
        picks = self.picks if len(self.picks) == len(sts) else (None,) * len(sts)
        self._shown = ()
        if n <= 0:
            return toks, ps
        with o.nograd():
            keys = [self._in_step_views(st, int(p)) for st, p in zip(sts, poss)]
            live = [j for j, k in enumerate(keys) if k is not None]
            if not live:
                return toks, ps
            sts_live = [sts[j] for j in live]
            anc_live = [int(anchors[j]) for j in live]
            views_live = [keys[j] for j in live]
            poss_live = [int(poss[j]) for j in live]
            got = None
            if self.compile_on and all(v[2] is None for lane in views_live for v in lane):      # keys held as stored rows, not codes
                try:
                    got = self._run_traced(o, sts_live, anc_live, views_live, poss_live, n)
                except Exception:  # noqa: BLE001  (an embedding or a head that reads rows on the host cannot be traced: eager drafting)
                    self.compile_on = False
            tbl_cap = 0
            if got is None and self.P > 0:
                need = max(p + n for p in poss_live)
                tbl = self._ensure_rope(o, self.dev, self.P, need)
                tbl_cap = int(tbl[0].shape[0])
            rank = self._rank_inputs(o, [picks[j] for j in live], n)
            can_graph = (
                got is None
                and self._graph_ok()
                and "_layer" not in self.__dict__
                and all(self._mla_splitk_ok(i, views_live[j][i][1], views_live[j][i][2])
                        for j in range(len(live)) for i in range(len(self.layers)))
            )
            if can_graph:
                self._ensure_qhead(o)
                h_dtype = o.dtype_of(sts_live[0].h)
                if all(o.dtype_of(st.h) == h_dtype for st in sts_live):
                    got = self._run_captured(o, sts_live, anc_live, views_live, poss_live, n, h_dtype, tbl_cap, rank)
                else:
                    can_graph = False
            if got is None and not can_graph:
                N = len(live)
                anc_t = o.as_long(anc_live, self.dev)
                h = self.block_states(sts_live, anc_live, views_live, poss_live, n_rows=n)
                got = self._tail_conf(o, h, anc_t, N, n, None if rank is None else self._rank_tensors(o, rank))
            out_t, conf_t = got[0], got[1]
            out, conf = o.host(out_t).tolist(), o.host(conf_t).tolist()
            if rank is not None:
                self._note_shown(len(sts), [j for j, x in zip(live, rank[0]) if x is not None], live, out, *(o.host(x) for x in got[2:]))
        for i, j in enumerate(live):
            toks[j], ps[j] = [int(x) for x in out[i]], conf[i]
        return toks, ps

    def _note_shown(self, N: int, ranked: list, live: list, out: list, ids, q, r) -> None:
        """what `learn_drawn` reads of each ranked lane, as draft_rank.learn takes it: (candidates [n, K], [n, K * K + K]). The chain knows a position's
        probabilities only after the candidate it took before, so the other rows are nan and the walk ends there"""
        shown = [None] * N
        for i, j in enumerate(live):
            if j not in ranked:
                continue
            n, K = ids[i].shape
            edges, x = np.full((n, K * K), np.nan, "float32"), 0
            for d in range(n):
                edges[d, K * x:K * x + K] = q[i, d]
                x = int(np.flatnonzero(ids[i, d] == out[i][d])[0])
            shown[j] = (ids[i].astype("int64"), np.concatenate([edges, r[i]], 1))
        self._shown = tuple(shown)

    def draft_conf(self, st, anchor: int, pos: int, n: int):
        toks, ps = self.draft_conf_many([st], [anchor], [pos], n)
        return toks[0], ps[0]

    def draft(self, st, anchor: int, pos: int, depth: int) -> list:
        return self.draft_conf(st, anchor, pos, depth)[0]


class SharedKvDrafter(ContextDrafter):
    """ContextDrafter over SharedKvHead: the session's executor holds the keys, so a prefix is always reusable (the next tap rows re-anchor)"""
    trunk = None
    cold_start = True                         # it joins a prompt at any row: the keys are the trunk's, the next tap row re-anchors it
    slot_head = True                          # one head for every batch slot (draft_conf_many): a prefix hit keeps its drafter; the gate keeps drafting while
    #                                           it pays (verify rows cost about linearly here: it pays on two predictable lanes, not on four)
    resumes_cold = True                       # GraphSpec.resume: it takes a lone lane over without having been fed its rows

    def __init__(self, head, depth: int | None = None):
        super().__init__(head)
        if depth:
            self.depth = int(depth)

    def attach_trunk(self, ex) -> None:
        self.trunk = ex

    def close(self) -> None:
        self.head._evict_trunk_graphs(self.trunk or getattr(self.__dict__.get("_st"), "trunk", None))
        self.trunk = None

    def pending(self):
        self._anchor()
        return super().pending()

    def _anchor(self) -> None:
        """a context fed without positions (joined at a prefix hit) takes the text's position (SharedKvHead._in_step)"""
        st = self.state
        if st.h is not None and not st.anchored and st.n_ctx < len(self.ids) - 1:
            st.n_ctx = len(self.ids) - 1

    @staticmethod
    def batch_propose(drafters, depth: int):
        for d in drafters:
            d.state.trunk = d.trunk
            d._anchor()
        return ContextDrafter.batch_propose(drafters, depth)

    def _block_conf(self, k: int):
        st = self.state
        st.trunk = self.trunk
        return self.head.draft_conf(st, self.ids[-1], len(self.ids) - 1, k)

    def propose(self, depth: int) -> list:
        self.state.trunk = self.trunk
        return super().propose(depth)

    def can_reuse_prefix(self, ids, cached) -> bool:
        return True

    def reuse_prefix(self, ids, cached) -> bool:
        self.ids = [int(t) for t in ids]                # the whole prompt (ContextDrafter): the uncached suffix is fed next
        self.head.truncate(self.state, int(cached))
        return True

    def clone_from(self, src, ids, cached) -> bool:
        a, b = self.state, src.state
        a.n_ctx, a.h, a.anchored = b.n_ctx, None if b.h is None else get_ops(self.head.OPS).own_copy(b.h), b.anchored
        self.ids = [int(t) for t in ids]                # the whole prompt (ContextDrafter): the uncached suffix is fed next
        self.head.truncate(a, int(cached))
        return True
