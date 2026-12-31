"""Sparse (selected-row) attention over the packed static KV store of kv/qc_static.py.

The packed store had no path for an `allow` selection: QcAttnMixin handed any call with `allow` (the QSA / kpool indexers of Qwen4Exp,
DeepSeek-style models) to the next class, which read the int32 bit-plane words of a packed state as an fp16 [n_kv, cap, hd] store
('shape [1, 64] is invalid for input of size 512' at warm-up, a dim-2 size mismatch per request). Here the selection runs on the packed
store itself:
  - PoolRows (T rows, k-row blocks top_p / valid_p + the tail block of each row's position): a fixed-shape row index per query row,
    rows gathered and dequantized, one masked SDPA. Device tensors only: no host sync, capture-safe, the same rows as to_dense_mask.
  - a list of PoolRows (one per row): concatenated, then as above.
  - a bool mask [T, N] (prefill past the indexer budget): rows [0, n0 + T) dequantized, SDPA with that mask.

Format (qwrite_triton._quant_row_bits / triton_paged._qc_load): per token, n_kv * hd / 32 groups of 32 channels; each group is H32-rotated
(Sylvester Hadamard, unnormalised butterfly then * 1 / sqrt(32)), scaled by s = absmax + 1e-10 (fp16), coded c = floor(v / s * M + M) in
[0, 2^B) with M = 2^(B - 1), and stored as power-of-two bit planes (8, 4, 2, 1 bits, highest first; a plane of width W is W int32 words, value
i in word i // (32 / W) at bit (i % (32 / W)) * W). Read back: v = (c - (M - 0.5)) * s / M, x = H32 v / sqrt(32) (H32 is involutory up to 32).
`quant_rows_ref` is the writer's torch twin (CPU tests, and a CPU writer for them).
"""
from __future__ import annotations

import importlib

from kyojin_core.backends import caps
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.qsa_allow import block_row_ids, key_parts

PLANES = (8, 4, 2, 1)
ROWIDX_GATHER_T = 8                                              # RowIndexAllow rows gathered per query up to this many rows, else dense mask
SCORE_BYTES = 256 << 20                                          # bool-mask branch: fp32 score bytes per SDPA call (query rows are chunked to fit)
DEQUANT_ROWS = 2048                                              # rows dequantised per step into the K / V buffer (bounds the int64 transient)

def _score_budget() -> int:
    """the score matrix [n_head, rows, keys] fp32 of one SDPA call of the bool-mask branch stays under it (256 MB)"""
    return SCORE_BYTES


def _torch_mod():
    return importlib.import_module("kyojin_core.backends.torch_kv.qc_rows")


def sdpa_gqa(q, k, v, mask, scale, groups: int):
    """the framework SDPA with K / V on the n_kv heads (backends/torch_kv/qc_rows)"""
    return _torch_mod().sdpa_gqa(q, k, v, mask, scale, groups)


def causal_bias(rows: int, keys: int):
    return _torch_mod().causal_bias(rows, keys)


def prefill_fp16(state: dict, q, n0: int, allow, n_head: int, n_kv: int, head_dim: int, scale):
    """a prefill chunk (T > 16 rows) with a selection: rows [0, n0 + T) dequantised ONCE to fp16 [n_kv, n0 + T, hd] (kv/qc_sparse.dequant,
    one launch per store), then the fp16 QSA prefill kernels of the fp16 store (backends/triton_qsa_prefill: BlockRows; the ROCm
    qsa_pf_wmma: RowIndexAllow) on it. None when neither takes this selection (the torch path below runs)."""
    from kyojin_core.kv import qc_sparse
    T = q.shape[0]
    need = n0 + T
    sc = head_dim ** -0.5 if scale is None else scale
    from kyojin_core.backends import triton_qsa_prefill as qpf
    K = V = None
    if hasattr(allow, "top_b"):
        K, V = qc_sparse.dequant(state, need, n_kv=n_kv, head_dim=head_dim)
        if qpf.covers(q.shape, n_head, n_kv, head_dim, K, V, allow):
            return qpf.prefill(q.reshape(T, n_head, head_dim), K, V, allow, sc).reshape(T, n_head * head_dim).float()
    if hasattr(allow, "idx") and not hasattr(allow, "valid"):          # a (idx, valid) key selection is not the padded row format of this kernel
        try:
            from kyojin_core.backends.rocm.kernels import qsa_pf_wmma
        except ImportError:
            return None
        if K is None:
            K, V = qc_sparse.dequant(state, need, n_kv=n_kv, head_dim=head_dim)
        if qsa_pf_wmma.covers(n_head, n_kv, head_dim, K, q.device):
            return qsa_pf_wmma.prefill(q.reshape(T, n_head, head_dim).half().contiguous(), K, V, allow, sc).reshape(T, n_head * head_dim).float()
    return None


_H = {}



def h32(device):
    """Sylvester Hadamard 32 x 32 (+-1, fp32): H[i, j] = (-1)^popcount(i & j); symmetric, H @ H = 32 I. Built on the device itself (no host
    copy, so a first call inside a graph capture is legal), cached per device."""
    key = str(device)
    h = _H.get(key)
    if h is None:
        o = get_ops("torch")
        i = o.arange(0, 32, device)
        b = i[:, None] & i[None, :]
        par = b & 0
        for s in range(5):
            par ^= (b >> s) & 1
        h = _H[key] = o.cast(1 - 2 * par, "float32")
    return h



def _butterfly(x):
    """the writer's unnormalised H32 (stages W = 1, 2, 4, 8, 16; pair (i, i + W) -> (a + b, a - b)), fp32, same operation order"""
    lead = x.shape[:-1]
    for w in (1, 2, 4, 8, 16):
        y = x.reshape(*lead, 16 // w, 2, w)
        a, b = y[..., 0, :], y[..., 1, :]
        x = get_ops("torch").stack((a + b, a - b), -2).reshape(*lead, 32)
    return x



def quant_rows_ref(x, bits: int):
    """x [R, C] (C % 32 == 0) -> (words [R, C / 32 * bits] int32, scales [R, C / 32] fp16): qwrite_triton._quant_row_bits in torch"""
    R, C = x.shape
    G, o = C // 32, get_ops("torch")
    v = _butterfly(o.cast(x, "float32").reshape(R, G, 32)) * 0.17677669529663688
    s = v.abs().amax(-1) + 1.0e-10
    v = v * (1.0 / s)[..., None]
    M = float(1 << (bits - 1))
    c = o.cast(o.clip((v * M + M).floor(), 0.0, float((1 << bits) - 1)), "int64")
    out = []
    for w in PLANES:
        if not bits & w:
            continue
        sh = {8: bits - 8, 4: bits & 3, 2: bits & 1, 1: 0}[w]
        f = ((c >> sh) & ((1 << w) - 1)).reshape(R, G, w, 32 // w)
        word = (f << (o.arange_like(32 // w, f) * w)).sum(-1)
        out.append(word)
    words = o.concat(out, -1).reshape(R, G * bits)
    words = o.cast(o.where(words >= 1 << 31, words - (1 << 32), words), "int32")
    return words, o.cast(s, "float16")



def dequant_rows(words, scales, bits: int):
    """words [..., G * bits] int32, scales [..., G] fp16 -> [..., G * 32] fp32 in the model domain (rotation undone)"""
    lead = words.shape[:-1]
    G, o = scales.shape[-1], get_ops("torch")
    w32 = o.cast(words.reshape(*lead, G, bits), "int64") & 0xFFFFFFFF
    raw, pb = None, 0
    for w in PLANES:
        if not bits & w:
            continue
        p = w32[..., pb:pb + w]
        vals = (p[..., None] >> (o.arange_like(32 // w, words) * w)) & ((1 << w) - 1)
        vals = vals.reshape(*lead, G, 32)
        raw = vals if raw is None else (raw << w) | vals
        pb += w
    M = float(1 << (bits - 1))
    v = (o.cast(raw, "float32") - (M - 0.5)) * (o.cast(scales, "float32") * (1.0 / M))[..., None]
    x = (v @ h32(words.device)) * 0.17677669529663688
    return x.reshape(*lead, G * 32)



def rows_of(allow, T: int, device):
    """(idx [T, R] long, ok [T, R] bool) for PoolRows or a list of them; None for a dense bool mask. Block rows past the tail
    start are dropped (they are in the tail): the union of to_dense_mask without duplicates, given distinct top_p entries per row (topk)."""
    o = get_ops("torch")
    many = isinstance(allow, (list, tuple))
    if all(hasattr(x, "idx") for x in (allow if many else [allow])):     # key ids (KeyAllow, RowIndexAllow)
        if not many and T > ROWIDX_GATHER_T:
            return None                                                # prefill-sized: dense mask path (gather would be [T, KPAD, n_kv, hd])
        if (keys := key_parts(o, allow, T)) is None:
            return None
        return o.cast(o.to(keys[0], device), "int64"), o.to(keys[1], device)
    if many:
        parts = [rows_of(a, 1, device) for a in allow]
        return o.concat([p[0] for p in parts], 0), o.concat([p[1] for p in parts], 0)
    if not hasattr(allow, "top_p"):
        return None
    o = get_ops("torch")
    on = lambda x, dtype: o.cast(o.to(x, device), dtype)
    p = on(allow.pos.reshape(-1), "int64")
    p = p[:T] if p.shape[0] >= T else p[:1].expand(T)
    tp, vp = on(allow.top_p, "int64"), on(allow.valid_p, "bool")
    if tp.shape[0] != T:
        tp, vp = tp[:1].expand(T, -1), vp[:1].expand(T, -1)
    return block_row_ids(o, tp, vp, p, allow.k, allow.select_tail)



def sel_dtype(device):
    """dtype of the K / V the bool-mask branch dequantises: fp16 on a GPU (the SDPA flash / mem-efficient kernels, half the transient), fp32
    on the CPU (exact reference)."""
    return get_ops("torch").dtype("float16" if caps.on_accel(device) else "float32")



def dequant_into(words, scales, bits: int, dtype="float32", rows: int | None = None):
    """dequant_rows of [n, ...] rows into ONE [n, G * 32] buffer of `dtype`, `rows` at a time (the int64 / fp32 transients stay per step)"""
    if rows is None:
        rows = DEQUANT_ROWS
    n = words.shape[0]
    out = get_ops("torch").empty((n, scales.shape[-1] * 32), dtype, words)
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        out[r0:r1] = dequant_rows(words[r0:r1], scales[r0:r1], bits)
    return out



def chunk_mask(m, n0: int, t0: int, t1: int):
    """(mask, causal) of the query rows t0:t1 over their causal key prefix [0, n0 + t1), both [t1 - t0, n0 + t1] bool: the allow rows
    (m [1 or T, >= n0 + t1], a single row broadcast) ANDed with the causal mask. Built per query chunk, never over the whole T (a full
    [T, keys] causal + its AND was ~2 GB of transient at T 4096, 256K keys)."""
    nk, o = n0 + t1, get_ops("torch")
    causal = o.arange_like(nk, m)[None, :] <= (n0 + o.arange(t0, t1, o.device_of(m)))[:, None]
    rows = m[t0:t1, :nk] if m.shape[0] > 1 else m[:1, :nk]
    return rows & causal, causal



def attend_sel(state: dict, q, n0: int, allow, *, n_head: int, n_kv: int, head_dim: int, scale: float | None = None):
    """causal attention of the T query rows q [T, n_head * hd] over the rows of the packed state selected by `allow` (the T new rows are
    already written). -> [T, n_head * hd] fp32."""
    T, o = q.shape[0], get_ops("torch")
    groups = n_head // n_kv
    kb, vb = state["_kvfmt"]
    from kyojin_core.kv import qc_sparse
    if (fast := qc_sparse.sel_args(allow, T)) is not None and qc_sparse.covers(state, n_head, n_kv, head_dim, fast[3], q.device):
        tp, vp, pa, kp, stail = fast                                   # the packed twin of the fp16 sparse decode kernel (kv/qc_sparse)
        out = qc_sparse.sparse_decode(state, q.reshape(T, n_head, head_dim), tp, vp, pa, kp, stail, head_dim ** -0.5 if scale is None else scale,
                                    n_kv=n_kv, head_dim=head_dim)
        return o.cast(out.reshape(T, n_head * head_dim), "float32")
    if T > 16 and qc_sparse.covers(state, n_head, n_kv, head_dim, 1, q.device) and (a := prefill_fp16(state, q, n0, allow, n_head, n_kv,
                                                                                                         head_dim, scale)) is not None:
        return a
    kk, vv, sk, sv = state["kk"][0], state["vv"][0], state["sk"][0], state["sv"][0]
    sel = rows_of(allow, T, q.device)
    if sel is not None:
        idx, ok = sel
        flat = o.clip(idx, 0, kk.shape[0] - 1).reshape(-1)
        K = dequant_rows(o.gather(kk, flat, 0), o.gather(sk, flat, 0), kb).reshape(T, -1, n_kv, head_dim).transpose(1, 2)
        V = dequant_rows(o.gather(vv, flat, 0), o.gather(sv, flat, 0), vb).reshape(T, -1, n_kv, head_dim).transpose(1, 2)
        out = sdpa_gqa(o.cast(q.reshape(T, n_head, 1, head_dim), "float32"), K, V, ok[:, None, None, :], scale, groups)
        return o.cast(out.reshape(T, n_head * head_dim), "float32")
    need = n0 + T
    if hasattr(allow, "to_dense_mask"):                              # RowIndexAllow / BlockAllow: dense only for this chunk's keys
        m = allow.to_dense_mask(need, q.device)
    else:
        m = o.cast(o.to(allow, q.device), "bool")
    m = m.reshape(-1, m.shape[-1])[:, :need]
    if m.shape[-1] < need:
        m = o.concat([m, o.zeros((m.shape[0], need - m.shape[-1]), "bool", m)], -1)
    dt = sel_dtype(q.device)
    K = dequant_into(kk[:need], sk[:need], kb, dt).reshape(need, n_kv, head_dim).transpose(0, 1)[None]
    V = dequant_into(vv[:need], sv[:need], vb, dt).reshape(need, n_kv, head_dim).transpose(0, 1)[None]
    qh = o.cast(q.reshape(T, n_head, head_dim).transpose(0, 1)[None], dt)
    out = o.empty((T, n_head, head_dim), "float32", q)
    step = max(1, _score_budget() // (n_head * need * 4))
    for t0 in range(0, T, step):
        t1 = min(T, t0 + step)
        nk = n0 + t1
        mc, causal = chunk_mask(m, n0, t0, t1)
        bias = causal_bias(t1 - t0, nk) if o.same(mc, causal) else None
        part = sdpa_gqa(qh[:, :, t0:t1], K[:, :, :nk], V[:, :, :nk], bias if bias is not None else mc[None, None], scale, groups)
        out[t0:t1] = o.cast(part[0].transpose(0, 1), "float32")
    return out.reshape(T, n_head * head_dim)
