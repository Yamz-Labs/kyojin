# SPDX-License-Identifier: MIT
"""TurboQuant KV: the ONE format every backend (MLX Metal, CUDA, HIP) must implement. Pure numpy reference + the exact op semantics.

FORMAT (per KV head vector x of head_dim D; D in {64, 128, 256}, bits in {2, 3, 4, 5, 6}):
  y     = R x                     R = H diag(s) / sqrt(D): H = Sylvester Hadamard (H[i, j] = (-1)^popcount(i & j)), s = signs(D) = SIGNS[:D] (1 -> +1, 0 -> -1)
                                  (SIGNS is the 256-char prefix shared by all dims; it is torch.rand(256, generator = manual_seed(20240611)) < 0.5 -> -1).
  n     = ||y||2 (fp32, floored at 1e-12)
  code  = nearest Lloyd-Max centroid index of y / n in codebook(D, bits) (ascending, 2^bits entries): number of midpoints strictly below the value (side = left)
  scale = fp16(n / ||centroid[code]||2)  (norm correction; one fp16 per head vector)
  value = fp16(centroid[code] * float32(scale))                    (ROTATED domain; this is what dequant returns, one fp32 multiply, one rounding)
  Cost = bits + 16 / D bits per value.
WORD LAYOUT (rows layout, the interchange / checkpoint layout):  words uint32 [B, H, cap, D / 32 * bits], scale fp16 [B, H, cap].
  The D values are cut in D / 32 groups of 32 consecutive dims; group g owns words [g * bits, (g + 1) * bits). Inside a group the code bits are stored as
  power-of-two bit planes, HIGH plane first: planes(bits) = [(w, shift)] for w in (8, 4, 2, 1) if bits & w, shift = bits left after removing the planes above.
    6 bit: plane (4, shift 2) = 4 words, then plane (2, shift 0) = 2 words.   5 bit: (4, shift 1) 4 words, then (1, shift 0) 1 word.   4 bit: (4, 0) 4 words.
  Plane of width w has w words; word i of it holds the 32 / w values with in-group index [i * 32 / w, (i + 1) * 32 / w), value j of the word at bit offset j * w, and the
  field is (code >> shift) & (2^w - 1).  Unwritten rows (>= length) are never read.
  A backend may keep a private runtime layout (the Mac kernels tile the K words 32 keys wide: [B, H, cap / 32, D / 32 * bits, 32]); the ops below take and return ROWS layout.

THE OPS (all take / return rows layout; "rotated domain" = after y = R x):
  tq_write(y, bits)                        y fp32 [N, D] ROTATED -> (words uint32 [N, D / 32 * bits], scale fp16 [N]).   (= Backend.kv_tq_write)
  tq_dequant(words, scale, bits, d)        -> fp16 [N, D] rotated domain, BIT-EXACT across backends.                        (= Backend.kv_tq_read)
  attn_tq_decode(q, kpool, vpool, sink, ring, *, length, scale, window, sink_n, kbits, vbits)     (= Backend.attn_tq_decode) fused attention, see `attn_tq_decode_ref`.
The caller rotates K and V (y = R x) before kv write and stores the fp16 sink / ring rows ROTATED too; q is passed RAW and the output comes back RAW (op rotates q in,
rotates o out, o = R^T o_rot).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .tq_codebooks import CODEBOOKS, SIGNS

SUPPORTED_DIMS = (64, 128, 256)
SUPPORTED_BITS = (2, 3, 4, 5, 6)

# Tolerances the parity suite states (tests/tq/):
TOL_WRITE_CODE_MISMATCH = 1e-4        # fraction of codes that may differ from the numpy encode (an fp32 summation-order tie at a midpoint); a mismatch must be an adjacent code
TOL_DEQUANT = 0.0                     # bit-exact (fp16 equality)
TOL_ATTN_REL = 4e-3                   # max |o - o_ref| / max |o_ref| over the output (fp16 inputs, fp32 accumulate, fp16 output)
TOL_ATTN_COS = 0.99998                # cosine per output row


def parse_config(env=None):
    """KYOJIN_TQ = kbits:vbits:sink:window -> (kbits, vbits, sink, window), None when off. Raises on a malformed value (never silently fp16)."""
    import os
    v = str((os.environ if env is None else env).get("KYOJIN_TQ", "") or "").strip().lower()
    if v in ("", "0", "off", "none", "false", "no"):
        return None
    f = v.split(":")
    if len(f) != 4 or not all(x.strip().isdigit() for x in f):
        raise ValueError(f"KYOJIN_TQ={v!r}: want kbits:vbits:sink:window, e.g. 6:6:4:256")
    return tuple(int(x) for x in f)


def tiers(L: int, T: int, sink_n: int, window: int) -> tuple[int, int]:
    """(S, T0) for T query rows ending at length L: keys [0, S) are sinks, [S, T0) every row reads from the pool, [T0, L) are fp16 (window 0: T0 = L)"""
    S = min(int(sink_n), L)
    return S, max(S, L - window - T + 1) if window > 0 else L


def bytes_per_token(n_kv: int, head_dim: int, kbits: int, vbits: int) -> int:
    """pool bytes one more token costs per layer: K and V words (bits * D / 8 each) + one fp16 scale each, per kv head"""
    return int(n_kv) * ((int(kbits) + int(vbits)) * int(head_dim) // 8 + 4)


def gqa_spec_ok(spec) -> bool:
    """a graph state spec of a dense full-attention GQA cache the TQ store takes (shapes only: no sliding window, attention sinks, MLA latent or DSA pool)"""
    if not isinstance(spec, dict) or spec.get("bias_sink") or spec.get("window") or spec.get("kv_lora") or "mla_dsa" in spec:
        return False
    return spec.get("head_dim") is not None and spec.get("n_kv") is not None


def supported(dim: int, bits: int) -> bool:
    return dim in SUPPORTED_DIMS and bits in SUPPORTED_BITS and (dim, bits) in CODEBOOKS and dim <= len(SIGNS)    # size-ok: TurboQuant codebook widths


@lru_cache(maxsize=None)
def codebook(dim: int, bits: int) -> np.ndarray:
    assert (dim, bits) in CODEBOOKS, f"no TurboQuant codebook for head_dim {dim}, {bits} bits"
    return np.array(CODEBOOKS[dim, bits], dtype=np.float32)


@lru_cache(maxsize=None)
def midpoints(dim: int, bits: int) -> np.ndarray:
    cb = codebook(dim, bits)
    return ((cb[1:] + cb[:-1]) / 2).astype(np.float32)


def signs(dim: int) -> np.ndarray:
    return np.array([1.0 if c == "1" else -1.0 for c in SIGNS[:dim]], dtype=np.float32)


@lru_cache(maxsize=None)
def rotation(dim: int) -> np.ndarray:
    """M (fp32, orthonormal) with y = M x = H diag(s) x / sqrt(dim);  y_rows = x_rows @ M.T,  x_rows = y_rows @ M."""
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < dim:
        h = np.block([[h, h], [h, -h]])
    s = np.array([1.0 if c == "1" else -1.0 for c in SIGNS[:dim]])
    return ((h / math.sqrt(dim)) * s).astype(np.float32)


def rotate(x: np.ndarray) -> np.ndarray:
    """raw [.., D] -> rotated fp32 [.., D]."""
    return x.astype(np.float32) @ rotation(x.shape[-1]).T


def unrotate(y: np.ndarray) -> np.ndarray:
    return y.astype(np.float32) @ rotation(y.shape[-1])


def planes(bits: int):
    """[(width, shift)] high to low."""
    out, rem = [], bits
    for w in (8, 4, 2, 1):
        if bits & w:
            rem -= w
            out.append((w, rem))
    return out


def pack(codes: np.ndarray, bits: int) -> np.ndarray:
    """codes [.., 32] -> uint32 [.., bits]."""
    ps = []
    for w, rem in planes(bits):
        vpw = 32 // w
        f = ((codes >> rem) & ((1 << w) - 1)).astype(np.uint64).reshape(*codes.shape[:-1], w, vpw)
        ps.append((f << (np.arange(vpw, dtype=np.uint64) * w)).sum(-1))
    return np.concatenate(ps, axis=-1).astype(np.uint32)


def unpack(words: np.ndarray, bits: int) -> np.ndarray:
    """uint32 [.., bits] -> codes int64 [.., 32]."""
    codes = np.zeros((*words.shape[:-1], 32), dtype=np.int64)
    base = 0
    for w, rem in planes(bits):
        vpw = 32 // w
        ww = words[..., base:base + w].astype(np.uint64)
        f = (ww[..., :, None] >> (np.arange(vpw, dtype=np.uint64) * w)) & ((1 << w) - 1)
        codes |= f.reshape(*words.shape[:-1], 32).astype(np.int64) << rem
        base += w
    return codes


def tq_write(y: np.ndarray, bits: int):
    """y [N, D] rotated -> (words uint32 [N, D / 32 * bits], scale fp16 [N])."""
    y = np.asarray(y, dtype=np.float32)
    n, d = y.shape
    cb, mid = codebook(d, bits), midpoints(d, bits)
    nrm = np.maximum(np.sqrt((y * y).sum(-1, keepdims=True, dtype=np.float32)), np.float32(1e-12))
    codes = np.searchsorted(mid, y / nrm, side="left")
    cn = np.maximum(np.sqrt((cb[codes] ** 2).sum(-1, keepdims=True, dtype=np.float32)), np.float32(1e-12))
    words = pack(codes.reshape(n, d // 32, 32), bits).reshape(n, d // 32 * bits)
    return words, (nrm / cn)[:, 0].astype(np.float16)


def tq_codes(words: np.ndarray, bits: int, d: int) -> np.ndarray:
    n = words.shape[0]
    return unpack(np.asarray(words).reshape(n, d // 32, bits), bits).reshape(n, d)


def tq_dequant(words: np.ndarray, scale: np.ndarray, bits: int, d: int) -> np.ndarray:
    """-> fp16 [N, D], rotated domain."""
    codes = tq_codes(words, bits, d)
    return (codebook(d, bits)[codes] * np.asarray(scale).astype(np.float32)[:, None]).astype(np.float16)


def encode_vectors(x: np.ndarray, bits: int):
    """raw x [.., D] -> rotated fp32 y, words [.., D/32*bits], scale [..] (convenience: rotate then tq_write)."""
    y = rotate(x)
    lead, d = y.shape[:-1], y.shape[-1]
    w, s = tq_write(y.reshape(-1, d), bits)
    return y, w.reshape(*lead, -1), s.reshape(lead)


def dequant_pool(words: np.ndarray, scale: np.ndarray, bits: int, d: int) -> np.ndarray:
    """pool [B, H, n, W] / [B, H, n] -> fp16 [B, H, n, D]."""
    b, h, n, _ = words.shape
    return tq_dequant(words.reshape(-1, words.shape[-1]), scale.reshape(-1), bits, d).reshape(b, h, n, d)


# ------------------------------------------------------------------------------------------------------------- fused attention
def attn_tq_decode_ref(q, kpool, vpool, sink, ring, *, length, scale, window, sink_n, kbits, vbits, nsplit=1, return_partials=False):
    """Fused TurboQuant attention for T = 1 (decode) and T = 2..8 query rows (verify), numpy float64 reference.

    q        [B, Hq, T, D] RAW queries (fp16 / fp32); GQA: Hq = rep * Hk, query head h reads kv head h // rep.
    kpool    (words uint32 [B, Hk, cap, D/32*kbits], scale fp16 [B, Hk, cap])   rows layout, positions [0, length) valid (every position is written to the pool,
    vpool    likewise with vbits                                                  sink and window positions included).
    sink     (sk, sv) fp16 [B, Hk, min(sink_n, length), D]   ROTATED rows of positions [0, min(sink_n, length)).
    ring     (rk, rv) fp16 [B, Hk, NR, D]                    ROTATED rows of the LAST NR positions [length - NR, length) (linear, oldest first, NOT circular);
                                                             NR = min(length, window + margin), margin >= T - 1 (the Mac engine uses 80). None / NR = 0 when window == 0.
    length   int: tokens in the cache INCLUDING the T query rows. Query row i sits at absolute position p_i = length - T + i and sees keys j <= p_i (causal).
    scale    softmax scale (applied to q . k, e.g. 1 / sqrt(D)).
    window   fp16 window W: for row i, key j is read from the FP16 overlay iff j < sink_n (sink) or j > p_i - W (window); every other visible key j in [sink_n, p_i - W]
             is read from the POOL at TurboQuant precision. window == 0: only the sink is fp16.
    returns  o [B, Hq, T, D] RAW domain (o = R^T sum_j p_j v_j, v in the rotated domain), dtype of q.

    Numerics: S_ij = scale * (R q_i) . k_j with k_j either the fp16 pool dequant (see tq_dequant) or the fp16 overlay row, both exact in fp32/fp64; softmax over ALL visible
    keys; accumulate P V in >= fp32; output rounded once to q.dtype after the inverse rotation.

    ORDER OF SOFTMAX PARTIALS (so partial-level results are comparable, `return_partials=True`): each partial is (o_un [B, Hq, T, D] = sum_j e^{s_j - m} v_j, m [B, Hq, T],
    l [B, Hq, T] = sum_j e^{s_j - m}) in the rotated domain, and the final answer is the log-sum-exp merge m* = max m_i, l* = sum l_i e^{m_i - m*}, o = (sum o_i e^{m_i - m*}) / l*.
    Partials, in this order:  0 .. nsplit-1 : the POOL part, keys [sink_n, T0) cut in `nsplit` contiguous equal ranges ascending, T0 = max(sink_n, length - window - T + 1)
    (window == 0: T0 = length), the keys every row reads from the pool;  then ONE last partial: the FP16 PART = sink keys [0, sink_n) U keys [T0, length), each read from the
    overlay or (j <= p_i - window) from the pool per row, causal per row. Empty partials are omitted. Backends may use any nsplit; their final output must match to the tolerance.
    """
    q = np.asarray(q)
    B, Hq, T, D = q.shape
    kw, ksc = np.asarray(kpool[0]), np.asarray(kpool[1])
    vw, vsc = np.asarray(vpool[0]), np.asarray(vpool[1])
    Hk = kw.shape[1]
    rep = Hq // Hk
    L = int(length)
    S = min(int(sink_n), L)
    assert supported(D, kbits) and supported(D, vbits) and 1 <= T <= 8 and L >= T
    kp = dequant_pool(kw[:, :, :L], ksc[:, :, :L], kbits, D).astype(np.float64)
    vp = dequant_pool(vw[:, :, :L], vsc[:, :, :L], vbits, D).astype(np.float64)
    ko, vo = kp.copy(), vp.copy()                                    # per position: the fp16 overlay version where one exists
    have = np.zeros(L, dtype=bool)
    if S > 0:
        ko[:, :, :S], vo[:, :, :S] = np.asarray(sink[0])[:, :, :S].astype(np.float64), np.asarray(sink[1])[:, :, :S].astype(np.float64)
        have[:S] = True
    nr = 0 if ring is None or ring[0] is None else np.asarray(ring[0]).shape[2]
    if window > 0 and nr:
        ko[:, :, L - nr:], vo[:, :, L - nr:] = np.asarray(ring[0]).astype(np.float64), np.asarray(ring[1]).astype(np.float64)
        have[L - nr:] = True
    pos = L - T + np.arange(T)                                       # p_i
    j = np.arange(L)
    visible = j[None, :] <= pos[:, None]                             # [T, L] causal
    use_ovl = (j[None, :] < S) | (j[None, :] > pos[:, None] - window) if window > 0 else (j[None, :] < S) | np.zeros((T, L), bool)
    use_ovl = use_ovl & visible
    T0 = tiers(L, T, sink_n, window)[1]
    assert not (use_ovl & ~have[None, :]).any(), "ring too short: window + T - 1 keys must be in the fp16 ring"
    qr = rotate(q).astype(np.float64) * float(scale)                 # [B, Hq, T, D]
    qg = qr.reshape(B, Hk, rep * T, D)                               # (rep, row), row fastest
    def part(mask_ovl, mask_vis):                                   # masks [T, L] -> (o_un, m, l) for the keys selected
        if not mask_vis.any():
            return None
        sc_o = qg @ ko.swapaxes(-1, -2)                                      # [B, Hk, rep*T, L]
        sc_p = qg @ kp.swapaxes(-1, -2)
        mo = np.tile(mask_ovl, (rep, 1))[None, None]
        mv = np.tile(mask_vis, (rep, 1))[None, None]
        s = np.where(mo, sc_o, sc_p)
        s = np.where(mv, s, -np.inf)
        m = s.max(-1)
        e = np.exp(s - np.where(np.isfinite(m), m, 0.0)[..., None])
        e = np.where(mv, e, 0.0)
        pv_o = np.einsum("bhrl,bhld->bhrd", np.where(mo, e, 0.0), vo)
        pv_p = np.einsum("bhrl,bhld->bhrd", np.where(mo, 0.0, e), vp)
        return pv_o + pv_p, m, e.sum(-1)
    parts = []
    lo = S
    for i in range(nsplit):
        hi = S + (T0 - S) * (i + 1) // nsplit
        mv = np.zeros((T, L), bool)
        mv[:, lo:hi] = True
        pt = part(np.zeros((T, L), bool), mv & visible)
        if pt is not None:
            parts.append(pt)
        lo = hi
    fv = np.zeros((T, L), bool)
    fv[:, :S] = True
    fv[:, T0:] = True
    pt = part(use_ovl, fv & visible)
    if pt is not None:
        parts.append(pt)
    if return_partials:
        return [(o.reshape(B, Hq, T, D), m.reshape(B, Hq, T), l.reshape(B, Hq, T)) for o, m, l in parts]
    ms = np.max([m for _, m, _ in parts], axis=0)
    ls = sum(l * np.exp(m - ms) for _, m, l in parts)
    os_ = sum(o * np.exp(m - ms)[..., None] for o, m, _ in parts)
    o_rot = (os_ / ls[..., None]).reshape(B, Hq, T, D)
    return unrotate(o_rot.astype(np.float32)).astype(q.dtype)


def make_cache(k, v, *, kbits, vbits, sink_n, window, margin=80, cap=None):
    """Test / doc helper: build every input of attn_tq_decode from raw k, v [B, Hk, L, D] (fp32): rotate, write pool, keep fp16 sink + ring. Returns
    (kpool, vpool, sink, ring) with cap rounded up to a multiple of 32."""
    B, Hk, L, D = k.shape
    cap = cap or -(-L // 32) * 32
    out = []
    for x, bits in ((k, kbits), (v, vbits)):
        y, w, s = encode_vectors(x, bits)
        wp = np.zeros((B, Hk, cap, w.shape[-1]), np.uint32)
        sp = np.zeros((B, Hk, cap), np.float16)
        wp[:, :, :L], sp[:, :, :L] = w, s
        out.append((wp, sp, y.astype(np.float16)))
    S = min(sink_n, L)
    nr = min(L, window + margin) if window > 0 else 0
    ring = (out[0][2][:, :, L - nr:], out[1][2][:, :, L - nr:]) if nr else None
    return (out[0][0], out[0][1]), (out[1][0], out[1][1]), (out[0][2][:, :, :S], out[1][2][:, :, :S]), ring
