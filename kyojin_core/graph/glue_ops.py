# SPDX-License-Identifier: MIT
"""The single-source glue operations (cores: ext/csrc/portable_glue.h), one body each for every device: the contract, the casts, the derived weights, the
output shapes and the launch parameters. Every function returns None outside its contract (the caller keeps its array form).

`g` is the device's launcher (ext/portable_glue.LAUNCH, ext/mlx/gpu_port_glue.LAUNCH):
  xp, ops                       array library, name of its OpTable
  floats                        the stream dtypes the cores are compiled for
  index, position               dtype of the row ids a launch writes, of the row positions it reads
  hc_widths                     hyper-connection counts of the residual core
  norm_extras                   the grouped norm can fold a residual / skip its stream copy
  norm_res                      (without norm_extras) it folds a residual and returns the new stream: launches write no given buffer
  has(op)                       the core is built
  live(t)                       t is where the launch runs
  unit_rows(t)                  the last axis of t is contiguous (what a core reading rows in place needs)
  flat(t), to(t, dtype)         contiguous (and cast) operand
  weight(w, tag, make)          make() once per weight
  picks(op, x, extra)           this launch beats the array form at this site (the device's measured rule)
  promote(*ts)                  the dtype the operands promote to
  clip                          head_clip limits: modes, rows, dim, broadcast (a scale to expand), pos (temperature), fp32 (the core reads and writes fp32 only)
  clip_on()                     the per-head clip launches are in use
  run(op, ins, prm, outs)       ONE launch: outs = [(shape, dtype)] -> the output arrays; `into` = a caller's destination"""
from __future__ import annotations

import math

from .ops import get_ops

MAX_ELEMS = (1 << 31) - 1
ROPE_MODES = ("norm", "neox", "proportional")     # interleaved | halves of the last `dims` | halves of the whole head


def bind(launch, *names):
    """the named operations of this module on `launch`. Looked up at each call: the launcher modules are imported lazily, and a binding made at import
    keeps whatever stood in for the operation at that moment (a test's stand-in outlived the test)."""
    return tuple(lambda *a, _name=n, **k: globals()[_name](launch, *a, **k) for n in names)


def size(t) -> int:
    return math.prod(t.shape)


def _stream(g, t, rank=None) -> bool:
    """t is a device array of a stream dtype [of this rank]"""
    return g.live(t) and t.dtype in g.floats and (rank is None or len(t.shape) == rank)


def _float(g, t, *also):
    """t as a core reads it: its own dtype when it is one of `also`, else fp32"""
    return g.flat(t) if t.dtype in also else g.to(t, g.xp.float32)


def kda_gates(g, f, dt_bias, A_log, lower_bound: float, heads: int, dk: int):
    """KDA decay lower_bound * sigmoid(exp(A_log[h]) * (f + dt_bias)): fp32 [T, heads, dk] from f [T, heads * dk]; the array form outside the contract"""
    f32, T, C = g.xp.float32, int(f.shape[0]), heads * dk
    if _stream(g, f) and g.has("kda_gates") and 0 < size(f) <= MAX_ELEMS and f.shape[-1] == C and size(A_log) == heads and size(dt_bias) == C:
        return g.run("kda_gates", (g.flat(f.reshape(T, C)), g.to(dt_bias.reshape(-1), f32), g.to(A_log.reshape(-1), f32)), (float(lower_bound), int(dk)),
                     [((T, heads, dk), f32)])[0]
    from . import gdn_block
    from .ops import get_ops
    return gdn_block.kda_gates(get_ops(g.ops), f, dt_bias, A_log, lower_bound, heads, dk)


def gated_norm(g, h, z, w, eps, *, wmod=0, sigmoid_gate=False, gate_first=False):
    """per-head gated RMS norm of a recurrent mixer: h [rows, D] (z's dtype or fp32), z [rows, D] (the output dtype), w [D] (wmod 0) or [wmod, D] (row % wmod)"""
    if not (_stream(g, z) and g.live(h) and g.has("gated_norm")) or tuple(h.shape) != tuple(z.shape) or h.shape[-1] == 0:
        return None
    D = h.shape[-1]
    rows = size(h) // D
    if rows == 0:
        return g.xp.zeros_like(z)
    if rows * D > MAX_ELEMS or size(w) != (wmod or 1) * D or (wmod and rows % wmod):
        return None
    return g.run("gated_norm", (_float(g, h, z.dtype), g.flat(z), g.to(w, g.xp.float32)), (float(eps), int(wmod), int(bool(sigmoid_gate)), int(bool(gate_first))),
                 [(tuple(z.shape), z.dtype)])[0]


def tok_topk(g, sc, k):
    """token top-K of score rows [R, P]: int32 [R, k] key ids of the k best finite scores, ascending by id, ties to the lower id, -1 tail where a row has
    fewer than k finite scores"""
    if not (_stream(g, sc, 2) and g.has("tok_topk")):
        return None
    R, P = sc.shape
    if not (0 < k <= P and 0 < R <= 65535):
        return None
    return g.run("tok_topk", (g.flat(sc),), (int(k),), [((R, int(k)), g.xp.int32)])[0]


def idx_score_post(g, mm, w, lim, n0=0, zinit=False):
    """token-indexer score epilogue: mm [R, H, W] (or [R * H, W]) GEMM product, w [R, H], lim [R] -> fp32 [R, W] = (s + n0 < lim[r]) ? sum_h relu(mm) * w : -inf
    (fp32 sum over h ascending)"""
    if not (_stream(g, mm) and g.live(w) and g.live(lim) and len(w.shape) == 2 and g.has("idx_score_post")):
        return None
    (R, H), W = w.shape, mm.shape[-1]
    if not (0 < R <= 65535 and size(mm) == R * H * W and size(lim) == R):
        return None
    return g.run("idx_score_post", (g.flat(mm), g.to(w, g.xp.float32), g.to(lim, g.xp.int32)), (int(n0), bool(zinit)), [((R, W), g.xp.float32)])[0]


def sparse_gqa(g, q, k, v, idx, valid, scale, sinks=None, pos_q=None, pos_k=None, window=0):
    """attention over the selected key ids, keys read in place: q [T, Hq, D], k / v [N, Hkv, D], idx [T, K <= 4096], valid bool [T, K], D <= 512, optional sinks [Hq]
    and window (pos_q [T], pos_k [N]) -> [T, Hq, D] in q's dtype, fp32 softmax"""
    if not (_stream(g, q, 3) and g.has("sparse_gqa") and k.dtype == q.dtype and v.dtype == q.dtype and len(k.shape) == len(v.shape) == 3 and g.unit_rows(k) and g.unit_rows(v)
            and len(idx.shape) == 2 and 1 <= idx.shape[1] <= 4096 and q.shape[2] <= 512 and q.shape[1] % k.shape[1] == 0):
        return None
    if not window or pos_q is None or pos_k is None:
        pos_q, pos_k, window = None, None, 0
    row = lambda t, dt: None if t is None else g.to(t, dt)
    return g.run("sparse_gqa", (g.flat(q), k, v, g.to(idx, g.xp.int32), g.flat(valid), row(sinks, g.xp.float32), row(pos_q, g.position), row(pos_k, g.position)),
                 (int(window), float(scale)), [(tuple(q.shape), q.dtype)])[0]


def hc_residual(g, x, post, out, comb=None, out_dtype=None):
    """hyper-connection residual: x [R, HC, D], post [R, HC] (or [R, HC, 1]), out [R, D], comb [R, HC, HC] or None -> post * out + comb^T x (comb None: x + post * out),
    fp32 math, one rounding to `out_dtype` (default x's; a wider one widens the stream first)"""
    if not (_stream(g, x, 3) and out.dtype in g.floats and x.shape[1] in g.hc_widths and size(x) and g.has("hc_residual")):
        return None
    R, hc, D = x.shape
    f32, odt = g.xp.float32, out_dtype or x.dtype
    if odt not in (x.dtype, f32) or size(post) != R * hc or size(out) != R * D or (comb is not None and size(comb) != R * hc * hc):
        return None
    return g.run("hc_residual", (g.to(x, odt), g.to(post.reshape(R, hc), f32), _float(g, out.reshape(R, D), odt),
                                 None if comb is None else g.to(comb.reshape(R, hc, hc), f32)), (), [((R, hc, D), odt)])[0]


def project_out(g, y, R, w):
    """y [rows, D] - w * R^T (R y) for R [K <= 32, D]"""
    if not (_stream(g, y, 2) and size(y) and y.shape[1] <= 32768 and R.shape[0] <= 32 and g.has("project_out")):
        return None
    return g.run("project_out", (g.flat(y), g.to(R, g.xp.float32)), (float(w),), [(tuple(y.shape), y.dtype)])[0]


def sign_scores(g, bits, scale, x):
    """first stage of a draft head: x [T, D] against the signs of a head [V, D] (bits int32 [V / 32 rounded up, D / 32, 32]: word w of
    row v at [v / 32, w, v % 32]; scale fp32 [V]) -> fp32 [T, V]"""
    V, D = size(scale), int(x.shape[-1])
    if not (_stream(g, x, 2) and size(x) and D % 256 == 0 and D <= 4096 and g.live(bits) and len(bits.shape) == 3 and size(bits) == -(-V // 32) * D and g.has("sign_scores")):
        return None
    return g.run("sign_scores", (bits, scale, g.flat(x)), (), [((x.shape[0], V), g.xp.float32)])[0]


def head_rescore(g, s, x, w, err, lim, rel: float):
    """second stage of the output head: s [T, V] fp32 logits of a low-bit copy of w [V, D], x [T, D], err [V] = its logit error per unit of |x|, lim [T, 2] =
    (floor, |x|) -> [T, V] fp32: x . w for the rows whose upper bound reaches the floor, s elsewhere"""
    f32 = g.xp.float32
    if not (_stream(g, x, 2) and _stream(g, w, 2) and g.live(s) and s.dtype == f32 and size(s) and tuple(s.shape) == (x.shape[0], w.shape[0]) and x.shape[1] == w.shape[1]
            and size(err) == w.shape[0] and tuple(lim.shape) == (x.shape[0], 2) and g.has("head_rescore")):
        return None
    return g.run("head_rescore", (g.flat(s), g.flat(x), g.flat(w), g.to(err, f32), g.to(lim, f32)), (float(rel),), [(tuple(s.shape), f32)])[0]


def draft_tree(g, tab, root, K: int, kids: int, rows: int):
    """the draft tree of a round built where its table is (spec/tree.build's rows): tab fp32 [S, K + K | K * K] = the K candidates of every position, then their
    probabilities (after each candidate of the one before); root int64 [1] -> (int64 [4, rows]: token | -1, parent, depth, token to feed; fp32 [rows] scores; bool ancestors)"""
    if not (g.live(tab) and tab.dtype == g.xp.float32 and len(tab.shape) == 2 and tab.shape[1] in (2 * K, K + K * K) and 2 <= rows <= 32 and g.live(root) and g.has("draft_tree")):
        return None
    i64 = g.xp.int64
    return g.run("draft_tree", (g.flat(tab), g.to(root.reshape(1), i64)), (int(K), int(kids)), [((4, rows), i64), ((rows,), g.xp.float32), ((rows, rows), g.xp.bool if g.ops == "torch" else g.xp.bool_)])


def group_conv(g, x, base, dyn, gs: int, nb: int, side: int):
    """y[t] = sum_i (base[i] + dyn[t, side, i]) * x[t - i] inside each block of nb rows: x [R, D], base [KS, D], dyn [R, sides, KS, D / gs] (one value per gs columns)"""
    if not (_stream(g, x, 2) and 0 < size(x) <= MAX_ELEMS and gs % 4 == 0 and _stream(g, dyn, 4) and g.live(base) and g.has("group_conv") and g.picks("group_conv", x)):
        return None
    return g.run("group_conv", (g.flat(x), g.to(base, g.xp.float32), g.to(dyn, x.dtype)), (int(gs), int(nb), int(side)), [(tuple(x.shape), x.dtype)])[0]


def stream_write(g, x, u, wr, rt):
    """wide-residual write x [R, S, D] * rt + u [R, D] * wr, gates [S] already rounded to the stream dtype (stream_ops.stream_write_gates), x * rt rounded to it too"""
    if not (_stream(g, x, 3) and size(x) and g.live(u) and tuple(u.shape) == (x.shape[0], x.shape[2]) and size(wr) == size(rt) == x.shape[1] and g.has("stream_write")):
        return None
    f32 = g.xp.float32
    return g.run("stream_write", (g.flat(x), g.to(u, x.dtype), g.to(wr.reshape(-1), f32), g.to(rt.reshape(-1), f32)), (), [(tuple(x.shape), x.dtype)])[0]


def hc_norm(g, x, norm, eps, *, rs_only=False, nf_dtype=None, res=None):
    """grouped (1 + w) RMSNorm of a hyper-connection stream x [R, HC, D] -> (n32, nf): n32 = fp32 normed rows [R, HC, D] (rs_only: the per-row rms factors [R * HC]),
    nf = the `nf_dtype` (default x's) copy [R, HC * D] (nf_dtype False: not written, None). res = (xp, post, out): x is then the OUTPUT buffer of the folded no-comb
    residual xp + post * out, normalised in the same pass (a launcher with `norm_res` reads xp only and returns (n32, nf, the new stream))"""
    if not (_stream(g, x, 3) and size(x) and size(norm) == x.shape[1] * x.shape[2] and g.has("hc_norm")) or not (g.norm_extras or (nf_dtype is not False and (res is None or g.norm_res))):
        return None
    R, hc, D = x.shape
    f32, new = g.xp.float32, res is not None and not g.norm_extras           # new: launches return fresh arrays, the stream is a third output
    nf_dtype = x.dtype if nf_dtype is None else nf_dtype
    if nf_dtype is not False and nf_dtype not in g.floats:
        return None
    if res is not None:
        xp, post, out = res
        if x.dtype not in (xp.dtype, f32):
            return None
        res = (x, g.to(xp, x.dtype), g.to(post.reshape(R, hc), f32), _float(g, out, x.dtype))
    outs = [((R * hc,) if rs_only else (R, hc, D), f32)] + ([] if nf_dtype is False else [((R, hc * D), nf_dtype)]) + ([((R, hc, D), x.dtype)] if new else [])
    r = g.run("hc_norm", (None if res is not None else g.flat(x), g.weight(norm, "hcn", lambda: g.to(norm.reshape(hc, D), f32)), res), (float(eps), bool(rs_only)), outs)
    return (r[0], r[1], r[2]) if new else (r[0], (r[1] if len(r) > 1 else None))


def head_clip(g, x, *, heads: int, dim: int, mode: str, clip: float, scale=None, pos=None, alpha: float = 0.0, floor: float = 1.0):
    """`scale_l2clip` / `l2clip` / `rms` (block_math.head_norm_clip) of x [T, heads * dim] in one launch -> [T, heads, dim]; with pos [T] the temperature
    1 + alpha * log(max((pos + 1) / floor, 1)) is folded in and the result is fp32. flags: 1 rms, 2 scale, 4 temperature"""
    lim, f32, T = g.clip, g.xp.float32, x.shape[0]
    scale = None if mode == "l2clip" else scale
    if not (mode in lim["modes"] and 0 < T <= lim["rows"] and dim <= lim["dim"] and _stream(g, x) and g.clip_on() and g.has("head_clip")
            and (pos is None or lim["pos"])):
        return None
    o, stride, dt = get_ops(g.ops), 0, x.dtype
    if scale is not None:
        if not _stream(g, scale) or not (size(scale) in (dim, heads * dim) or lim["broadcast"]):
            return None
        shape = (dim,) if size(scale) == dim and scale.shape[-1] == dim else (heads, dim)
        stride = 0 if len(shape) == 1 else dim
        if lim["fp32"]:
            dt = g.xp.promote_types(dt, scale.dtype)
        w = scale
        scale = g.weight(w, ("clip", shape), lambda: g.to(w.reshape(shape) if size(w) == math.prod(shape) else o.broadcast(w, shape), f32))
    tau = None
    if pos is not None:
        dt, tau = f32, 1.0 + alpha * o.log(o.clamp_min((o.cast(pos, "float32") + 1.0) * (1.0 / floor), 1.0))
    work = f32 if lim["fp32"] else dt
    flags = (mode == "rms") | (scale is not None) << 1 | (tau is not None) << 2
    y = g.run("head_clip", [g.to(x, f32) if lim["fp32"] else x, scale, tau], (heads, dim, stride, flags, float(clip)), [((T, heads, dim), work)])[0]
    return y if work == dt else g.to(y, dt)


def head_norm_clip(g, ref, x, **kw):
    """the head_norm_clip block: the launch above, else the array form `ref`"""
    y = head_clip(g, x, **kw)
    return ref(x, **kw) if y is None else y


def rope_plan(heads: int, hd: int, dims: int, mode: str, rot_first: bool):
    """rotary over [T, heads, hd] -> (mode id, offset of the rotated block, offset of the copied rest, rotation length), None outside the contract"""
    if mode not in ROPE_MODES or dims <= 0 or dims % 2 or dims > hd or heads > 65535 or (mode == "proportional" and hd % 2):
        return None
    m = ROPE_MODES.index(mode)
    return m, 0 if (m == 2 or rot_first) else hd - dims, dims if rot_first else 0, hd if m == 2 else dims


def rope_heads(g, x, pos, *, dims, base, mode, rot_first, out=None):
    """position-driven rotary over x [T, H, HD]; the rest of each head is copied. `out`: a destination with any row / head strides, where the device takes one"""
    if not (_stream(g, x, 3) and g.unit_rows(x) and g.live(pos) and pos.dtype in (g.xp.int32, g.xp.int64) and tuple(pos.shape) == (x.shape[0],) and g.has("rope_heads")):
        return None
    plan = rope_plan(x.shape[1], x.shape[2], dims, mode, rot_first)
    if plan is None:
        return None
    return g.run("rope_heads", (x, pos), (int(dims), math.log(float(base)), *plan), [(tuple(x.shape), x.dtype)], into=out)[0]


def moe_group(g, flat, k):
    """flat [S] expert ids (E <= 1024) -> (order, inv, idx, rows) [S], idx int32"""
    S = size(flat)
    if not (g.live(flat) and 0 < S <= MAX_ELEMS and g.has("moe_group")):
        return None
    return g.run("moe_group", (g.to(flat, g.xp.int32),), (int(k),), [((S,), t) for t in (g.index, g.index, g.xp.int32, g.index)])


def engram_epilogue(g, x, kvv, kv_b, gate, hc_scale, pre_gamma, valid, eps, round_x=False):
    """n-gram engram epilogue after the kv projection: x [T, hc, D] (D % 4 == 0, D <= 4096), kvv [T, (hc + 1) * D] -> x plus the gated value, x's dtype"""
    if not (_stream(g, x, 3) and g.live(kvv) and g.has("engram_epilogue")):
        return None
    T, hc, D = x.shape
    if not (T > 0 and 0 < D <= 4096 and D % 4 == 0 and [size(a) for a in (kvv, kv_b, gate, hc_scale, pre_gamma, valid)] == [T * (hc + 1) * D, (hc + 1) * D, hc * D, hc * D, D, T]):
        return None
    return g.run("engram_epilogue", (g.flat(x), _float(g, kvv, x.dtype), *(g.to(a.reshape(-1), g.xp.float32) for a in (kv_b, gate, hc_scale, pre_gamma, valid))),
                 (float(eps), int(bool(round_x))), [(tuple(x.shape), x.dtype)])[0]
