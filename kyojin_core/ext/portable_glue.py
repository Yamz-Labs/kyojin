# SPDX-License-Identifier: MIT
"""CUDA/ROCm dispatch of the single-source `portable_glue.cu` kernels. Every `try_portable_*` states its contract, launches the ext op once into fresh
outputs and returns them; None outside the contract (no ext built, not a GPU tensor, a dtype / shape the core does not take)."""
from __future__ import annotations

import functools

try:
    import torch
    _SWIGLU_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
except ImportError:
    torch = None
    _SWIGLU_DTYPES = ()

from kyojin_core.backends import caps
from kyojin_core.graph import block_math as BM
from kyojin_core.graph import glue_ops as GO
from kyojin_core.graph.exl3_block import with_twin
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import derived

_MAX_INT32 = (1 << 31) - 1
FEW_ROWS = 64                  # rows whose next product reads fp16 rows (backends/fp4_rows)
_WEIGHTS: dict = {}            # derived weight copies the launches below read (weight_cache.derived)
_CONSTS: dict = {}             # (C, scale, dtype, device) -> the constant norm weight


def _ext_fn(name):
    """`kyojin_ext.<name>` or None (no ext built, no GPU)."""
    try:
        from kyojin_core import ext as _ext_pkg
        return getattr(_ext_pkg.load_ext(), name, None)
    except Exception:
        return None


def _gpu(t, dim=None, dtype=None, contig=True) -> bool:
    """t is a GPU tensor [of rank dim] [of dtype (one, or a tuple)] [contiguous]"""
    return (torch is not None and torch.is_tensor(t) and t.is_cuda and (dim is None or t.dim() == dim)
            and (dtype is None or (t.dtype in dtype if isinstance(dtype, tuple) else t.dtype == dtype)) and (not contig or t.is_contiguous()))


def _new(like, shape, dtype=None):
    return torch.empty(shape, dtype=dtype or torch.float32, device=like.device)


def _clamp(limit):
    return {"limit": float(limit)} if limit else {}


def _run(name, out, *args, **kw):
    """The one launch of this file: `kyojin_ext.<name>(*args, *out)` -> out (the fresh output, or a tuple of them), None without the op."""
    fn = _ext_fn(name)
    if fn is None:
        return None
    fn(*args, *(out if isinstance(out, tuple) else (out,)), **kw)
    return out


def has_portable_swiglu() -> bool:
    """True when `kyojin_ext` exposes `portable_swiglu`."""
    return _ext_fn("portable_swiglu") is not None


def _swiglu_rows(g, u, out_dtype, limit=0.0):
    """the same product on the rows a decode or verify step has: g / u [R, C] may be columns of one joined product, and an fp32 y carries the saturated fp16
    copy the next product reads (exl3_block.with_twin): one launch for silu, mul, clamp and cast"""
    if _ext_fn("portable_swiglu_rows") is None:
        return None
    if not (_gpu(g, 2, _SWIGLU_DTYPES, contig=False) and _gpu(u, 2, g.dtype, contig=False)) or g.shape != u.shape or g.device != u.device:
        return None
    twin = g.dtype == torch.float32
    if (out_dtype or g.dtype) != g.dtype or not 1 <= g.shape[0] <= FEW_ROWS or g.stride(1) != 1 or u.stride(1) != 1 or not (twin or not (g.is_contiguous() and u.is_contiguous())):
        return None
    out = _run("portable_swiglu_rows", (_new(g, g.shape, g.dtype), _new(g, g.shape, torch.float16) if twin else None), g, u, **_clamp(limit))
    return None if out is None else with_twin(*out) if twin else out[0]


def try_portable_swiglu(g, u, out_dtype=None, limit=0.0):
    """y = silu(g) * u (`ext.portable_swiglu`): g / u contiguous on one device, one shape and float dtype (= out_dtype when given); y is fresh,
    so never aliases them. limit > 0: silu(min(g, limit)) * clamp(u, -limit, limit) in the same launch."""
    if (y := _swiglu_rows(g, u, out_dtype, limit)) is not None:
        return y
    if not (_gpu(g, dtype=_SWIGLU_DTYPES) and _gpu(u, dtype=g.dtype)) or (out_dtype is not None and out_dtype != g.dtype):
        return None
    if g.device != u.device or g.shape != u.shape or g.numel() > _MAX_INT32:
        return None
    return _run("portable_swiglu", torch.empty_like(g), g, u, **_clamp(limit))


def try_portable_rows_cast(w, scale: float = 1.0, pad: int = 0):
    """fp16(w * scale) of a 16-bit matrix [R, K], its rows K + pad elements apart, in one launch, or None"""
    if not _gpu(w, 2, _SWIGLU_DTYPES[:2], contig=False) or w.stride(1) != 1 or w.shape[1] % 8 or _ext_fn("portable_rows_cast") is None:
        return None
    return _run("portable_rows_cast", torch.empty((w.shape[0], w.shape[1] + pad), dtype=torch.float16, device=w.device)[:, :w.shape[1]], w, float(scale))


def try_portable_rmsnorm(x, w, eps: float, *, scale: float = 1.0, C: int | None = None):
    """Single-source RMSNorm (`ext.portable_rmsnorm`, portable_rmsnorm_core) in ONE C++ launch: rows of x [..., C] under w [C] or None (per-head
    layouts: block_math.rms_layout); a scalar `scale` is folded into a cached weight vector. Zero casts when x and w share dtype.
    C: the norm width when it divides x's last one (per head). A 2-D row-strided x (a slice of a wider product) is read in place, no copy."""
    if not _gpu(x, dtype=_SWIGLU_DTYPES, contig=False) or x.dim() < 2:
        return None
    if _ext_fn("portable_rmsnorm") is None or (w is not None and not _gpu(w, 1, x.dtype, contig=False)):
        return None
    C = int(x.shape[-1]) if C is None else int(C)
    if C <= 0 or x.shape[-1] % C or (w is not None and w.shape[0] != C):
        return None
    if w is None:
        key = (C, float(scale), x.dtype, x.device)
        wc = _CONSTS.get(key)
        if wc is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            wc = _CONSTS[key] = torch.full((C,), float(scale), dtype=x.dtype, device=x.device)
    elif scale == 1.0:
        wc = w.contiguous()
    else:
        wc = derived(_WEIGHTS, w, ("rms", float(scale)), lambda: (w.float() * float(scale)).to(x.dtype).contiguous(), eager=True)
        if wc is None:
            return None
    x2 = x if x.dim() == 2 and x.stride(1) == 1 else x.reshape(-1, C).contiguous()
    if x2.numel() > _MAX_INT32:
        return None
    y2 = _run("portable_rmsnorm", torch.empty(x2.shape, dtype=x2.dtype, device=x2.device), x2, wc, float(eps))
    return None if y2 is None else y2.reshape(x.shape)


def try_qr_clip(q, r, sq, sr, thr_q, thr_r, heads, tau=None, table=None):
    """q [T, heads * D] and rel r [T, heads * DR] fp32, clipped like glue_ops.head_clip (+ per-token temperature tau [T]) in ONE launch; table [DR, ext] or
    [ext, DR] -> also the rel-bias table r @ table [T, heads, ext]. -> (q, r) or (q, r, bias), None outside the contract."""
    if _ext_fn("portable_qr_clip") is None or not (_gpu(q, 2, torch.float32) and _gpu(r, 2, torch.float32)):
        return None
    T, D, DR = q.shape[0], q.shape[1] // heads, r.shape[1] // heads
    out = (_new(q, (T, heads, D)), _new(q, (T, heads, DR)))
    ob = None
    if table is not None:
        if table.dtype not in _SWIGLU_DTYPES:
            table = table.float()
        ob = _new(q, (T, heads, table.shape[1] if table.shape[0] == DR else table.shape[0]))
    _ext_fn("portable_qr_clip")(q, sq, r, sr, int(heads), float(thr_q), float(thr_r), tau, table, out[0], out[1], ob)
    return out if ob is None else out + (ob,)


def swiglu(g, u, out_dtype=None, limit=0.0):
    """silu(g) * u in fp32, ONE rounding to out_dtype (default g.dtype): the one SwiGLU entry of every torch backend. The portable core (cuda + hip, one
    source with the Metal entry) when it applies, else the same arithmetic in torch ops (CPU trees, no ext, mixed dtypes).
    limit > 0: the clamped form silu(min(g, limit)) * clamp(u, -limit, limit)."""
    y = try_portable_swiglu(g, u, out_dtype=out_dtype, limit=limit)
    if y is not None:
        return y
    import torch.nn.functional as F
    g, u = g.float(), u.float()
    if limit:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    return (F.silu(g) * u).to(out_dtype or g.dtype)


def rope_pos(x, pos, cs, H, dims):
    """NeoX rope of the first `dims` features of each of the H heads of x [rows, H * HD] fp32 at positions pos [rows] (int32 / int64), the angle row of a position
    gathered from cs [n_pos, dims] = [cos | sin]; the rest of each head passes through. ONE launch (`ext.portable_rope_pos`, every product rounded alone), else the same
    arithmetic in torch ops (bitwise equal: no fused multiply-add on either side)."""
    fn = _ext_fn("portable_rope_pos") if (_gpu(x, 2, torch.float32) and x.shape[1] // H <= 1024 and _gpu(cs, dtype=torch.float32)
                                         and pos.dtype in (torch.int32, torch.int64)) else None
    if fn is not None:
        pos = pos.reshape(-1).contiguous()
        y = torch.empty_like(x)
        fn(x, pos, cs, y, int(H), int(dims))
        return y
    xh, row = x.reshape(x.shape[0], H, -1), cs[pos.reshape(-1).long()][:, None, :]
    c, s = row.chunk(2, -1)
    return torch.cat([BM.rot_neox(get_ops("torch"), xh[..., :dims], torch.cat([c, c], -1), torch.cat([s, s], -1)), xh[..., dims:]], -1).reshape(x.shape)


def rope_head_norm(x2, pos, freqs, *, n_head, rope_dim, eps, norm, inverse):
    """per (token, head) of x2 [T, n_head * head_dim]: optional weight-less RMS, then the interleaved rope of the last `rope_dim` features at angle pos * freqs
    (fp64 table [rope_dim / 2], yarn included, split here into an fp32 hi / lo pair) -> y like x2, ONE launch (`ext.portable_rope_norm`), None when the ext or the GPU is missing."""
    fn = _ext_fn("portable_rope_norm") if (_gpu(x2, 2) and _gpu(pos, dtype=(torch.int32, torch.int64), contig=False)) else None
    if fn is None:
        return None
    hi, lo = derived(_WEIGHTS, freqs, "hilo", lambda: (freqs.float().contiguous(), (freqs - freqs.float().double()).float().contiguous()))
    y = torch.empty_like(x2)
    fn(x2, pos.reshape(-1).contiguous(), hi, lo, y, int(n_head), int(rope_dim), float(eps), bool(norm), bool(inverse))
    return y


def try_portable_exl3_rows(packed, ids, cb, signs):
    """EXL3 trellis embedding rows: gather `ids` from `packed` [n, groups * pw] int16 and decode them to fp32 [len(ids), groups * 256] in ONE launch
    (`ext.portable_exl3_rows`, bitwise weights/exl3_rows.decode_rows), 256-wide ring contract."""
    if not (_gpu(packed, 2, torch.int16) and _gpu(ids, dtype=torch.int64) and ids.numel() <= 65535):
        return None
    if not (_gpu(cb, dtype=torch.float16) and cb.numel() == 65536 and _gpu(signs, 2, torch.float32) and signs.shape[1] == 256):    # size-ok: EXL3 codebook of 2^16 entries, 256-wide sign blocks
        return None
    groups = int(signs.shape[0])
    if groups > 65535 or packed.shape[1] % groups:
        return None
    bits = (packed.shape[1] // groups - 1) * 16
    if bits % 256 or not 1 <= bits // 256 <= 16:
        return None
    return _run("portable_exl3_rows", _new(packed, (ids.numel(), groups * 256)), packed, ids, cb, signs)


def try_portable_topn(sc, n):
    """(values fp32 [R, n] descending, ids int64 [R, n], ok bool [R, n] = isfinite) of the n largest per row of fp32 scores [R, P] in ONE launch: `ext.portable_topn_sel`
    (radix select, caps.topn_select_rows <= P <= 8192, n <= 1024) or `ext.portable_topn_rank` (rank count, P <= 8192); ties to the lower id, i.e. kpool_topn / torch.topk(sorted) order."""
    if not _gpu(sc, 2, torch.float32):
        return None
    R, P = sc.shape
    if not (0 < n <= P <= 8192 and 0 < R <= 65535):
        return None
    op = "portable_topn_sel" if P >= caps.build().topn_select_rows and n <= 1024 and _ext_fn("portable_topn_sel") is not None else "portable_topn_rank"
    out = _run(op, (_new(sc, (R, n)), _new(sc, (R, n), torch.int64), _new(sc, (R, n), torch.uint8)), sc, int(n))
    return None if out is None else (out[0], out[1], out[2].view(torch.bool))


def try_portable_qsa_qnorm(q_raw, q_norm, eps):
    """QSA indexer decode row: fp32 [H, D] = rms(q_raw) * (1 + q_norm) in one launch (`ext.portable_qsa_qnorm`)."""
    if not (_gpu(q_raw, 2, _SWIGLU_DTYPES) and _gpu(q_norm, dtype=torch.float32) and q_norm.numel() == q_raw.shape[1]):
        return None
    return _run("portable_qsa_qnorm", _new(q_raw, q_raw.shape), q_raw, q_norm, float(eps))


def try_portable_qsa_score(q, blk, pos, ratio, scale):
    """fp32 [1, cap] = masked block scores of one decode row (`ext.portable_qsa_score`: relu(q_h . blk[p]) summed over heads * scale, -inf for p >= pos // ratio)."""
    if not (_gpu(q, 2, torch.float32) and _gpu(blk, 2, torch.float32) and blk.shape[1] == q.shape[1]
            and _gpu(pos, dtype=torch.long) and pos.numel() >= 1 and ratio >= 1):
        return None
    return _run("portable_qsa_score", _new(q, (1, blk.shape[0])), q, blk, pos, int(ratio), float(scale))


def try_portable_hc_gates_fin(part, sq, K, scale, base, *, hc, eps, hc_eps, magnitude, iters, outside=False):
    """mHC gates finalize in ONE launch (`ext.portable_hc_gates_fin`, the `portable_hc_gates_fin_core` the Metal gates kernel shares): part fp32 [R, NS, PS] (mixes in slots 0 .. M - 1,
    sum x^2 in slot `sq`), K = hc * D -> (pre [R, hc], post [R, hc], comb [R, hc, hc]) fp32; hc in {2, 3, 4, 8}."""
    if not _gpu(part, 3, torch.float32) or hc not in (2, 3, 4, 8) or int(iters) not in (1, 2, 3, 4, 5, 10, 20):
        return None
    R = part.shape[0]
    return _run("portable_hc_gates_fin", (_new(part, (R, hc)), _new(part, (R, hc)), _new(part, (R, hc, hc))), part, int(sq), int(K), scale.float().contiguous(),
                base.float().contiguous(), float(eps), float(hc_eps), float(magnitude), int(iters), bool(outside), int(hc))


# op of graph/glue_ops -> (ext op, its argument order)
_ENTRY = {
    "kda_gates": ("portable_kda_gates", lambda i, p, o: (*i, o[0], p[1], p[0])),
    "gated_norm": ("portable_gated_rmsnorm", lambda i, p, o: (*i, p[0], o[0], *p[1:])),
    "tok_topk": ("portable_tok_topk", lambda i, p, o: (*i, *p, *o)),
    "idx_score_post": ("portable_idx_score_post", lambda i, p, o: (i[0].reshape(*i[1].shape, -1), *i[1:], *p, *o)),
    "sparse_gqa": ("portable_sparse_gqa", lambda i, p, o: (*i, *p, *o)),
    "hc_residual": ("portable_hc_residual", lambda i, p, o: (*i, *o)),
    "project_out": ("portable_project_out", lambda i, p, o: (*i, *p, *o)),
    "sign_scores": ("portable_sign_scores", lambda i, p, o: (*i, *o)),
    "head_rescore": ("portable_head_rescore", lambda i, p, o: (*i, *p, *o)),
    "stream_write": ("portable_stream_write", lambda i, p, o: (*i, *o)),
    "draft_tree": ("portable_draft_tree", lambda i, p, o: (*i, *p, *o)),
    "group_conv": ("portable_group_conv", lambda i, p, o: (*i, *p, *o)),
    "rope_heads": ("portable_rope_heads", lambda i, p, o: (*i, o[0], *p)),
    "moe_group": ("portable_moe_group", lambda i, p, o: (*i, *p, *o)),
    "engram_epilogue": ("portable_engram_epilogue", lambda i, p, o: (*i, *p, *o)),
    "head_clip": ("portable_head_clip", lambda i, p, o: (i[0].reshape(-1, *p[:2]), i[1], p[4], *o)),
    "hc_norm": ("portable_hc_norm", lambda i, p, o: _hc_norm_args(*i, *p, *o)),
}


def _hc_norm_args(x, nw, res, eps, rs_only, n32, nf=None):
    """flags: 1 rms factors only, 2 no stream copy, 4 folded residual"""
    dst, src, post, out = (None, x, None, None) if res is None else res
    return src, nw, eps, dst, post, out, n32, nf, (1 if rs_only else 0) | (2 if nf is None else 0) | (4 if res is not None else 0)


class _Launch:
    """graph/glue_ops launcher over `kyojin_ext`"""
    xp, ops, floats, hc_widths, norm_extras = torch, "torch", _SWIGLU_DTYPES, (2, 4, 8), True
    index, position = (torch.int32, torch.int64) if torch is not None else (None, None)

    clip = dict(modes=("l2clip", "scale_l2clip"), rows=64, dim=_MAX_INT32, broadcast=False, pos=False, fp32=True)     # decode / verify rows

    def clip_on(self): return True
    def picks(self, op, x, extra=None): return True
    def promote(self, *ts): return functools.reduce(torch.promote_types, (t.dtype for t in ts))
    def has(self, op): return _ext_fn(_ENTRY[op][0]) is not None
    def live(self, t): return torch is not None and torch.is_tensor(t) and t.is_cuda
    def unit_rows(self, t): return t.stride(-1) == 1
    def flat(self, t): return t.contiguous()
    def to(self, t, dtype): return t.to(dtype).contiguous()
    def weight(self, w, tag, make): return derived(_WEIGHTS, w, tag, make)

    def run(self, op, ins, prm, outs, into=None):
        name, args = _ENTRY[op]
        out = tuple(torch.empty(s, dtype=d, device=next(t for t in ins if t is not None).device) for s, d in outs) if into is None else (into,)
        _ext_fn(name)(*args(ins, prm, out))
        return out


LAUNCH = _Launch()
kda_gates, sign_scores, head_rescore, head_clip, head_norm_clip = GO.bind(LAUNCH, "kda_gates", "sign_scores", "head_rescore", "head_clip", "head_norm_clip")
try_portable_gated_norm, try_portable_tok_topk, try_portable_idx_score_post, try_portable_sparse_gqa, try_portable_hc_residual, try_portable_project_out, \
    try_portable_stream_write, try_portable_hc_norm, try_portable_rope_heads, try_portable_moe_group, try_portable_engram_epilogue = GO.bind(
        LAUNCH, "gated_norm", "tok_topk", "idx_score_post", "sparse_gqa", "hc_residual", "project_out", "stream_write", "hc_norm", "rope_heads", "moe_group", "engram_epilogue")
