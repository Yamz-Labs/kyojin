# SPDX-License-Identifier: MIT
"""MLX `mx.fast.metal_kernel` launcher over the shared C++14 `gpu_port.h` + `portable_glue.h` headers.

Uses the EXACT same C++ kernel implementation compiled by `nvcc` (CUDA) and `hipcc` (ROCm HIP):
`gpu_port.h` + `portable_glue.h` are passed verbatim as `header`, and each MLX kernel body is a
2-line call into the shared `portable_*_core` template."""
from __future__ import annotations

import functools
from pathlib import Path
import re

from kyojin_core.graph import glue_ops as GO
from kyojin_core.graph.mixer_math import short_conv_div
from kyojin_core.graph.weight_cache import held

from . import msl as MSL

_CSRC_DIR = Path(__file__).resolve().parents[1] / "csrc"


@functools.lru_cache(maxsize=None)
def _const(dtype: str, *values):
    """One device array per (dtype name, values): eps, the launch parameters, the unused-input dummy."""
    import mlx.core as mx

    return mx.array(list(values), dtype=getattr(mx, dtype))


def combined_header() -> str:
    """Return `gpu_port.h` + `portable_glue.h` concatenated with `#include \"gpu_port.h\"` inlined."""
    port_src = (_CSRC_DIR / "gpu_port.h").read_text(encoding="utf-8")
    glue_src = (_CSRC_DIR / "portable_glue.h").read_text(encoding="utf-8")
    glue_inlined = re.sub(r'^\s*#include\s+"gpu_port\.h"\s*$', "", glue_src, flags=re.M)
    # Strip `#pragma once` when concatenated into one header string
    port_clean = re.sub(r"^\s*#pragma\s+once\s*$", "", port_src, flags=re.M)
    glue_clean = re.sub(r"^\s*#pragma\s+once\s*$", "", glue_inlined, flags=re.M)
    return port_clean + "\n" + glue_clean


_MLX_CTX_TG = (
    "GpuCtx{threadgroup_position_in_grid.x, threadgroup_position_in_grid.y, "
    "thread_position_in_threadgroup.x, threads_per_threadgroup.x, "
    "thread_index_in_simdgroup, simdgroup_index_in_threadgroup, 0u, 0u}"
)
_MLX_CTX_GRID = "GpuCtx{0u, 0u, 0u, 1u, 0u, 0u, thread_position_in_grid.x, thread_position_in_grid.y}"

_SHM = "    GPU_SHM_DECL float part[32];\n"


def _kb(inputs: str, outputs: str, templates: str, body: str) -> dict:
    """One kernel: names space separated, `body` = the MSL lines that call the shared `portable_*_core`."""
    return {"inputs": inputs.split(), "outputs": outputs.split(), "templates": templates.split(), "body": body}


KERNEL_BODIES: dict[str, dict] = {
    **{name: _kb(f"x r {'v ' * post}w eps", "hout nout", "T IT D", "    GPU_SHM_DECL float part[64];\n    portable_add_rmsnorm_held_core"
                 f"<T, IT, {str(post).lower()}>(x, r, {'v' if post else 'w'}, w, eps[0], eps[{int(post)}], hout, nout, D, part, {_MLX_CTX_TG});\n")
       for name, post in (("add_rmsnorm", False), ("norm_add_rmsnorm", True))},
    "rmsnorm": _kb("x w eps", "y", "T D", _SHM + f"    portable_rmsnorm_core<T>(x, w, eps[0], y, D, part, {_MLX_CTX_TG});\n"),
    # h [rows, D] of any float dtype TH, z / out of dtype T, per-head weight rows (WMOD), silu | sigmoid gate (SIG), gate-first order (GF)
    "gated_norm": _kb("h z w eps rows", "out", "T TH D WMOD SIG GF", f"    portable_gated_norm_core<TH, T, T>(h, z, w, eps[0], out, D, rows[0], WMOD, SIG, GF, {_MLX_CTX_TG});\n"),
    # x [rows, D] -> y per-head clip (NH heads per token; SS = D: per-head scale rows, 0: one vector); tau [rows / NH]
    "head_clip": _kb("x sx tau thr", "y", "T TO TS NH D SS FLAGS",
                     _SHM + f"    portable_head_clip_core<T, TO>(x, sx, tau, y, NH, D, SS, thr[0], FLAGS, part, {_MLX_CTX_TG});\n"),
    # short conv over [hist; x] with the shifted history nh (+ the l2clip / rms epilogue over `Wt` channels)
    "short_conv": _kb("x hist w dyn prm fprm", "y nh", "T TH TW TD FLAGS",
                      _SHM + "    const ScShape s{prm[0], prm[1], prm[2], prm[3], prm[4], prm[0], prm[0], prm[5], 0u, prm[1]};\n"
                      "    const gpu_u32 t = threadgroup_position_in_grid.y;\n"
                      f"    portable_short_conv_core<T, T, TH, TW, TD>(x, hist, nh, w, dyn, (GPU_CDEV float*)nullptr, y + gpu_u64(t) * s.C, s, int(t), 0, fprm[0], fprm[1], FLAGS, part, {_MLX_CTX_TG});\n"),
    "swiglu": _kb("g u", "y", "T N", f"    portable_swiglu_core<T>(g, u, y, N, 0.0f, {_MLX_CTX_GRID});\n"),
    "kda_gates": _kb("f dt alog prm", "g", "T N C DK", f"    portable_kda_gates_core<T>(f, dt, alog, g, N, C, DK, prm[0], {_MLX_CTX_GRID});\n"),
    "rope_neox": _kb("x cs sn", "y", "T D H", f"    portable_rope_core<T, false>(x, cs, sn, y, D, H, {_MLX_CTX_GRID});\n"),
    "rope_interleaved": _kb("x cs sn", "y", "T D H", f"    portable_rope_core<T, true>(x, cs, sn, y, D, H, {_MLX_CTX_GRID});\n"),
    "rope_heads": _kb("x pos prm iprm", "y", "T",
                      "    const gpu_u64 st = gpu_u64(iprm[6]) * gpu_u64(iprm[0]);\n"
                      "    const gpu_u64 sh = gpu_u64(iprm[0]);\n"
                      "    portable_rope_heads_core<T>(x, float(pos[threadgroup_position_in_grid.x]), y, st, sh, st, sh, prm[0], gpu_u32(iprm[6]), gpu_u32(iprm[0]), gpu_u32(iprm[1]), gpu_u32(iprm[2]), "
                      f"gpu_u32(iprm[3]), gpu_u32(iprm[4]), gpu_u32(iprm[5]), {_MLX_CTX_TG});\n"),
    "moe_group": _kb("flat iprm", "order inv idx rows", "",
                     "    GPU_SHM_DECL gpu_u32 cnt[1024];\n    GPU_SHM_DECL gpu_u32 cur[1024];\n    GPU_SHM_DECL gpu_u32 scan[1024];\n"
                     f"    portable_moe_group_core(flat, iprm[0], iprm[1], order, inv, idx, rows, cnt, cur, scan, {_MLX_CTX_TG});\n"),
    "project_out": _kb("y r w iprm", "out", "T", _SHM + f"    portable_project_out_core<T>(y, r, w[0], out, iprm[0], iprm[1], part, {_MLX_CTX_TG});\n"),
    "sign_scores": _kb("bits scale x iprm", "s", "TX",
                       f"    GPU_SHM_DECL gpu_f16 lut[PORTABLE_SIGN_MAXD * 4u];\n    portable_sign_scores_core<TX>((GPU_CDEV gpu_u32*)bits, scale, x, s, iprm[0], iprm[1], lut, {_MLX_CTX_TG});\n"),
    "sign_scores_group": _kb("bits scale x iprm", "s", "TX",
                             f"    GPU_SHM_DECL gpu_f16 lut[PORTABLE_SIGN_MAXD * 4u];\n    portable_sign_scores_group_core<TX>((GPU_CDEV gpu_u32*)bits, scale, x, s, iprm[0], iprm[1], iprm[2], lut, {_MLX_CTX_TG});\n"),
    "head_rescore": _kb("s x w err lim rel iprm", "out", "TX TW", f"    portable_head_rescore_core<TX, TW>(s, x, w, err, lim, out, iprm[0], iprm[1], rel[0], {_MLX_CTX_TG});\n"),
    "stream_read": _kb("x g w eps", "y", "T S D", _SHM + f"    portable_stream_read_core<T>(x, g, w, eps[0], y, S, D, part, {_MLX_CTX_TG});\n"),
    "slot_sum_norm": _kb("y s w eps", "out", "T K D", _SHM + "    portable_slot_sum_norm_core<T, K>(y, s, w, eps[0], out, D, part, " + _MLX_CTX_TG + ");\n"),
    **{f"stream_write_read{n}": _kb("x u u2 wr rt g w eps", "out y0" + " y1" * (n - 1), "T S D TWO",
                                    f"    GPU_SHM_DECL float part[{32 * n}];\n    portable_stream_write_read_core<T, S, {n}, TWO>(x, u, u2, wr, rt, g, w, eps[0], out, y0, "
                                    f"y{n - 1}, D, part, {_MLX_CTX_TG});\n") for n in (1, 2)},
    "stream_write": _kb("x u wr rt iprm", "out", "T", f"    portable_stream_write_core<T>(x, u, wr, rt, out, iprm[0], iprm[1], gpu_u64(iprm[2]), {_MLX_CTX_GRID});\n"),
    "draft_tree": _kb("tab root iprm", "out score anc", "", f"    GPU_SHM_DECL uint words[32];\n    portable_draft_tree_core(tab, root[0], out, score, (device unsigned char*)anc, iprm[0], iprm[1], iprm[2], iprm[3], iprm[4], words, {_MLX_CTX_TG});\n"),
    "group_conv": _kb("x base dyn iprm", "y", "T", f"    portable_group_conv_core<T>(x, base, dyn, y, iprm[0], iprm[1], iprm[2], iprm[3], iprm[4], iprm[5], iprm[6], {_MLX_CTX_GRID});\n"),
    "hc_norm": _kb("x nw eps iprm", "n32 nf", "T TF",
                   _SHM + f"    portable_hc_norm_core<T, TF, T>(x, nw, eps[0], (GPU_DEV T*)nullptr, (GPU_CDEV float*)nullptr, (GPU_CDEV T*)nullptr, n32, nf, iprm[0], iprm[1], iprm[2], part, {_MLX_CTX_TG});\n"),
    # the same with the no-comb residual xs = x + post * res folded in (flag 4)
    "hc_norm_res": _kb("x nw eps iprm post res", "n32 nf xs", "T TF",
                       _SHM + f"    portable_hc_norm_core<T, TF, T>(x, nw, eps[0], xs, post, res, n32, nf, iprm[0], iprm[1], iprm[2], part, {_MLX_CTX_TG});\n"),
    "hc_residual": _kb("x post out comb iprm", "y", "T TO HC VEC", f"    portable_hc_residual_core<T, HC, VEC>(x, post, out, comb, iprm[0], y, iprm[1], {_MLX_CTX_GRID});\n"),
    "tok_topk": _kb("sc iprm", "out", "T",
                    "    GPU_SHM_DECL float wsum[240];\n    GPU_SHM_DECL gpu_u32 cnt[264];\n"
                    f"    portable_tok_topk_core<T>(sc, out, iprm[0], iprm[1], wsum, cnt, {_MLX_CTX_TG});\n"),
}
# the three launches of the token top-K on long rows (portable_tok_pick_*_core, the plan of portable_glue.cu _launch_tok_pick). `work` is counted in by the second
# through a const_cast; its other output orders the third after it
_PICK_SHM = "    GPU_SHM_DECL gpu_u32 cnt[264];\n"
KERNEL_BODIES["tok_pick_bound"] = _kb("sc iprm", "work", "T", _PICK_SHM + "    GPU_SHM_DECL gpu_u32 hist[256];\n"
    f"    portable_tok_pick_bound_core<T>(sc, work, iprm[0], iprm[1], hist, cnt, {_MLX_CTX_TG});\n")
KERNEL_BODIES["tok_pick_keep"] = _kb("sc work iprm", "cand", "T", _PICK_SHM +
    f"    portable_tok_pick_keep_core<T>(sc, const_cast<GPU_DEV gpu_u32*>(work), cand, iprm[0], iprm[1], cnt, {_MLX_CTX_TG});\n")
KERNEL_BODIES["tok_pick_rank"] = _kb("sc work cand iprm", "out", "T", _PICK_SHM + "    GPU_SHM_DECL gpu_u32 hist[256];\n    GPU_SHM_DECL gpu_u32 pool[TOK_PICK_POOL];\n"
    f"    portable_tok_pick_rank_core<T>(sc, work, cand, out, iprm[0], iprm[1], pool, hist, cnt, {_MLX_CTX_TG});\n")
SC_SLOTS = 16                                        # sessions of one short_conv launch: their histories + 7 other bindings
# rows [N * T, C] of N sessions, T each: row t belongs to session t / T, whose history is its own buffer and whose next history is nh[session]
KERNEL_BODIES["short_conv_sessions"] = _kb(
    "x w dyn prm fprm " + " ".join(f"hist{i}" for i in range(SC_SLOTS)), "y nh", "T TH TW TD FLAGS",
    _SHM + "    const ScShape s{prm[0], prm[1], prm[2], prm[3], prm[4], prm[0], prm[0], prm[5], 0u, prm[1]};\n"
    "    const gpu_u32 row = threadgroup_position_in_grid.y, se = row / s.rows, t = row % s.rows;\n"
    f"    GPU_CDEV TH* hist = {MSL.pick('hist', SC_SLOTS, cond='se == {}u')};\n"
    "    portable_short_conv_core<T, T, TH, TW, TD>(x + gpu_u64(row - t) * s.sx, hist, nh + gpu_u64(se) * (s.k - 1u) * s.C, w, (FLAGS & PORTABLE_SC_DYN) != 0u ? dyn + gpu_u64(row - t) * s.sdyn : dyn,\n"
    f"        (GPU_CDEV float*)nullptr, y + gpu_u64(row) * s.C, s, int(t), 0, fprm[0], fprm[1], FLAGS, part, {_MLX_CTX_TG});\n")
# rows [N * ROWS, 3 D] of N sessions, ROWS each, every history in its own buffer; seq [N, K - 1 + ROWS, D]
for _n, _S in (("gated_conv", 1), ("gated_conv_sessions", SC_SLOTS)):
    KERNEL_BODIES[_n] = _kb(
        "bcx w nrow " + " ".join(f"hist{i}" for i in range(_S)), "y seq", "T TW K D",
        "    const gpu_u32 ROWS = nrow[0], row = thread_position_in_grid.y, se = row / ROWS, t = row % ROWS;\n"
        f"    GPU_CDEV float* hist = {MSL.pick('hist', _S, cond='se == {}u') if _S > 1 else 'hist0'};\n"
        "    portable_gated_conv_core<T, TW, K>(bcx + gpu_u64(row - t) * (3u * D), hist, w, y + gpu_u64(row - t) * D, seq + gpu_u64(se) * ((K - 1u + ROWS) * D), D, t,\n"
        f"        {_MLX_CTX_GRID});\n")
KERNEL_BODIES["idx_score_post"] = _kb("mm w lim n0", "out", "T H_ Z_",     # n0 = [first key, keys W]: W grows with the context, so it is no template
    f"    portable_idx_score_post_core<T>(mm, w, lim, n0[0], out, H_, n0[1], Z_, {_MLX_CTX_GRID});\n")
KERNEL_BODIES["sparse_gqa"] = _kb("q k v idx valid sinks pq pk iprm fprm", "out", "T",
    "    threadgroup float qs[PORTABLE_SGQA_MAXD];\n    threadgroup float sc[PORTABLE_SGQA_MAXK];\n    threadgroup float part[32];\n"
            "    portable_sparse_gqa_core<T>(q, k, v, idx, valid, sinks, pq, pk, out, iprm[0], iprm[1], iprm[2], iprm[3], (gpu_u64)iprm[4], (gpu_u64)iprm[5], (gpu_u64)iprm[6], (gpu_u64)iprm[7],\n"
            f"        fprm[0], (long)iprm[8], iprm[9], qs, sc, part, {_MLX_CTX_TG});\n")
KERNEL_BODIES["engram_epilogue"] = _kb("x kvv kb gate hcs pg live iprm eps", "out", "XT KT",
    "    GPU_SHM_DECL float p0[32], p1[32], p2[32], p3[32];\n"
            f"    portable_engram_epilogue_core<XT, KT>(x, kvv, kb, gate, hcs, pg, live, out, iprm[0], iprm[1], eps[0], iprm[2], p0, p1, p2, p3, {_MLX_CTX_TG});\n")
MOE_ROUTE_MAX_E = 1024


def get_kernel(op_name: str):
    """Build and cache `mx.fast.metal_kernel` for `op_name` over `gpu_port.h` + `portable_glue.h`."""
    from . import kernels as KN

    hit = KN._cache.get(("gp", op_name))             # per-launch path: no argument is built on a hit
    if hit is not None:
        return hit
    spec = KERNEL_BODIES[op_name]
    return KN._kern(("gp", op_name), name=lambda: f"gp_{op_name}", input_names=list(spec["inputs"]), output_names=list(spec["outputs"]),
                    header=lambda: combined_header() + f"\n#define MOE_ROUTE_MAX_E {MOE_ROUTE_MAX_E}\n", source=spec["body"])


def _run(op: str, inputs: list, grid: tuple, tg: int, outs: list, template=(), **kw):
    """One launch of the kernel `op`: outs = [(shape, dtype)] -> the output arrays."""
    return get_kernel(op)(inputs=inputs, template=list(template), grid=grid, threadgroup=(tg, 1, 1),
                          output_shapes=[o[0] for o in outs], output_dtypes=[o[1] for o in outs], **kw)


def _add_norm(op, x, r, norms, eps):
    """norms: the weights, the one of h last; eps: theirs"""
    D = x.shape[-1]
    if D % 4:                                           # the kernel reads 4 elements at once
        mx = LAUNCH.xp
        for v, e in zip(norms[:-1], eps):
            r = mx.fast.rms_norm(r, v, e)
        h = x.astype(mx.float32) + r.astype(mx.float32)
        h = (mx.clip(h, -65504.0, 65504.0) if x.dtype == mx.float16 else h).astype(x.dtype)
        return h, mx.fast.rms_norm(h, norms[-1], eps[-1])
    tg = _simd(D, 128)
    return tuple(_run(op, [x, r, *norms, _const("float32", *eps)], (x.size // D * tg, 1, 1), tg, [(x.shape, x.dtype)] * 2, [("T", x.dtype), ("IT", -(-D // (4 * tg))), ("D", D)]))


def add_rmsnorm(x, r, w, eps: float):
    """h = x + r and rms_norm(h, w, eps) in one launch. x, r [.., D] and w [D] of one 16-bit dtype"""
    if x.size == 0:
        h = x + r
        return h, h
    return _add_norm("add_rmsnorm", x, r, (w,), (float(eps),))


def norm_add_rmsnorm(x, y, v, w, eps_y: float, eps_h: float):
    """h = x + rms_norm(y, v, eps_y) and rms_norm(h, w, eps_h) in one launch, the bits of the two norms and the add. x, y [rows, D] and v, w [D] of one 16-bit dtype"""
    return _add_norm("norm_add_rmsnorm", x, y, (v, w), (float(eps_y), float(eps_h)))


def short_conv(x, hist, taps, *, k: int, heads: int, dyn=None, dim: int = 0, mode=None, clip: float = 0.0):
    """One launch of the short causal conv + history shift on portable_short_conv_core: x [T, C], hist [k - 1, C], taps [C, k], dyn [T, heads, k]
    -> (y in x.dtype, new_hist in hist.dtype). hist as a list: x / dyn hold the T / len(hist) rows of each of up to SC_SLOTS sessions, new_hist [N, k - 1, C]. mode "l2clip" | "rms" (dim <= 512): the head norm of the converted values, y [T, heads, dim]."""
    T, C = int(x.shape[0]), int(x.shape[1])
    Wt = int(dim) if mode else 128
    tg = (128 if dim >= 128 else 64 if dim >= 64 else 32) if mode else 32 * -(-min(C, Wt) // 32)
    dynamic = dyn is not None
    d = dyn.reshape(T, heads, k) if dynamic else taps
    flags = (4 if dynamic else 0) | ({"l2clip": 16, "rms": 32}[mode] | 64 if mode else 0)          # PORTABLE_SC_DYN / L2CLIP / RMS / ROUND
    ses = hist if isinstance(hist, list) else None
    prm = _const("uint32", C, Wt, int(k), T // len(ses) if ses else T, C // int(heads) if dynamic else C, int(heads) * int(k))
    fprm = _const("float32", 1.0 / short_conv_div(k, dynamic), float(clip))
    shape = (T, int(heads), Wt) if mode else (T, C)
    th = ses[0].dtype if ses else hist.dtype
    op, ins, new = ("short_conv_sessions", [x, taps, d, prm, fprm, *ses, *[ses[0]] * (SC_SLOTS - len(ses))], (len(ses), k - 1, C)) if ses else (
        "short_conv", [x, hist, taps, d, prm, fprm], (k - 1, C))
    return tuple(_run(op, ins, (-(-C // Wt) * tg, T, 1), tg, [(shape, x.dtype), (new, th)],
                      [("T", x.dtype), ("TH", th), ("TW", taps.dtype), ("TD", d.dtype), ("FLAGS", flags)]))


def gated_conv(bcx, hists, taps):
    """bcx [N * T, 3 D] = T rows of each of N <= SC_SLOTS sessions, hists = their fp32 [k - 1, D], taps [D, k] -> (y [N * T, D] in bcx.dtype,
    seq fp32 [N, k - 1 + T, D]), one launch"""
    N, R, (D, k) = len(hists), bcx.shape[0], taps.shape
    op, bound = ("gated_conv", hists) if N == 1 else ("gated_conv_sessions", [*hists, *[hists[0]] * (SC_SLOTS - N)])
    return tuple(_run(op, [bcx, taps, _u32(R // N), *bound], (D, R, 1), min(256, D), [((R, D), bcx.dtype), ((N, k - 1 + R // N, D), hists[0].dtype)],
                      [("T", bcx.dtype), ("TW", taps.dtype), ("K", k), ("D", D)]))


def _head_clip(ins, prm, outs):
    (x, sc, tau), (heads, dim, stride, flags, thr) = ins, prm
    tg = min(1024, max(32, 32 * (-(-dim // 128))))
    T, odt = outs[0][0][0], outs[0][1]
    return _run("head_clip", [x.reshape(T * heads, dim), _const("float32", 0.0) if sc is None else sc.reshape(-1), _const("float32", 1.0) if tau is None else tau,
                              _const("float32", thr)], (T * heads * tg, 1, 1), tg, outs,
                [("T", x.dtype), ("TO", odt), ("TS", LAUNCH.xp.float32), ("NH", int(heads)), ("D", int(dim)), ("SS", int(stride)), ("FLAGS", int(flags))])


PICK_MIN, _PICK_SPAN, _PICK_WORK = 16384, 4096, 8                                # portable_glue.h TOK_PICK_*


def _tok_pick(sc, k: int):
    """rows of more than PICK_MIN keys: a sampled bound, the keys from it on, their ranking (portable_tok_pick_*_core)"""
    mx = LAUNCH.xp
    R, P = sc.shape
    prm, T, row = _u32(P, k), [("T", sc.dtype)], (256, R, 1)
    (work,) = _run("tok_pick_bound", [sc, prm], row, 256, [((R, _PICK_WORK), mx.uint32)], T)
    (cand,) = _run("tok_pick_keep", [sc, work, prm], (-(-P // _PICK_SPAN) * 256, R, 1), 256, [((R, 2 * k + 4096, 2), mx.uint32)], T)
    return _run("tok_pick_rank", [sc, work, cand, prm], row, 256, [((R, k), mx.int32)], T)[0]


def _u32(*values):
    import mlx.core as mx
    return mx.array(values, dtype=mx.uint32)


def _f32(value):
    import mlx.core as mx
    return mx.array([value], dtype=mx.float32)


def _simd(width: int, per: int) -> int:
    """threads of one row's threadgroup: a simdgroup per `per` values, 32 .. 1024"""
    return min(1024, 32 * -(-width // per))


# op of graph/glue_ops -> its Metal launch: kernel inputs, grid, threadgroup, template
def stream_read(x, g, w, eps: float):
    """x [R, S, D], gates g [S], norm w [D], one 16-bit dtype -> [R, D]: mx.fast.rms_norm((x * g).sum(1), w, eps), bit-equal, in one launch"""
    R, S, D = x.shape
    tg = _simd(D, 128)
    return _run("stream_read", [x, g, w, _const("float32", eps)], (R * tg, 1, 1), tg, [((R, D), x.dtype)], [("T", x.dtype), ("S", S), ("D", D)])[0]


def slot_sum_norm(y, s, w, eps: float):
    """rms_norm(sum_k y [R * K, D] * s [R, K] rounded to y's dtype, w [D], eps) -> [R, D] in one launch, the bits of the two (D <= 4096, D % 4 == 0)"""
    (R, K), D = s.shape, y.shape[-1]
    tg = _simd(D, 128)
    return _run("slot_sum_norm", [y, s, w, _const("float32", eps)], (R * tg, 1, 1), tg, [((R, D), y.dtype)], [("T", y.dtype), ("K", K), ("D", D)])[0]


def stream_write_read(x, u, u2, wr, rt, g, w, eps: float):
    """stream_write(x [R, S, D], u [R, D] (+ u2)), then the NR reads of gates g [NR, S] and norms w [NR, D]: ([R, S, D], NR x [R, D]) in one launch. Every array in
    x's 16-bit dtype but wr / rt (fp32); wr, rt and g hold at least 8 values (MLX binds a shorter input in another address space)"""
    (R, S, D), NR = x.shape, w.shape[0]
    tg = _simd(D, 128)
    return _run(f"stream_write_read{NR}", [x, u, u if u2 is None else u2, wr, rt, g, w, _const("float32", eps)], (R * tg, 1, 1), tg,
                [(x.shape, x.dtype), *[((R, D), x.dtype)] * NR], [("T", x.dtype), ("S", S), ("D", D), ("TWO", u2 is not None)])


def _kda_gates(i, p, o):
    (T, _, dk), C, N = o[0][0], i[0].shape[1], i[0].size
    return _run("kda_gates", [*i, _f32(p[0])], (((N + 3) // 4 + 255) // 256 * 256, 1, 1), 256, o, [("T", i[0].dtype), ("N", N), ("C", C), ("DK", dk)])


def _gated_norm(i, p, o):
    h, z, w = i
    D, (eps, wmod, sig, gf) = h.shape[-1], p
    rows = h.size // D                                  # one simdgroup per row, 4 rows per threadgroup; the count is data: a template builds one pipeline per prompt length
    return _run("gated_norm", [h, z, w, _const("float32", eps), _u32(rows)], (-(-rows // 4) * 128, 1, 1), 128, o,
                [("T", z.dtype), ("TH", h.dtype), ("D", D), ("WMOD", wmod), ("SIG", sig), ("GF", gf)])


def _tok_topk(i, p, o):
    sc, k = i[0], p[0]
    R, P = sc.shape
    if P > PICK_MIN:
        return [_tok_pick(sc, k)]
    if R * P < 8:                                       # MLX binds an input under 8 elements as `constant`: widen the rows with keys nothing selects
        mx = LAUNCH.xp
        sc, P = mx.pad(sc, ((0, 0), (0, 8 - P)), constant_values=-mx.inf), 8
    return _run("tok_topk", [sc, _u32(P, k)], (256, R, 1), 256, o, [("T", sc.dtype)])


def _idx_score_post(i, p, o):
    (R, W), H = o[0][0], i[1].shape[1]
    return _run("idx_score_post", [*i, _u32(p[0], W)], (W, R, 1), 256, o, [("T", i[0].dtype), ("H_", H), ("Z_", int(p[1]))])


def _sparse_gqa(i, p, o):
    q, k, v, idx, valid, sinks, pos_q, pos_k = i
    (T, Hq, D), Hkv, no = q.shape, k.shape[1], _const("int32", 0)
    flags = (1 if sinks is not None else 0) | (2 if pos_q is not None else 0)
    return _run("sparse_gqa", [q, k, v, idx, valid, _const("float32", 0.0) if sinks is None else sinks, no if pos_q is None else pos_q, no if pos_k is None else pos_k,
                               _u32(Hq, Hq // Hkv, idx.shape[1], D, Hkv * D, D, Hkv * D, D, p[0], flags), _f32(p[1])], (Hq * 256, T, 1), 256, o, [("T", q.dtype)])


def _hc_residual(i, p, o):
    x, post, out, comb = i
    R, HC, D = x.shape
    return _run("hc_residual", [x, post, out, _const("float32", 0.0) if comb is None else comb, _const("uint32", 0 if comb is None else 1, D)],
                (-(-D // 4), R, 1), min(256, -(-D // 4)), o, [("T", x.dtype), ("TO", out.dtype), ("HC", HC), ("VEC", 4)])


def _head_rescore(i, p, o):
    x, w = i[1], i[2]
    V, D = w.shape
    return _run("head_rescore", [*i, _const("float32", p[0]), _const("uint32", V, D)], (-(-V // 256) * 256, x.shape[0], 1), 256, o, [("TX", x.dtype), ("TW", w.dtype)])


def _sign_scores(i, p, o):
    x = i[2]
    V, (T, D) = i[1].size, x.shape
    if T == 1:
        return _run("sign_scores", [*i, _const("uint32", V, D)], (-(-V // 1024) * 256, 1, 1), 256, o, [("TX", x.dtype)])
    return _run("sign_scores_group", [*i, _const("uint32", V, D, T)], (-(-V // 1024) * 256, -(-T // 4), 1), 256, o, [("TX", x.dtype)])      # 4: PORTABLE_SIGN_GROUP


def _project_out(i, p, o):
    y, r = i
    rows, D = y.shape
    tg = 128 if D <= 4096 else (D + 1023) // 1024 * 32              # portable_project_out_threads
    return _run("project_out", [y, r, _f32(p[0]), _u32(D, r.shape[0])], (rows * tg, 1, 1), tg, o, [("T", y.dtype)])


def _stream_write(i, p, o):
    _, S, D = i[0].shape
    return _run("stream_write", [*i, _u32(S, D, i[0].size)], (-(-i[0].size // 4), 1, 1), 256, o, [("T", i[0].dtype)])


def _draft_tree(i, p, o):
    (tab, root), (K, kids) = i, p
    return _run("draft_tree", [tab, root, _u32(tab.shape[0], K, (tab.shape[1] - K) // K, kids, o[1][0][0])], (64, 1, 1), 64, o, [])


def _group_conv(i, p, o):
    x, base, dyn = i
    gs, nb, side = p
    return _run("group_conv", [x, base, dyn, _u32(*x.shape, base.shape[0], gs, nb, dyn.shape[1], side)], (x.size // 4, 1, 1), 256, o, [("T", x.dtype)])


def _hc_norm(i, p, o):
    res, (eps, rs_only) = i[2], p
    x = i[0] if res is None else res[1]
    R, HC, D = x.shape
    tg = _simd(D, 128)
    return _run("hc_norm" if res is None else "hc_norm_res",
                [x, i[1], _const("float32", eps), _const("uint32", HC, D, (1 if rs_only else 0) | (0 if res is None else 4)), *(() if res is None else res[2:])],
                (R * HC * tg, 1, 1), tg, o, [("T", x.dtype), ("TF", o[1][1])])


def _rope_heads(i, p, o):
    x, pos = i
    (T, H, hd), (dims, log_base, *plan) = x.shape, p
    tg = min(256, 32 * -(-max(dims // 2, (hd + 3) // 4) // 32))
    import mlx.core as mx
    return _run("rope_heads", [x, pos.astype(mx.int32), _f32(log_base), mx.array([hd, dims, *plan, H], dtype=mx.int32)], (T * tg, -(-H // 8), 1), tg, o, [("T", x.dtype)])      # 8 = PORTABLE_ROPE_GROUP


def _moe_group(i, p, o):
    return _run("moe_group", [i[0], _u32(i[0].size, p[0])], (1024, 1, 1), 1024, o)


def _engram_epilogue(i, p, o):
    T, hc, D = i[0].shape
    return _run("engram_epilogue", [*i, _u32(D, hc, p[1]), _f32(p[0])], (hc * 256, T, 1), 256, o, [("XT", i[0].dtype), ("KT", i[1].dtype)])


_ENTRY = {f.__name__[1:]: f for f in (_kda_gates, _sign_scores, _gated_norm, _tok_topk, _idx_score_post, _sparse_gqa, _hc_residual, _project_out, _head_rescore, _stream_write, _draft_tree, _group_conv, _hc_norm, _rope_heads,
                                      _moe_group, _engram_epilogue, _head_clip)}


class _Launch:
    """graph/glue_ops launcher over `mx.fast.metal_kernel` (which takes any strides: operands need no copy)"""
    ops, hc_widths, norm_extras = "mlx", range(1, 9), False
    norm_res = True                                            # hc_norm takes a residual to fold and returns the new stream

    def __init__(self):
        self._weights = {}

    @functools.cached_property
    def xp(self):
        import mlx.core as mx
        return mx

    @functools.cached_property
    def _metal(self): return self.xp.metal.is_available()
    @functools.cached_property
    def floats(self): return (self.xp.float16, self.xp.bfloat16, self.xp.float32)
    @functools.cached_property
    def index(self): return self.xp.uint32
    @functools.cached_property
    def position(self): return self.xp.int32

    clip = dict(modes=("scale_l2clip", "l2clip", "rms"), rows=1 << 30, dim=512, broadcast=True, pos=True, fp32=False)

    def clip_on(self):
        from . import hybrid_ops_metal
        return hybrid_ops_metal.enabled() and self.xp.default_device() == self.xp.gpu

    def picks(self, op, x, extra=None):
        if op == "stream_write":                               # an fp32 stream keeps the array form
            return x.dtype != self.xp.float32 and self.xp.default_device() == self.xp.gpu
        return self.xp.default_device() == self.xp.gpu and self._metal and (extra is None or (x.shape[0] >= 64 and x.shape[-1] % 4 == 0))      # hc_residual: with a comb only a prompt chunk

    def has(self, op): return True
    def live(self, t): return self._metal and isinstance(t, self.xp.array)                # a metal_kernel launches on the GPU whatever the default device is
    def unit_rows(self, t): return True
    def flat(self, t): return t
    def to(self, t, dtype): return t if t.dtype == dtype else t.astype(dtype)
    def promote(self, *ts): return functools.reduce(lambda a, b: a if a == b else self.xp.float32, (t.dtype for t in ts))
    def weight(self, w, tag, make): return held(self._weights, (w,), tag, make)
    def run(self, op, ins, prm, outs, into=None): return _ENTRY[op](ins, prm, outs)


LAUNCH = _Launch()
sign_scores, head_rescore, head_clip, head_norm_clip = GO.bind(LAUNCH, "sign_scores", "head_rescore", "head_clip", "head_norm_clip")
kda_gates, gated_norm, tok_topk, idx_score_post, sparse_gqa, hc_residual, project_out, stream_write, hc_norm, rope_heads, moe_group, engram_epilogue = GO.bind(
    LAUNCH, "kda_gates", "gated_norm", "tok_topk", "idx_score_post", "sparse_gqa", "hc_residual", "project_out", "stream_write", "hc_norm", "rope_heads", "moe_group", "engram_epilogue")
