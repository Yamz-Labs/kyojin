"""Format-driven native GPU kernels for GGUF K-quants (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K),
IQ-quants (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL), Q8_0, and NVFP4
via the vendored portable CUDA/HIP `kyojin_ext.fq_*` extension (zero model names, same dispatch on CUDA and ROCm).

- Decode / small batch (M <= 8): q8_1 activation quantization (`fq_quant_q8_1_rows`)
  followed by integer dp4a GEMV (`fq_gemv_*_q8`) directly over packed weight bytes in VRAM.
- Medium batch (maxM < M <= 16): multi-token q8_1 GEMV for Q8_0 / K-quants / IQ-quants,; the one-read product of the stored weights where it wins (linear_route.FEW_ROWS_RANGE).
- Large prefill (M > 16): row-tiled transient `fq_dequant_*` (tile <= 16384 rows,
  safe for grid.y <= 65535 and bounded scratch <= 128 MB even on 248K vocab lm_head) + fp16 GEMM, keeping
  zero persistent dequantized weights in VRAM.
- Grouped SwiGLU MoE (`moe_experts` with stacked 3D raw K-quant / IQ-quant weights): `fq_moe_*_grouped_q8` /
  `fq_moe_kq_grouped_mixed_q8` for decode and `fq_dequant_kq_grouped` + fp16 GEMM for prefill.
"""
from __future__ import annotations

import os
import threading
import warnings
from dataclasses import replace

import ctypes

import numpy as np
import torch
from kyojin_core.graph.logits_op import HeadOp, head_entry
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.nvfp4 import stored_parts
from kyojin_core.backends import head_ops as _ho
import torch.nn.functional as F

from kyojin_core.backends import caps as _caps
from kyojin_core.backends import gemm_tune as _gemm_tune
from kyojin_core.backends import host_copy
from kyojin_core.graph import expert_spill as _spill
from kyojin_core.graph.moe_plan import kq_stacks_ok
from kyojin_core.weights.formats import FP8_STORED_FORMATS, NVFP4_FMT
from kyojin_core.weights.fq_formats import (DENSE_FQ_FMTS, IQ_EXT_MARKER as _IQ_EXT_MARKER, KQ_BLOCK_BYTES, KQ_BLOCK_GROUP, KQ_DEQUANT_FN as _KQ_DEQUANT_FN,  # noqa: F401
                                            KQ_FMT_ID, KQ_GEMV_FN as _KQ_GEMV_FN, MOE_BLOCK_GROUP, MOE_KQ_FMTS, ROWS_K_ALIGN, ROWS_MIN_K, ROWS_ONLY_FMTS, SLAB as _SLAB, ext_supports_dense as _ext_supports_dense,
                                            ext_supports_moe as _ext_supports_moe, is_fq_weight, JOINED_FMTS, joined_row, one_scale_row_bytes, row_bytes, shape_ok as _shape_ok)
from kyojin_core.graph.moe_block import split_act
from kyojin_core.graph.stored_linear import SharedInput, StoredLinear
from kyojin_core.graph.exl3_block import half_memo as _half_memo
from kyojin_core.graph.expert_pass import ExpertKernels, run_switch
from kyojin_core.graph.grouped_experts import Shape, run_rows
from kyojin_core.graph.stored_matrix import StoredMatrix
from kyojin_core.backends.rocm.kernels import cached_lib

from kyojin_core.backends import fp4_rows as _fp4_rows
from kyojin_core.backends import linear_route as _lr
from kyojin_core.backends import prompt_rows as _prompt_rows
from kyojin_core.backends import rot8_gemm as _rot8_gemm
from kyojin_core.backends import w4_gemm as _w4_gemm
from kyojin_core.backends.wdtype_mm import row_pad, spread

DEQUANT_TILE_N = _lr.DEQUANT_TILE_N  # <= 65535 grid.y limit in fq_dequant.cu and bounded transient fp16 scratch


_EXT_CACHE = None  # None = unchecked, False = unavailable, module = loaded kyojin_ext
_EXT_REASON = None  # why the ext is unavailable (no in-tree build / missing symbols / the load exception), None while loaded or unchecked
_EXT_WARNED = False
_FQ_SYMBOLS = ("fq_quant_q8_1_rows", "fq_gemv_q4_k_q8")


class FqExtUnavailable(RuntimeWarning):
    """the foreign-quant (GGUF K-quant / nvfp4) kernels of kyojin_ext are unavailable on a GPU host: those weights take the generic path"""


def _gpu_host() -> bool:
    try:
        return bool(torch.cuda.is_available())                   # CUDA and HIP (ROCm torch reports through torch.cuda)
    except Exception:                                            # noqa: BLE001
        return False


def _get_ext():
    """the loaded kyojin_ext when it exports the FQ kernels, else None. An unavailable ext is
    recorded (_EXT_REASON, ext_status(): tools/mem_census.py flags it) and, on a CUDA / HIP host, warned once (FqExtUnavailable): an unbuilt
    ext must never silently turn the GGUF MoE / dense paths into the generic one (Hy4 Strix: 1 CPU thread, 0 GB on the device)."""
    global _EXT_CACHE, _EXT_REASON, _EXT_WARNED
    ext = _EXT_CACHE
    if ext is None:
        from kyojin_core.ext import has_native_ext, load_ext
        if not has_native_ext():
            ext, _EXT_REASON = False, "no in-tree kyojin_ext build (kyojin_core/ext: has_native_ext() is False)"
        else:
            try:
                m = load_ext()
                miss = [n for n in _FQ_SYMBOLS if not hasattr(m, n)]
                ext = m if not miss else False
                _EXT_REASON = f"kyojin_ext lacks the FQ symbols {miss}" if miss else None
            except Exception as e:                               # noqa: BLE001  kept as the reason, never swallowed silently
                ext, _EXT_REASON = False, f"load_ext() raised {type(e).__name__}: {e}"[:400]
        _EXT_CACHE = ext
    if ext is False and not _EXT_WARNED and _gpu_host():
        _EXT_WARNED = True
        warnings.warn(f"foreign-quant kernels unavailable: {_EXT_REASON}. GGUF K-quant / nvfp4 weights take the generic (slow) path; "
                      "KYOJIN_NATIVE_ONLY=1 refuses them", FqExtUnavailable, stacklevel=2)
    return ext if ext is not False else None


def ext_status() -> dict:
    """{available, reason}: what _get_ext() decided (for tools/mem_census.py and /health)"""
    ok = _get_ext() is not None
    return {"available": ok, "reason": None if ok else _EXT_REASON}


def _refuse_without_ext(x, what: str) -> None:
    """KYOJIN_NATIVE_ONLY=1: an FQ-format weight reached a CUDA / HIP tensor and the ext is unavailable -> NativeOnlyError, never the slow
    generic fallback."""
    from kyojin_core import identity
    if identity.native_only() and x.is_cuda:
        raise identity.NativeOnlyError(f"KYOJIN_NATIVE_ONLY=1: {what} reached a {x.device} tensor but the foreign-quant kernels are "
                                       f"unavailable ({_EXT_REASON}); build kyojin_core/ext")


def fq_available() -> bool:
    """True when the native kyojin_ext extension exports the portable foreign-quant kernels."""
    return _get_ext() is not None


def packed_pack_served(dev) -> bool:
    """True where packed foreign-quant Tensor handles (weights/nvfp4.py pack_torch) are served by the shared fq linear instead of
    being materialized dense: the device type the ext is built for (CUDA / HIP) and the ext present."""
    return str(getattr(dev, "type", dev)).startswith("cuda") and fq_available()


def _ext():
    ext = _get_ext()
    if ext is not None:
        return ext
    from kyojin_core.ext import load_ext
    return load_ext()


def _state(owner):
    s = getattr(owner, "_fq", None)
    if s is None:
        s = owner._fq = {"dense": {}, "moe": {}, "keep": {}}
    return s


def _is_fq_tensor(w) -> bool:
    return w is not None and not torch.is_tensor(w) and is_fq_weight(w)


def can_handle_dense(x: torch.Tensor, weight) -> bool:
    if not x.is_cuda or weight is None or torch.is_tensor(weight):
        return False
    fmt = getattr(weight, "fmt", None)
    if fmt not in DENSE_FQ_FMTS:
        return False
    ext = _get_ext()
    if ext is None:
        if _is_fq_tensor(weight):
            _refuse_without_ext(x, f"a {fmt} dense weight {list(weight.shape)}")
        return False
    if not _is_fq_tensor(weight):
        return False
    N, K = int(weight.shape[0]), int(weight.shape[1])
    return _shape_ok(fmt, N, K) and _ext_supports_dense(ext, fmt, K)


def routed_ok(dev, gate, up, down) -> bool:
    """these stored stacks have a routed kernel for every row count on `dev`. Outside the grouped K-quant kernels (MOE_KQ_FMTS) only the two products of the
    matrix unit read them (fp4_rows, prompt_rows): gate and up in one format, widths both take"""
    if not kq_stacks_ok(gate, up, down, MOE_BLOCK_GROUP):
        return False
    fmts = {t.fmt for t in (gate, up, down)}
    if fmts <= MOE_KQ_FMTS:
        return True
    return (gate.fmt == up.fmt and all(int(n) >= ROWS_MIN_K and int(n) % ROWS_K_ALIGN == 0 for n in gate.shape[1:]) and matrix_unit_reads(dev, fmts))


def matrix_unit_reads(dev, fmts) -> bool:
    """`dev` has a matrix unit and both of its products (few rows, prompt) for each of these formats"""
    return bool(_caps.of(torch.device(dev)).matrix_unit) and all(so.lib(f) is not None for so in (_fp4_rows, _prompt_rows) for f in fmts)


def can_handle_moe_kq(x: torch.Tensor, act, gate, up, down, *, limit: float = 0.0, beta: float = 0.0, linear_beta: float = 0.0) -> bool:
    base_act, _ = split_act(act, limit)
    ext = _get_ext()
    if (x.is_cuda and any(getattr(w, "fmt", None) in MOE_KQ_FMTS and not torch.is_tensor(w) for w in (gate, up, down))
            and ext is None):
        _refuse_without_ext(x, f"a {getattr(gate, 'fmt', None)} MoE expert stack")
    if (not x.is_cuda or ext is None or base_act not in ("swiglu", "silu") or beta or linear_beta
            or gate is None or up is None or down is None
            or torch.is_tensor(gate) or torch.is_tensor(up) or torch.is_tensor(down)):
        return False
    fg, fu, fd = getattr(gate, "fmt", None), getattr(up, "fmt", None), getattr(down, "fmt", None)
    return (routed_ok(x.device, gate, up, down)
            and _ext_supports_moe(ext, *(f for f in (fg, fu, fd) if f in MOE_KQ_FMTS)))


class FqMatrix(StoredMatrix):
    """a weight on the device in the shape the fq_* kernels read; gs is a python float"""
    OPS = "torch"

    @classmethod
    def grouped(cls, ms):
        """None too when the rows differ in width (two stored forms of one format, w4_gemm.one_scale_rows)"""
        return super().grouped(ms) if len({m.qs.shape[1:] for m in ms}) == 1 else None


def _upload_nvfp4(w, fmt, dev):
    N, K = int(w.shape[0]), int(w.shape[1])
    q, s, gscale = stored_parts(w)
    packed, scales = (host_copy.move(torch.from_numpy(a), dev).reshape(N, n).contiguous() for a, n in ((q, K // 2), (s, K // 16)))
    return FqMatrix.of(fmt, N, K, qs=packed, meta=scales, gs=gscale)


def _upload_kq(w, fmt, dev):
    N, K = int(w.shape[0]), int(w.shape[1])
    raw = host_copy.move(torch.from_numpy(np.ascontiguousarray(w.view())), dev).view(torch.uint8)
    if fmt in _SLAB:
        packed = raw.reshape(N, K // _SLAB[fmt][0], _SLAB[fmt][1])
    else:
        packed = raw.reshape(N, row_bytes(fmt, K))
        if fmt == "q4_k" and not getattr(w, "fp16_rows", False) and hasattr(_get_ext(), "FQ_Q4_ONE_SCALE"):       # one scale per 256 block: the smaller form, same values, every kernel reads both
            one = _w4_gemm.one_scale_rows(packed, K)
            packed = packed if one is None else one
    return FqMatrix.of(fmt, N, K, qs=packed.contiguous(), gs=1.0, fp16_rows=getattr(w, "fp16_rows", False))


def _upload_parts(w, fmt, dev):
    q, s = w.parts["weight"], w.parts["scale"]
    return FqMatrix.of(fmt, *w.shape, qs=host_copy.move(q, dev), meta=None if s is None else host_copy.move(s, dev), gs=w.gs)


_UPLOAD = {"nvfp4": _upload_nvfp4, **{f: _upload_parts for f in JOINED_FMTS}}


def _upload_dense(owner, w, dev):
    """Upload packed weight bytes once to `dev` in the exact shape expected by fq_* kernels."""
    st = _state(owner)
    key = (id(w), dev.index)
    entry = st["dense"].get(key)
    if entry is not None:
        return entry
    fmt = w.fmt
    entry = _UPLOAD.get(fmt, _upload_kq)(w, fmt, dev)
    st["dense"][key] = entry
    st["keep"][key] = w
    return entry


_DIRECT_DEQUANT = {"q8_0": lambda e, sub, sc, gs, w16: e.fq_dequant_q8_0(sub, w16),
                   "nvfp4": lambda e, sub, sc, gs, w16: e.fq_dequant_nvfp4(sub, sc, gs, w16)}      # fixed ext kernels; the K/IQ quants resolve by name


def _dequant_tile(ext, fmt: str, packed: torch.Tensor, scales, gscale: float, lo: int, hi: int, w16: torch.Tensor):
    sub = packed[lo:hi].contiguous()
    if (fn := _DIRECT_DEQUANT.get(fmt)) is not None:
        return fn(ext, sub, None if scales is None else scales[lo:hi].contiguous(), gscale, w16)
    if fmt in ROWS_ONLY_FMTS:
        _fp4_rows.decode(fmt, sub, None if scales is None else scales[lo:hi].contiguous(), *w16.shape, out=w16)
        return w16 if gscale == 1.0 else w16.mul_(gscale)
    kern = getattr(ext, _KQ_DEQUANT_FN.get(fmt) or "", None)
    if kern is None:
        raise NotImplementedError(fmt)
    kern(sub, w16)


SPREAD_MIN_M = 1024   # rows from which the copies of x and of the decoded weight onto a spread stride pay (wdtype_mm.row_pad)
NN_Q8_MIN_M = 512     # measured range of the NN win (gfx1151, dequant included: M 384..3712, N 1024..13824, K 8192..13824)
NN_Q8_MIN_N = 1024
NN_Q8_MIN_K = 8192    # K <= 6144: TN == NN within noise, small N: TN faster (gfx1151)


def _dequant_t_route(fmt: str, dev, M: int, N: int, K: int):
    """the transposed-dequant kernel for this prefill GEMM, or None (TN F.linear on the [N, K] dequant). On gfx1151 hipBLASLt's default
    TN kernel is far slower than NN at large K: N 3072, K 8192, M 3712 11.7 -> 6.6 ms, M 384 1.10 -> 0.60; K 13824 M 3200 8.7 -> 6.6.
    A shape the TunableOp file holds (gemm_tune.tuned_tn, e.g. full 4096/2048-row chunks) keeps its tuned TN kernel, which is as fast
    as NN or faster (2.69 vs 2.89 ms at M 2048): only the untuned shapes, e.g. a prompt's last chunk, switch."""
    if (M < NN_Q8_MIN_M or N < NN_Q8_MIN_N or K < NN_Q8_MIN_K or not _caps.of(dev).nn_prefill_gemm
            or _gemm_tune.tuned_tn(min(N, DEQUANT_TILE_N), M, K)):          # the TN path multiplies row tiles of <= DEQUANT_TILE_N
        return None
    return _dequant_t_kernel(fmt)      # None for every format but Q8_0


_DEQUANT_T_FMTS = frozenset({"q8_0"})      # formats with a transposed-dequant kernel


def _dequant_t_kernel(fmt: str):
    """the dequant kernel writing a [K, N] weight for this format, or None"""
    if fmt not in _DEQUANT_T_FMTS:
        return None
    try:
        from kyojin_core.backends import fastops_triton as _ft
    except ImportError:
        return None
    return _ft.fq_dequant_q8_0_t


ROUTE_BUCKET = 128      # M bucket of the measured route keys (the padded-bucket rows of a bucket-tuned TunableOp table)
ROUTE_VERSION = 2       # 2: + 'dt' (rocBLAS through the ext's tuned dense GEMM)
_ROUTE_OPS: dict = {}


def _bucket(m: int) -> int:
    return -(-int(m) // ROUTE_BUCKET) * ROUTE_BUCKET


def _q8_synth(n: int, k: int, dev, seed: int) -> torch.Tensor:
    """a Q8_0 weight [n, k/32, 34] of random int8 values and one small fp16 scale (timing operand of the route op)"""
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randint(-127, 128, (n, k // 32, 32), generator=g, dtype=torch.int8).view(torch.uint8)
    s = torch.full((n, k // 32, 1), 0.0123, dtype=torch.float16).view(torch.uint8)
    return host_copy.move(torch.cat([s, q], dim=2), dev).contiguous()


def _gemm_tile(ext, fmt, route, dq_t, sub, scales, gscale, x, xp, w16, out=None, pad=0):
    """the prefill GEMM of one weight tile (packed rows `sub`), the one body of the served loop and of the route op's timed variants.
    dq_t None: [n, K] dequant into w16 + F.linear over xp (x, or x padded to its row bucket: rows sliced back). Else dq_t writes [K, n]
    (NN GEMM, no transpose pass); route 'dt' = the ext's tuned dense GEMM. out: the columns of a larger result the product is written into. pad: elements
    between the rows of xp, given to the weight too."""
    if dq_t is None:
        _dequant_tile(ext, fmt, sub, scales, gscale, 0, sub.shape[0], w16)
        w16 = spread(w16, pad)
        return _tn_gemm(xp, w16, out) if xp.shape[0] == x.shape[0] else _placed(_tn_gemm(xp, w16)[:x.shape[0]], out)
    n = sub.shape[0]
    wt = dq_t(sub, torch.empty((x.shape[1], n), dtype=torch.float16, device=x.device))
    if route != "dt":
        return x @ wt if out is None else torch.mm(x, wt, out=out)
    y = torch.empty((x.shape[0], n), dtype=torch.float16, device=x.device)
    ext.hgemm_recon(x, wt, y)
    return _placed(y, out)


def _tn_gemm(x, w, out=None):
    """x @ w.T by the vendor GEMM, written straight into `out` (columns of a wider result) when given"""
    return F.linear(x, w) if out is None else torch.mm(x, w.t(), out=out)


def _placed(y, out):
    return y if out is None else out.copy_(y)


def _pad_rows(x, mb: int):
    """x [m, K] copied into an mb-row buffer (x itself when mb <= m)"""
    if mb <= x.shape[0]:
        return x
    xp = x.new_empty((mb, x.shape[1]))
    xp[:x.shape[0]].copy_(x)
    return xp


def _rt_variant(route: str):
    """one route as a timed variant of the route op: (packed, x, M bucket) -> x @ W.T"""
    def run(packed, x, mb):
        n = packed.shape[0]
        if route in ("tn", "pad"):
            w16 = torch.empty((n, x.shape[1]), dtype=torch.float16, device=x.device)
            return _gemm_tile(_ext(), "q8_0", route, None, packed, None, 1.0, x, _pad_rows(x, mb) if route == "pad" else x, w16)
        return _gemm_tile(_ext(), "q8_0", route, _dequant_t_kernel("q8_0"), packed, None, 1.0, x, x, None)
    return run


def _has_dense_hgemm() -> bool:
    """the ext's NN dense GEMM with its own per-row-class solution tuning (csrc/hgemm.cu dtune, ROCm builds)"""
    try:
        return bool(torch.version.hip) and hasattr(_ext(), "hgemm_recon")
    except Exception:
        return False


def _route_op(dev):
    """the Q8_0 prefill GEMM of one weight tile as a kyojin_core.tune op, key (fmt, N tile, K, M bucket); each variant includes the dequant
    of the layout it multiplies (the [K, N] dequant is not the [N, K] one), timed at the mid-bucket M on synthetic operands under the
    TunableOp scope a served chunk runs with. Another variant must beat tn by 3 % to be picked. 'dt' = the [K, N] dequant + the ext's NN
    GEMM (rocBLAS, solution tuned per 256-row class by the ext itself, bit-exact with the default NN): its own tuning happens inside the
    route's timing (idle time), never on a request for a key the route has measured. A row count whose TN shape the TunableOp file holds
    (gemm_tune.tuned_tn: e.g. full 4096-row chunks) is its own key (fmt, N tile, K, M, 'tuned'), timed at that exact M against the tuned
    TN kernel: the bucket key is timed at the mid-bucket M, where TN runs the untuned default."""
    from kyojin_core.tune import Close, Op
    k = str(dev)
    if k not in _ROUTE_OPS:
        def inputs(key):
            _, n, kk, mb = key[:4]
            m = mb if len(key) > 4 else max(1, mb - ROUTE_BUCKET // 2)
            x = (torch.randn(m, kk, generator=torch.Generator(device="cpu").manual_seed(kk)) * 0.1)
            return _q8_synth(n, kk, dev, n * 131 + kk), x.to(device=dev, dtype=torch.float16), mb

        def supports(v, key):
            if v == "dt":
                return _dequant_t_kernel(key[0]) is not None and _has_dense_hgemm()
            if v == "nn":
                return _dequant_t_kernel(key[0]) is not None
            return v != "pad" or key[3] > ROUTE_BUCKET // 2

        _ROUTE_OPS[k] = Op(name=f"fq_q8_0_prefill_b{ROUTE_BUCKET}", version=ROUTE_VERSION, variants={r: _rt_variant(r) for r in ("tn", "pad", "nn", "dt")},
                           reference="tn", check=Close(0.0, 1e-2), make_inputs=inputs, supports=supports,
                           scope=lambda key: _gemm_tune.prefill_scope(int(key[3])), margin=0.03)
    return _ROUTE_OPS[k]


def _gemm_route(fmt: str, dev, M: int, N: int, K: int):
    """-> (route, dequant_t kernel or None) of a many-row prefill GEMM on a transient fp16 weight:
      'nn'   weight dequantized into [K, N], x @ w
      'pad'  x rows copied into a buffer of the next ROUTE_BUCKET-row bucket (the M a bucket-tuned TunableOp table holds), TN, rows sliced
      'tn'   F.linear on the [N, K] dequant
      'dt'   weight dequantized into [K, N], the ext's tuned NN GEMM (hgemm_recon)
    Q8_0 on builds with caps.nn_prefill_gemm: the pick measured on this machine (_route_op through kyojin_core.tune) wins; an unmeasured key
    keeps the static rule (_dequant_t_route) and is queued for the serving loop's idle step. A shape the TunableOp file holds at this
    exact M looks up its own 'tuned' key (unmeasured: the tuned TN, as the static rule): a pick measured against the untuned TN of the
    bucket's mid M never replaces a tuned kernel."""
    from kyojin_core.weights.formats import Q8_0_FMT
    if fmt == Q8_0_FMT and _caps.of(dev).nn_prefill_gemm:
        from kyojin_core import tune
        nt = min(N, DEQUANT_TILE_N)
        key = (fmt, nt, int(K), int(M), "tuned") if _gemm_tune.tuned_tn(nt, M, K) else (fmt, nt, int(K), _bucket(M))
        pick = tune.lookup(dev, _route_op(dev), key)
        if pick in ("nn", "dt"):
            dq = _dequant_t_kernel(fmt)
            if pick == "dt" and not _has_dense_hgemm():
                pick = "nn"
            return (pick, dq) if dq is not None else ("tn", None)
        if pick in ("pad", "tn"):
            return pick, None
    dq = _dequant_t_route(fmt, dev, M, N, K)
    return ("nn", dq) if dq is not None else ("tn", None)


_GEMV_MAXM = 8                                                       # decode GEMV rows (q8_1 activations); 9..16 rows: multi-token GEMVs


_DIRECT_GEMV = {"q8_0": lambda e, xh, p, sc, gs, out: e.fq_gemv_q8_0(xh, p, out),
                "iq2_xxs": lambda e, xh, p, sc, gs, out: e.fq_gemv_iq2_xxs(xh, p, out),
                "nvfp4": lambda e, xh, p, sc, gs, out: e.fq_gemv_nvfp4(xh, p, sc, gs, out)}


_WMMA = {"q8_0": lambda ext, e, xh, o, mm, K, dev: _q8_wmma(ext, xh, e.qs, o, mm, K, dev),
         "nvfp4": lambda ext, e, xh, o, mm, K, dev: _nv4_wmma(ext, xh, e.qs, e.meta, e.gs, o, mm, K, dev)}      # per-format wmma launch; the K quants use _kq_wmma


def _gemv(ext, fmt, xh, packed, scales, gscale, out, M, K, dev):
    """the q8_1 GEMV of one packed weight into `out`. K / IQ quants past _GEMV_MAXM rows: one launch where the tensor cores take 16 rows (weights read
    once), else two of the multi-token dp4a kernel (rows are quantized once, each output row bit-identical to its one-row GEMV)."""
    if (fn := _DIRECT_GEMV.get(fmt)) is not None:
        return fn(ext, xh, packed, scales, gscale, out)
    qb = ext.fq_q8_scratch(dev.index or 0, M, K)
    ext.fq_quant_q8_1_rows(xh, qb)
    kern = getattr(ext, _KQ_GEMV_FN.get(fmt) or "", None)            # looked up by name: an extension without one K/IQ-quant must not break the others
    if kern is None:
        raise NotImplementedError(fmt)
    tiles16 = _caps.of(dev).matrix_unit == _lr.TENSOR_CORE and K % 256 == 0 and not (int(packed.shape[1]) | packed.data_ptr()) & 15
    if M <= _GEMV_MAXM or tiles16:
        return kern(qb, packed, out)
    h = (M + 1) // 2
    kern(qb[:h], packed, out[:h])
    kern(qb[h:], packed, out[h:])


_Q8W = []


def _q8w_bind(lib):
    P, I = ctypes.c_void_p, ctypes.c_int
    lib.fq_q8w_launch.argtypes = [P, P, P, I, I, I, I, P]
    lib.fq_q8w_launch.restype = I


def _q8w_lib():
    """gfx11 integer-WMMA Q8_0 GEMV (rocm/kernels/fq_q8_wmma.hip)"""
    return cached_lib(_Q8W, "libfq_q8_wmma.so", _q8w_bind, "FQ_Q8_WMMA_SO")


def _q8_wmma(ext, xh, packed, out, M, K, dev) -> bool:
    """Q8_0, 2..16 rows on gfx11: q8_1 rows (the GEMV's own activation quantization) x the packed weights on the integer WMMA, weights read once and
    ~flat time in M (gfx1151, weights out of cache: ~190-200 GB/s at 2..16 rows; the dp4a multi-token kernel falls to 80-150 GB/s at 8..16).
    Exact integer block dots, same fp32 terms as the dp4a kernel (block-sum order differs, ~1e-7 relative). Off: BOLT_FQ_Q8Q8=0 (fp16 activations asked)."""
    if not (2 <= M <= 16) or os.environ.get("BOLT_FQ_Q8Q8", "1").startswith("0"):
        return False
    if dev.type != "cuda" or packed.data_ptr() & 15 or not packed.is_contiguous():
        return False                                                     # packed rows are read as 16-byte vectors
    lib = _q8w_lib()
    if lib is None:
        return False
    qb = ext.fq_q8_scratch(dev.index or 0, M, K)
    ext.fq_quant_q8_1_rows(xh, qb)
    rc = lib.fq_q8w_launch(qb.data_ptr(), packed.data_ptr(), out.data_ptr(), M, int(packed.shape[0]), K, int(out.dtype == torch.float16),
                           torch.cuda.current_stream(dev).cuda_stream)
    if rc != 0:
        raise RuntimeError(f"fq_q8w_launch: {rc}")
    return True


_KQW = []
_KQW_FMT = {"q4_k": 0, "q5_k": 1, "q6_k": 2, "q3_k": 3}
_KQW_ONE_SCALE = 4
_KQW_SCR: dict = {}


def _kqw_bind(lib):
    P, C = ctypes.c_void_p, ctypes.c_int
    lib.fq_kqw_api.restype = C
    if lib.fq_kqw_api() < 4:
        raise RuntimeError("fq_kq_wmma: api")
    lib.fq_kqw_quant.argtypes = [P, C, P, P, C, C, P]
    lib.fq_kqw_quant.restype = C
    lib.fq_kqw_launch.argtypes = [C, P, P, P, P, C, C, C, C, P]
    lib.fq_kqw_launch.restype = C
    if hasattr(lib, "fq_nv4w_launch"):                       # api >= 3: NVFP4 rows on the same WMMA (same aq / ds operands)
        lib.fq_nv4w_launch.argtypes = [P, P, P, P, ctypes.c_float, P, C, C, C, C, P]
        lib.fq_nv4w_launch.restype = C


def _kqw_lib():
    """gfx11 integer-WMMA K-quant + NVFP4 GEMV (rocm/kernels/fq_kq_wmma.hip)"""
    return cached_lib(_KQW, "libfq_kq_wmma.so", _kqw_bind, "FQ_KQ_WMMA_SO")


def _kqw_rows(lib, xh, M, K, dev, what: str, launch) -> bool:
    """the row frame of the two q8_1-row WMMA GEMVs: the rows quantized once into the stream-ordered scratch, then `launch(aq, ds, stream)`, the
    decode of the packed weights of one format"""
    key = (dev.index or 0, K)
    scr = _KQW_SCR.get(key)
    if scr is None:                                                   # aq [16][K] int8 + ds [K / 32][2][16] fp32
        scr = _KQW_SCR[key] = torch.empty(16 * K + K // 32 * 128, dtype=torch.uint8, device=dev)
    aq, ds = scr.data_ptr(), scr.data_ptr() + 16 * K
    st = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.fq_kqw_quant(xh.data_ptr(), int(xh.dtype == torch.float16), aq, ds, M, K, st) or launch(aq, ds, st)
    if rc != 0:
        raise RuntimeError(f"{what}: {rc}")
    return True


_NV4W_FROM = 5            # NVFP4 rows from which the gfx11 WMMA path replaces the dp4a kernel: measured gfx1151 (wmma vs dp4a, % of the read
                          # floor, cold): M=1 6656x19968 63 vs 67, 19968x6656 46 vs 70, 6656x4096 77 vs 76, 6656x1024 49 vs 62; M=2 59/44/64/49 vs
                          # 57/62/62/56; M=4 59/43/65/47 vs 46/52/49/43; M=8 57/42/73/23 vs 28/29/28/30; M=16 53/39/66/43 vs 12/15/11/11. Below 5
                          # rows the dp4a multi-row kernel (bit-identical to its one-row call) is faster or ties; from 5 rows the weights-read-once
                          # WMMA is ~flat in M and wins 1.4-4x. Rows 1..4 and rows 5..16 each give the same arithmetic at any M (rows sit in one
                          # group); a row's result in the two groups differs only by the fp32 add order (~1e-4 relative, as the CUDA mma from M=2)
                          # With paired loads the WMMA wins M=4 cold in isolation (147 / 144 / 175 vs 114 / 122 / 141 GB/s) but not in a served
                          # verify pass of a 30B pack: 4 rows 124.7 vs 116.9 ms, 3 rows 121.9 vs 113.8, 2 rows 119.9 vs 110.9


def _nv4_wmma(ext, xh, packed, scales, gscale, out, M, K, dev) -> bool:
    """NVFP4, _NV4W_FROM..16 rows on gfx11: the rows quantized as q8_1 (fq_kqw_quant, the same arithmetic as fq_quant_q8_1_rows) x the packed
    nvfp4 weights on the integer WMMA (two 16-value groups per 32-value chunk, exact integer dot per group, ue4m3 x 0.5 group scale and the
    activation block d in fp32), weights read once and ~flat time in M (gfx1151, weights out of cache: the dp4a multi-row kernel
    fq_gemv_q8_nvfp4_kernel pays the per-row integer dot and scales ~linearly in M). Exact integer group dots, same fp32 terms as the dp4a
    kernel (sum order differs, within 3e-5 of max in fp32); a row's result does not depend on the other rows. Off: BOLT_FQ_NV4WMMA=0; rows below
    BOLT_FQ_NV4WMMA_MIN stay on the dp4a kernel."""
    if not (int(os.environ.get("BOLT_FQ_NV4WMMA_MIN", str(_NV4W_FROM))) <= M <= 16):
        return False
    if os.environ.get("BOLT_FQ_NV4WMMA", "1").startswith("0"):
        return False
    if dev.type != "cuda" or (packed.data_ptr() & 15) or not packed.is_contiguous() or not scales.is_contiguous() or (scales.data_ptr() & 1):
        return False                                                     # packed rows are read as 16-byte vectors (K/2 stride, 16-aligned when K % 32 == 0)
    lib = _kqw_lib()
    if lib is None or not hasattr(lib, "fq_nv4w_launch"):
        return False
    return _kqw_rows(lib, xh, M, K, dev, "fq_nv4w", lambda aq, ds, st: lib.fq_nv4w_launch(
        aq, ds, packed.data_ptr(), scales.data_ptr(), float(gscale), out.data_ptr(), M, int(packed.shape[0]), K, int(out.dtype == torch.float16), st))


def _kq_wmma(fmt, xh, packed, out, M, K, dev) -> bool:
    """Q4_K / Q5_K / Q6_K / Q3_K, 2..16 rows on gfx11: the rows quantized as q8_1 (fq_quant_q8_1's arithmetic) x the packed weights on the integer
    WMMA, weights read once and ~flat time in M (gfx1151, weights out of cache: Q4_K 120-145, Q5_K 130-160, Q6_K 170-190, Q3_K 125-160 GB/s at
    2..16 rows; the dp4a multi-token kernels fall to 40-80 GB/s at 8 rows, 20-40 at 16). Exact integer sub-block dots, same fp32 terms as the dp4a
    kernels (sum order differs, ~1e-6 relative); a row's result does not depend on the other rows."""
    if not (2 <= M <= 16) or fmt not in _KQW_FMT or K % 256:
        return False
    if dev.type != "cuda" or packed.data_ptr() % 16 or not packed.is_contiguous():  # Q4_K / Q5_K rows are read as 16-byte vectors
        return False
    lib = _kqw_lib()
    if lib is None:
        return False
    return _kqw_rows(lib, xh, M, K, dev, "fq_kq_wmma", lambda aq, ds, st: lib.fq_kqw_launch(
        _KQW_ONE_SCALE if fmt == "q4_k" and int(packed.shape[1]) == one_scale_row_bytes(K) else _KQW_FMT[fmt], aq, ds, packed.data_ptr(), out.data_ptr(), M, int(packed.shape[0]), K, int(out.dtype == torch.float16), st))


def plan_merge_backend(owner, graph, weights):
    """the foreign-quant sibling stacks of one CUDA / HIP backend owner (fq_linear_merge.plan): the device is torch's current accelerator
    device (ROCm included: torch.cuda is the HIP namespace). Never raises: a failure leaves the merge table empty (every call runs alone)."""
    try:
        if torch.cuda.is_available():
            from kyojin_core.backends import fq_linear_merge as _fqm
            owner._fq_groups = _fqm.plan(owner, graph, weights, torch.device("cuda", torch.cuda.current_device()))
        else:
            owner._fq_groups = []
    except Exception:
        owner._fq_groups = []


class _TorchLinear(StoredLinear):
    """graph/stored_linear on one uploaded weight (`ent` = the FqMatrix of _upload_dense) of a CUDA / HIP backend owner"""
    __slots__ = ("owner", "key", "ent", "out_features", "ext", "dev", "out_dt", "route")

    def __init__(self, owner, weight, x):
        self.owner, self.ext, self.dev = owner, _ext(), x.device
        self.key = (id(weight), x.device.index)
        self.ent = _upload_dense(owner, weight, x.device)
        self.out_features = self.ent.n
        self.out_dt = torch.float16 if x.dtype == torch.float16 else torch.float32

    def in_view(self, x):
        v = x if x.dim() == 2 else x.reshape(-1, self.ent.k)          # x itself: it may carry its fp16 twin
        self.route = _lr.route(self.ent.fmt, int(v.shape[0]), _GEMV_MAXM, _KQ_GEMV_FN, _fp4_rows.span(self.ent, self.dev), self.prompt(int(v.shape[0])))
        return v

    def prompt(self, rows: int) -> bool:
        return not _w4_gemm.is_one_scale(self.ent) and _prompt_rows.serves(self.ent, rows, self.dev)

    def group_of(self, v):
        # sibling stack (fq_linear_merge): one launch for the set, this member's columns. Any row count of the GEMV route: every output row is its
        # own dot against its own weight row on every path (q8_0 one block per output row, NVFP4 1..16 rows one weight read for all rows, the
        # ROCm NVFP4 WMMA rows too), so the stacked launch gives the single calls' rows bit for bit (q|k|v and gate|up of a 2..16-row verify
        # pass: 417 -> 105 launches).
        g = self.owner.__dict__.get("_fq_merge", {}).get(self.key)
        if g is None or not (self.route in (_lr.GEMV, _lr.FEW_ROWS) or self.route == _lr.DEQUANT_GEMM and self.one_gemm(g, int(v.shape[0]))):
            return None
        return g, self.key

    def one_gemm(self, g, rows: int) -> bool:
        """prompt rows: do all members decode to fp16 for the vendor GEMM? One product of all their columns then: narrow outputs cost a launch of their own
        almost the time of wide ones (sm_86, 6656 values, 4096 + 256 + 256 + 4096 columns: 2048 rows 2.49 -> 2.28 ms, 4096 rows 4.57 -> 4.48)"""
        return (not _lr.in_mlp() and _w4_gemm.unit() == _lr.TENSOR_CORE and g.entry.n <= DEQUANT_TILE_N
                and all(isinstance(m.gs, float) and _w4_gemm.route(m, rows, self.dev) == _lr.DEQUANT_GEMM and not _prompt_rows.serves(m, rows, self.dev)
                        for m in g.solo.values()))

    def joined(self, ent, v):
        """prompt rows x the members `ent` stacked: decoded in one launch, one product"""
        xh, w16 = self.fp16_rows(v), torch.empty((ent.n, ent.k), dtype=torch.float16, device=self.dev)
        _dequant_tile(self.ext, ent.fmt, ent.qs, ent.meta, ent.gs, 0, ent.n, w16)
        pad = row_pad(ent.k, self.dev) if v.shape[0] >= SPREAD_MIN_M else 0
        return _tn_gemm(spread(xh, pad), spread(w16, pad))

    def stack(self, ent, xs):
        """one packed slab over xs [M, K]: the cast happens once per set, inside the launch"""
        if self.route == _lr.DEQUANT_GEMM:
            return self.own(xs) if ent is self.ent else self.joined(ent, xs)
        mm, K, dev = int(xs.shape[0]), ent.k, self.dev
        if self.route == _lr.FEW_ROWS:
            xh = _half_memo(self.owner, xs)                                             # the fp16 rows their producer wrote: no clamp, no cast
            if _prompt_rows.serves_few(ent, mm, dev):
                from kyojin_core.backends.gemv_triton import half_sat
                return _prompt_rows.product(ent, half_sat(xh).contiguous(), self.out_dt)
            return _fp4_rows.product(ent, xh, self.out_dt)
        xh = xs.contiguous() if xs.dtype in (torch.float16, torch.float32) else xs.to(torch.float16).contiguous()      # what the q8_1 quantizer reads
        o = torch.empty((mm, ent.n), dtype=self.out_dt, device=dev)
        if not (_WMMA[ent.fmt](self.ext, ent, xh, o, mm, K, dev) if ent.fmt in _WMMA else _kq_wmma(ent.fmt, xh, ent.qs, o, mm, K, dev)):
            _gemv(self.ext, ent.fmt, xh, ent.qs, ent.meta, ent.gs, o, mm, K, dev)
        return o

    def own(self, v):
        # nvfp4: fq_gemv_nvfp4 covers 1..16 rows with ONE weight read per row for all rows (q8_1 activations, multi-row dot).
        # Q8_0 / K / IQ quants at 9..16 rows (wide verify windows, 9..16-session batches): the multi-token GEMVs, not an fp16 dequant of the whole
        # matrix (written then re-read: ~7x the packed bytes) + GEMM.
        if self.route == _lr.DEQUANT_GEMM:
            if _rot8_gemm.serves(self.ent, int(v.shape[0]), self.dev):
                return _rot8_gemm.product(self.ent, self.fp16_rows(v))
            packed = _w4_gemm.route(self.ent, int(v.shape[0]), self.dev)
            if packed != _lr.PACKED_GEMM_INT8 and self.prompt(int(v.shape[0])):
                return _prompt_rows.product(self.ent, self.fp16_rows(v), self.out_dt)
            if packed != _lr.DEQUANT_GEMM:
                xh = self.fp16_rows(v)
                return _w4_gemm.product(self.ent, xh, self.shared(v).get("int8", lambda: _w4_gemm.int8_rows(xh)) if packed == _lr.PACKED_GEMM_INT8 else None)
            product, tiles = self.decoder(v), _lr.tile_ranges(self.out_features, DEQUANT_TILE_N)
            if len(tiles) == 1:
                return product(*tiles[0])
            y = torch.empty((v.shape[0], self.out_features), dtype=torch.float16, device=self.dev)
            for lo, hi in tiles:
                product(lo, hi, y[:, lo:hi])
            return y
        return self.stack(self.ent, v)

    def shared(self, v):
        """what the sibling linears of one activation (q / k / v / gate projections) make once from it"""
        si = self.owner.__dict__.get("_fq_shared")
        if si is None:
            si = self.owner._fq_shared = SharedInput()
        return si.open(v, (v.data_ptr(), v._version, tuple(v.shape), tuple(v.stride()), v.dtype))

    def fp16_rows(self, v):
        if v.dtype == torch.float16 and v.is_contiguous():
            return v
        return self.shared(v).get("fp16", lambda: v.to(torch.float16).contiguous())

    def decoder(self, v):
        """product(lo, hi) of the transient fp16 weight tile [lo, hi): safe for N > 65535 (lm_head), bounded scratch"""
        m = self.ent
        fmt, N, K = m.fmt, m.n, m.k
        xh = self.fp16_rows(v)
        M = int(v.shape[0])
        route, dq_t = _gemm_route(fmt, self.dev, M, N, K)
        # 'pad': rows padded to the bucket (GEMM level only: no other op sees the pad rows; each output row depends on its own input row only)
        xp = _pad_rows(xh, _bucket(M)) if route == "pad" else xh
        pad = row_pad(K, self.dev) if route == "tn" and M >= SPREAD_MIN_M else 0
        xp = spread(xp, pad)
        # dq_t: the tile dequantized straight into [K, n] (caps.nn_prefill_gemm, NN GEMM, no transpose pass; 'dt' = the ext's tuned dense GEMM),
        # else [n, K] + F.linear
        w16 = None if dq_t is not None else torch.empty((min(N, DEQUANT_TILE_N), K), dtype=torch.float16, device=self.dev)

        def product(lo, hi, out=None):
            t = m.span(lo, hi)
            return _gemm_tile(self.ext, fmt, route, dq_t, t.qs, t.meta, m.gs, xh, xp, None if w16 is None else w16[:hi - lo], out, pad)
        return product

    def cast(self, y, dtype):
        return y.to(dtype)

    def view_as(self, y, shape):
        return y.reshape(shape)


def _bias_like(owner, bias, y):
    if torch.is_tensor(bias):
        return bias.to(device=y.device, dtype=y.dtype)
    for put in ("T", "W"):
        if hasattr(owner, put):
            return getattr(owner, put)(bias).to(device=y.device, dtype=y.dtype)
    from kyojin_core.backends.torch_weights_backend import dequant
    return dequant(host_copy.move(torch.from_numpy(np.ascontiguousarray(bias.view())), y.device), bias.fmt, tuple(bias.shape)).to(y.dtype)


def linear(owner, x: torch.Tensor, weight, bias=None) -> torch.Tensor:
    """x @ weight.T on native fq_* kernels directly from packed bytes in VRAM"""
    if (perm := getattr(weight, "in_perm", None)) is not None:       # stored columns in another order: W x = W_stored x[..., perm]
        x = x.index_select(-1, perm)
    return _TorchLinear(owner, weight, x).forward(x, x.dtype, None if bias is None else lambda y: _bias_like(owner, bias, y))


def gated_hidden(owner, x: torch.Tensor, gate, up):
    """silu(x @ gate^T) * (x @ up^T) in one rotated int8 route (rot8_gemm.glu) where both stored weights take it for these rows, else None"""
    if x.dtype != torch.float16 or any(torch.is_tensor(w) or getattr(w, "fmt", None) != NVFP4_FMT or getattr(w, "in_perm", None) is not None for w in (gate, up)):
        return None
    g, u = (_upload_dense(owner, w, x.device) for w in (gate, up))
    rows = x.numel() // g.k
    if (g.n, g.k) != (u.n, u.k) or x.shape[-1] != g.k or not all(_rot8_gemm.serves(m, rows, x.device) for m in (g, u)):
        return None
    return _rot8_gemm.glu(g, u, x.reshape(-1, g.k).contiguous()).reshape(*x.shape[:-1], g.n)


_STAGE = threading.local()


def _staging(n: int) -> np.ndarray:
    """one reusable host staging buffer per thread (grow-only, pinned when CUDA/HIP is up): a fresh np.empty per slab made every copy fault ~2 GiB of new
    pageable pages, and on a 124 GiB Strix with 80+ GiB already on the device that drove kswapd/swap (hy4 cold load 106 s vs 34 s reusing one pinned buffer,
    read 7-10 s -> 0.5 s per 1.9 GiB slab). The caller must finish the device copy before the next _host_bytes call (the .to(dev) here is synchronous)."""
    buf = getattr(_STAGE, "buf", None)
    if buf is None or buf.nbytes < n:
        cap = max(n, int(n * 1.0))
        try:
            if torch.cuda.is_available():
                buf = torch.empty(cap, dtype=torch.uint8).pin_memory().numpy()
            else:
                buf = np.empty(cap, np.uint8)
        except Exception:
            buf = np.empty(cap, np.uint8)
        _STAGE.buf = buf
    return buf[:n]


def release_staging() -> None:
    """drop this thread's upload staging buffer and hand the pinned pages back to the OS (called when load / warm-up is over: 0 pinned RAM while serving)"""
    if getattr(_STAGE, "buf", None) is None:
        return
    _STAGE.buf = None
    import gc
    gc.collect()
    try:
        torch._C._host_emptyCache()                                    # the pinned host allocator caches freed blocks: give them back
    except Exception:
        pass


def _host_bytes(t) -> np.ndarray:
    """stored bytes of a slab about to be copied to the device: pread into an owned buffer and drop the file pages (residency.read_nocache)
    when the tensor knows its file location, else the mmap view. A mapped copy of a pack larger than RAM evicts its own pages mid-copy and
    re-reads them (Hy4 145 GiB on a 124 GiB Strix: upload stalled at 63 GiB GTT); the bytes are identical either way."""
    loc = getattr(t, "loc", None)
    if loc is not None:
        from kyojin_core.weights.residency import read_nocache
        return read_nocache(loc[0], loc[1], _staging(int(t.nbytes)))
    return np.ascontiguousarray(t.view())


_host_split_ids = _spill.host_split_ids


def _host_split(owner, layer_bytes: int, E: int, dev) -> list:
    """Generic VRAM-budget placement of a layer's routed experts (CUDA): whatever the pack needs beyond the free device memory (minus a reserve for
    prefill transients / graph pools) stays in pinned host memory; the grouped kernels read those experts through the same base-pointer tables
    over PCIe. Re-planned per layer from the live free memory, so the dense weights uploaded in between are accounted for. A pack that fits
    plans nothing. 1.5 GiB of free memory kept."""
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) or torch.device(dev).type != "cuda":
        return []
    from kyojin_core.weights import residency
    pack = int(getattr(residency, "PACK_DEVICE_BYTES", 0))
    if pack <= 0:
        return []
    st = _state(owner)
    free, _tot = torch.cuda.mem_get_info(dev)
    if "pl0" not in st:
        st["pl0"] = free
        st["pl_host"] = 0
    resident = max(0, st["pl0"] - free) + st["pl_host"]                         # pack bytes already placed (device growth since the first MoE upload + host)
    remaining = max(0, pack - resident)
    frac = _spill.host_fraction(remaining, free - int(1.5 * 2 ** 30))
    if not frac:
        return []
    ids = _host_split_ids(E, frac)
    st["pl_host"] += int(layer_bytes * len(ids) / max(E, 1))
    return ids


def _upload_moe_kq(owner, gate, up, down, dev):
    """Upload stacked 3D raw K-quant / IQ4_XS expert slabs [E, N, K] once and build device base-pointer tables."""
    st = _state(owner)
    key = (getattr(gate, "name", id(gate)), getattr(up, "name", id(up)), getattr(down, "name", id(down)), str(dev))
    entry = st["moe"].get(key)
    if entry is not None:
        return entry
    E, I, H = int(gate.shape[0]), int(gate.shape[1]), int(gate.shape[2])
    (g_stride, gu_at), (u_stride, _), (d_stride, d_at) = joined_row(gate.fmt, H), joined_row(up.fmt, H), joined_row(down.fmt, I)

    host_ids = _host_split(owner, int(gate.nbytes) + int(up.nbytes) + int(down.nbytes), E, dev)
    host_set = set(host_ids)
    if host_ids:
        print(f"[expert-host] {getattr(gate, 'name', '?')}: {len(host_ids)}/{E} experts stay in pinned host memory (device short of the pack)", flush=True)
    def _slab_and_ptrs(t, rows, stride):
        hb, exb, hbuf = _host_bytes(t), rows * stride, None
        if host_ids:                                                   # device experts in one slab, the host ones pinned: one pointer table over both
            h2 = hb.reshape(E, exb)
            dbuf = host_copy.move(torch.from_numpy(np.ascontiguousarray(h2[[e for e in range(E) if e not in host_set]])), dev).view(torch.uint8).reshape(-1, exb)
            hbuf = torch.empty((len(host_ids), exb), dtype=torch.uint8, pin_memory=True)
            hbuf.copy_(torch.from_numpy(np.ascontiguousarray(h2[host_ids])))
        else:
            dbuf = host_copy.move(torch.from_numpy(hb), dev).view(torch.uint8).reshape(E, rows, stride).contiguous()
        table = _spill.pointer_table(E, host_ids, dbuf.data_ptr(), 0 if hbuf is None else hbuf.data_ptr(), exb)
        return dbuf if hbuf is None else (dbuf, hbuf), torch.tensor(table, dtype=torch.int64, device=dev)

    g_buf, g_ptrs = _slab_and_ptrs(gate, I, g_stride)
    u_buf, u_ptrs = _slab_and_ptrs(up, I, u_stride)
    d_buf, d_ptrs = _slab_and_ptrs(down, H, d_stride)
    entry = dict(
        E=E, I=I, H=H,
        g_fmt=gate.fmt, u_fmt=up.fmt, d_fmt=down.fmt,
        g_buf=g_buf, u_buf=u_buf, d_buf=d_buf,
        g_ptrs=g_ptrs, u_ptrs=u_ptrs, d_ptrs=d_ptrs,
        g_stride=g_stride, u_stride=u_stride, d_stride=d_stride, gu_at=gu_at, d_at=d_at,      # .._at: from the codes of a row to its scales
        host_ids=list(host_ids),
    )
    st["moe"][key] = entry
    return entry


def _spill_entry(m, k: int) -> int:
    """move k more routed experts of one layer from its device slabs to pinned host memory (evenly spread over the device ones); the pointer
    tables are rewritten in place (same tensors, so a captured graph that reads them stays valid). Returns the device bytes released."""
    E, host = m["E"], list(m.get("host_ids", []))
    plan = _spill.spill_plan(E, host, k)
    if plan is None:
        return 0
    dev_ids, move, new_host, new_dev = plan
    freed = 0
    for p in ("g", "u", "d"):
        buf = m[p + "_buf"]
        dbuf, hbuf = buf if isinstance(buf, tuple) else (buf.view(E, -1), None)
        exb = int(dbuf.shape[1])
        drow = {e: i for i, e in enumerate(dev_ids)}
        hnew = torch.empty((len(new_host), exb), dtype=torch.uint8, pin_memory=dbuf.is_cuda)
        mv = host_copy.move(dbuf.index_select(0, torch.tensor([drow[e] for e in move], dtype=torch.long, device=dbuf.device)), "cpu")
        pos = {e: j for j, e in enumerate(new_host)}
        hnew.index_copy_(0, torch.tensor([pos[e] for e in move], dtype=torch.long), mv)
        if host:
            hnew.index_copy_(0, torch.tensor([pos[e] for e in host], dtype=torch.long), hbuf)
        dnew = (dbuf.index_select(0, torch.tensor([drow[e] for e in new_dev], dtype=torch.long, device=dbuf.device)) if new_dev
                else torch.empty((0, exb), dtype=torch.uint8, device=dbuf.device))
        m[p + "_ptrs"].copy_(torch.tensor(_spill.pointer_table(E, new_host, dnew.data_ptr(), hnew.data_ptr(), exb), dtype=torch.int64))
        m[p + "_buf"] = (dnew, hnew)
        freed += len(move) * exb
    m["host_ids"] = new_host
    if m.get("host_cpu") is not None:                                 # the CPU side's slot map / tables / contexts follow (in place)
        m["host_cpu"].refresh()
    return freed


def _staged(owner, m, A: int):
    """prefill view of a layer whose routed experts are partly in pinned host memory: the host experts' bytes cross the bus once, in one DMA
    per matrix, into a transient device slab (stream ordered, back to the allocator cache when the layer is done, so the next layer and the
    prefill transients reuse it), and pointer tables built on the device point there (no host sync). The grouped prefill kernels read an
    expert once per row block / column tile, each read a small zero-copy access over PCIe; one bulk copy costs less as soon as the chunk
    routes at least one row per expert (A = rows x top-k >= E, so most host experts are touched and re-read). Same bytes, same kernels:
    bitwise the same output. Returns m (nothing to stage, a small chunk, or no device memory for the slab: the zero-copy reads stay) or a
    copy of m with the staged pointer tables."""
    host = m.get("host_ids") or []
    if not host or A < m["E"]:
        return m
    parts = [(p, m[p + "_buf"][1]) for p in ("g", "u", "d") if isinstance(m[p + "_buf"], tuple)]
    if not parts or any(hb is None or hb.shape[0] != len(host) for _, hb in parts):
        return m
    dev = m["g_ptrs"].device
    try:
        slab = torch.empty(sum(int(hb.numel()) for _, hb in parts), dtype=torch.uint8, device=dev)
    except torch.cuda.OutOfMemoryError:
        return m
    if m.get("stage_host") != tuple(host):                            # host ids and per-expert offsets on the device, rebuilt after a spill
        m["stage_host"] = tuple(host)
        m["stage_idx"] = torch.tensor(host, dtype=torch.long, device=dev)
        m["stage_rows"] = torch.arange(len(host), dtype=torch.int64, device=dev)
    v, off = dict(m), 0
    for p, hb in parts:
        n, exb = int(hb.numel()), int(hb.shape[1])
        slab[off:off + n].copy_(hb.view(-1), non_blocking=True)
        t = m[p + "_ptrs"].clone()
        t[m["stage_idx"]] = m["stage_rows"] * exb + (slab.data_ptr() + off)
        v[p + "_ptrs"] = t
        off += n
    v["stage_slab"] = slab                                             # alive until the layer's kernels are queued (allocator reuse is stream ordered)
    return v


def _ex_bytes(m, p) -> int:
    rows = m["I"] if p in ("g", "u") else m["H"]
    return rows * int(m[p + "_stride"])


def spill_experts(owner, nbytes: int) -> int:
    """Release about `nbytes` of device memory by moving routed experts of every MoE layer to pinned host memory (the same layout the load-time
    split uses: the grouped kernels read them over the bus). Used when the requested context does not fit next to the resident experts: the
    context wins over device residency. CUDA only (as the load-time split). Returns the bytes released."""
    if nbytes <= 0 or not torch.cuda.is_available() or getattr(torch.version, "hip", None):
        return 0
    ents = [m for m in _state(owner)["moe"].values() if m["E"] - len(m.get("host_ids", [])) > 0]
    per_k = sum(sum(_ex_bytes(m, p) for p in ("g", "u", "d")) for m in ents)          # bytes released per expert moved from every layer
    if per_k <= 0:
        return 0
    k = _spill.experts_to_spill(nbytes, per_k)
    freed = sum(_spill_entry(m, k) for m in ents)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if freed:
        print(f"[expert-host] spilled {k} more experts/layer to pinned host memory ({freed / 2 ** 30:.2f} GiB) for the requested context", flush=True)
    return freed


class KqExperts(ExpertKernels):
    """Routed SwiGLU on raw K-quant / IQ4_XS stacks: `m` = the uploaded entry (_upload_moe_kq), `lim` the swiglu clamp (0: none)."""

    def __init__(self, owner, m, lim: float, dtype):
        self.owner, self.m, self.lim, self.dtype, self.ext, self.o = owner, m, lim, dtype, _ext(), get_ops("torch")

    def few_rows(self, c):
        """each expert read once for all its rows (fp4_rows.ExpertRows), else fq_moe_*_grouped_q8"""
        ext, m = self.ext, self.m
        g = None if c.T > 64 and m.get("host_ids") else self._by_expert(c, m, self.dtype)          # a prompt reads pinned experts from one bulk copy (_staged)
        if g is None and not (c.T <= 16 and c.k <= 32 and all(m[p + "_fmt"] in KQ_FMT_ID for p in ("g", "u", "d")) and (m["g_fmt"] == m["u_fmt"] or "fmt_up" in (getattr(ext.fq_moe_kq_grouped_mixed_q8, "__doc__", "") or ""))):   # gate != up format (Q3_K_M): fmt_up kernel
            return None
        x2, sel2, w2, R, topk, H, dev = c.x, c.sel, c.w, c.T, c.k, m["H"], c.x.device
        he = yh = None
        if m.get("host_ids") and R <= 16:                              # host experts on the CPU beside the device kernel, not over the bus
            from kyojin_core.backends import moe_host_cpu as _mhc
            he = _mhc.for_entry(m, self.lim, dev)
            if he is not None:
                yh = _mhc.launch(he, x2, sel2, w2)
                w2 = w2 * he.keep[sel2].to(w2.dtype)
                m = dict(m, g_ptrs=he.ptrs["g"], u_ptrs=he.ptrs["u"], d_ptrs=he.ptrs["d"])
        if g is not None:
            out = run_rows(g if he is None else self._by_expert(c, m), replace(c, w=w2))
            return out if he is None else out + _mhc.join(he, yh)
        xh = x2.to(torch.float16).contiguous()
        wh = w2.to(torch.float16).contiguous()
        partial = torch.empty((R * topk, H), dtype=torch.float32, device=dev)
        out = torch.empty((R, H), dtype=torch.float32, device=dev)
        fg, fu, fd = m["g_fmt"], m["u_fmt"], m["d_fmt"]
        fg_i, fu_i, fd_i = KQ_FMT_ID[fg], KQ_FMT_ID[fu], KQ_FMT_ID[fd]
        args = (xh, sel2, wh, m["g_ptrs"], m["u_ptrs"], m["d_ptrs"], m["g_stride"], m["u_stride"], m["d_stride"])
        if (fg == fu and fd == "q4_k" and fg in ("q4_k", "q3_k") and hasattr(ext, "q8_moe_dec") and R >= 3
                and ext.q8_moe_dec(*args, fg_i, fd_i, partial, out, float(self.lim))):
            pass                                                       # q8_moe_dec handled it (returns False when it declines the shape)
        elif fg != fu or max(fg_i, fu_i, fd_i) >= 5:
            ext.fq_moe_kq_grouped_mixed_q8(*args, fg_i, fd_i, partial, out, float(self.lim), fu_i)
        else:
            if fg == fd:
                fn, ids = getattr(ext, f"fq_moe_{fg.replace('_', '')}_grouped_q8"), ()      # q3k, q4k, q5k, q6k, iq4xs
            else:
                fn, ids = ext.fq_moe_kq_grouped_mixed_q8, (fg_i, fd_i)
            fn(*args, *ids, partial, out, *((float(self.lim),) if self.lim > 0.0 else ()))
        if he is not None:
            out = out + _mhc.join(he, yh)
        return out

    def _by_expert(self, c, m, out=None):
        gate, up, down = (_fp4_rows.Stack(m[p + "_fmt"], n, k, (int(m[p + "_stride"]),) * 2, expert=(0, m[at]), at=m[p + "_ptrs"])
                          for p, n, k, at in (("g", m["I"], m["H"], "gu_at"), ("u", m["I"], m["H"], "gu_at"), ("d", m["H"], m["I"], "d_at")))
        return _fp4_rows.ExpertRows.of_tables(_state(self.owner).setdefault("rows_sc", {}), c, gate, up, down, "swiglu", max(self.lim, 0.0), out)

    def grouped(self, c):
        """grouped K-quant prefill on the packed slabs; the host experts of the layer come in one bulk copy, not per-tile bus reads"""
        from kyojin_core.backends.fq_moe_prefill import kq_kernels
        m = self.m = _staged(self.owner, self.m, c.T * c.k)
        return Shape(m["g_fmt"], m["u_fmt"], m["d_fmt"], m["E"], m["H"], m["I"], m["H"], c.T, c.k), kq_kernels(self.ext, m, self.lim, self.dtype)

    def per_expert(self, c):
        from kyojin_core.backends.expert_decode import TorchExpertPass
        m, ext = self.m, self.ext
        I, H = m["I"], m["H"]
        mats = {r: (m[p + "_ptrs"], KQ_FMT_ID[m[p + "_fmt"]]) for r, p in (("gate", "g"), ("up", "u"), ("down", "d"))}
        shapes = {"gate": (I, H), "up": (I, H), "down": (H, I)}

        def fill(role, ids, ids_t, wq):
            ptrs, fid = mats[role]
            ext.fq_dequant_kq_grouped(ptrs.index_select(0, ids_t), wq, 0, len(ids), *shapes[role], fid)

        act = lambda s, c, g, u: _ho.gated_hidden("swiglu", g.float(), u.float(), max(self.lim, 0.0))
        # fp16 slab of a chunk (gate + up + down) capped at ~192 MiB
        return TorchExpertPass(m["E"], shapes, fill, act, dtype=torch.float16, cap=min(32, (192 << 20) // max(1, 6 * I * H)), batch_small=True)

    def finish(self, c, y):
        return y.to(self.dtype)


def moe_experts_kq(owner, x: torch.Tensor, sel: torch.Tensor, w: torch.Tensor, *, gate, up, down, clamp_lim: float = 0.0) -> torch.Tensor:
    """routed experts of three raw K-quant / IQ4_XS stacks (graph/expert_pass.run_switch)"""
    p = KqExperts(owner, _upload_moe_kq(owner, gate, up, down, x.device), clamp_lim, x.dtype)
    return run_switch(p, x, sel.to(torch.int64).contiguous(), w)


class PackedRows:
    """a packed matrix this process made: its bytes live on the device only (the entry of _upload_dense), there is no stored tensor behind it"""
    parts = None

    def __init__(self, fmt: str, shape: tuple):
        self.fmt, self.shape = fmt, shape

    def view(self):
        raise RuntimeError(f"packed {self.fmt} {list(self.shape)}: device bytes only")


def adopt_rows(owner, fmt: str, packed: torch.Tensor, K: int) -> PackedRows:
    """device bytes [N, row bytes] as a weight handle `linear` reads"""
    handle = PackedRows(fmt, (int(packed.shape[0]), K))
    st, key = _state(owner), (id(handle), packed.device.index)
    st["dense"][key], st["keep"][key] = FqMatrix.of(fmt, *handle.shape, qs=packed, gs=1.0), handle
    return handle


def first_rows(owner, handle: PackedRows, n: int) -> PackedRows:
    """rows [0, n) of an adopted weight as their own handle over the same bytes"""
    packed = next(m.qs for (i, _), m in _state(owner)["dense"].items() if i == id(handle))
    return adopt_rows(owner, handle.fmt, packed[:n], int(handle.shape[1]))


class FqHead(HeadOp):
    OPS = "torch"

    def stored(self, c):
        return can_handle_dense(c.x, c.weight)

    def product(self, c):
        return linear(self.be, c.x, c.weight)


class ForeignQuantMixin:
    """Backend mixin (CUDA + ROCm): dispatches packed GGUF K-quant / IQ-quant / Q8_0 / NVFP4
    weights directly to native `kyojin_ext.fq_*` kernels, handing everything else to `super()`."""

    raw_dense_fmts = tuple(sorted(DENSE_FQ_FMTS))
    can_spill_experts = True

    def spill_experts(self, nbytes: int) -> int:
        """move routed experts to pinned host memory until ~nbytes of device memory are released (the requested context wins over residency)"""
        return spill_experts(self, nbytes)

    def linear(self, x, *, weight, bias=None):
        if can_handle_dense(x, weight):
            return linear(self, x, weight, bias)
        return super().linear(x, weight=weight, bias=bias)

    lm_head = head_entry(FqHead)

    def moe_experts(self, x, sel, w, *, act, n_expert, down=None, gate=None, up=None, **k):
        if can_handle_moe_kq(x, act, gate, up, down, limit=k.get("limit", 0.0), beta=k.get("beta", 0.0), linear_beta=k.get("linear_beta", 0.0)):
            _, clamp_lim = split_act(act, k.get("limit", 0.0))
            return moe_experts_kq(self, x, sel, w, gate=gate, up=up, down=down, clamp_lim=clamp_lim)
        return super().moe_experts(x, sel, w, act=act, n_expert=n_expert, down=down, gate=gate, up=up, **k)
