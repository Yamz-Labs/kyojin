# SPDX-License-Identifier: MIT
"""Few rows (up to 64) of a quantized matrix, read once as stored: ext/csrc/fp4_rows.cu (CUDA tensor cores / gfx11 WMMA), one library per weight format."""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, replace

import torch

from kyojin_core import settings
from kyojin_core.backends import caps as _caps
from kyojin_core.backends.expert_decode import scratch_buf
from kyojin_core.backends.linear_route import EXPERT_SLOTS as MAX_SLOTS, STORED_FP16_UNITS, TENSOR_CORE, expert_rows, few_range, trellis_range
from kyojin_core.backends.rocm.kernels import bind, launch
from kyojin_core.graph.grouped_experts import RowKernels
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.formats import FP8_STORED_FORMATS, MXFP4_FMT, NVFP4_FMT
from kyojin_core.weights.fp8_block import FIXED_GS
from kyojin_core.weights.fq_formats import ROWS_MIN_K, ROWS_ONLY_FMTS, one_scale_row_bytes, stored_row_bytes

# (exponent byte that stands for 2^0, global factor of every matrix of the format): 2^(that - 127) of MXFP4, the fixed factor of FP8 expert scales
EXPERT_SCALE = {NVFP4_FMT: (0, 1.0), MXFP4_FMT: (120, 2.0 ** -7), **dict.fromkeys(FP8_STORED_FORMATS, (0, FIXED_GS))}


def scale_base(fmt: str) -> int:
    return EXPERT_SCALE.get(fmt, (0, 1.0))[0]


ACTS = {"situ": 0, "silu": 1, "swiglu": 1, "geglu": 2, "relu2_clamp": 3}
DOWN = 4                 # the plain product
MIN_K = ROWS_MIN_K       # four warps along k, one window each
_LIB: dict = {}


def lib(fmt=NVFP4_FMT, dev="cuda"):
    """the kernel library of `fmt` for this torch build (compiled on demand), None when it cannot be built or loaded here"""
    if fmt not in _LIB:
        try:
            from kyojin_core.ext.build import lib_so_path
            kind = _caps.of(torch.device(dev)).kind
            so = ctypes.CDLL(lib_so_path(kind, f"librows_{fmt}_{kind}.so"))
            _LIB[fmt] = bind(so, fp4_rows_launch="PPPFIPIIIIIIP", fp4_rows_decode="PPIPIIP", fp4_rows_window="", fp4_rows_align="", fp4_plan_ints="I", fp4_plan_launch="PIIPP",
                             fp4_experts_launch="IPPPIPPPPPIPPPIIIIIILLLLLLFFFFP")
            if hasattr(so, "fp4_rows_rescore"):               # the interleaved libraries
                bind(so, fp4_rows_rescore="PPIPPFIPPPIIIFP")
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] {fmt} few-row kernel unavailable ({type(e).__name__}: {str(e)[:160]}): dequant + GEMM", flush=True)
            _LIB[fmt] = None
    return _LIB[fmt]


def form(m) -> str:
    """the reader of `m`'s stored bytes: its format, "q4_one" for a Q4_K matrix kept with one scale per block (ext/csrc/q4_rows.cuh), "" for bytes none reads"""
    size = m.qs.numel() * m.qs.element_size()
    if size == m.n * stored_row_bytes(m.fmt, m.k, m.meta is None):
        return m.fmt
    return "q4_one" if m.fmt == "q4_k" and size == m.n * one_scale_row_bytes(m.k) else ""


def span(m, dev) -> tuple:
    """(first, last) row count this kernel serves for the matrix `m` on `dev`, () = none: linear_route.route's `few`"""
    unit, fmt = _caps.of(dev).matrix_unit, form(m)
    rows = few_range(fmt, unit, m.k, _caps.fed(dev))
    if rows and m.fp16_rows:
        rows = (1, rows[1])
    if not rows or m.k < MIN_K:
        return ()
    so = lib(fmt)
    if so is None or m.k % so.fp4_rows_window() or m.qs.data_ptr() % so.fp4_rows_align() or not (m.qs.is_contiguous() and (m.meta is None or m.meta.is_contiguous())):
        return ()
    return rows


def serves_from_one(fmt: str, k: int, dev) -> bool:
    """a matrix of this format and width can stay in its stored bytes with fp16 rows (StoredMatrix.fp16_rows): this kernel from the first row on"""
    unit = _caps.of(torch.device(dev)).matrix_unit
    return (unit in STORED_FP16_UNITS or bool(settings.get("KYOJIN_STORED_ROWS"))) and fmt not in ROWS_ONLY_FMTS and bool(few_range(fmt, unit)) and k >= MIN_K and (so := lib(fmt, dev)) is not None and k % so.fp4_rows_window() == 0


def product(m, x, out_dt, out=None):
    """x [M, k] -> [M, n] in out_dt (fp16 saturated, or fp32), written to `out` when given; x is read as fp16, saturated"""
    M = int(x.shape[0])
    from kyojin_core.backends.gemv_triton import half_sat
    xh = half_sat(x)
    y = torch.empty((M, m.n), dtype=out_dt, device=xh.device) if out is None else out
    launch(lib(form(m)).fp4_rows_launch, xh, m.qs, m.meta, float(m.gs), scale_base(m.fmt), y, int(out_dt == torch.float32), M, m.n, m.k, m.k, m.n)
    return y


def rescores(fmt: str, k: int, dev="cuda") -> bool:
    """`rescore` reads rows of this format and width"""
    so = lib(fmt, dev)
    return so is not None and hasattr(so, "fp4_rows_rescore") and k % so.fp4_rows_window() == 0 and k <= 16384


def rescore(fmt, s, x, qs, meta, gs, err, lim, rel: float):
    """fp32 [T, V]: the exact product x [T, K] @ row v of the stored matrix qs [V, row bytes] where s + margin reaches the floor of `lim`, s elsewhere"""
    V, K = int(s.shape[1]), int(x.shape[1])
    out = torch.empty_like(s)
    launch(lib(fmt).fp4_rows_rescore, s, x, int(x.dtype == torch.float32), qs, meta, float(gs), scale_base(fmt), err, lim, out, int(x.shape[0]), V, K, float(rel))
    return out


def trellis_span(trellis, book: str) -> frozenset:
    """the row counts this kernel serves for an EXL3 trellis [k / 16, n / 16, 8 k2]"""
    k, k2 = 16 * int(trellis.shape[0]), int(trellis.shape[2]) // 8
    unit = _caps.of(trellis.device).matrix_unit
    rows = trellis_range(unit, k2, book)
    if not rows or k < MIN_K or not trellis.is_contiguous():                # the kernel takes no row stride
        return frozenset()
    so = lib(f"exl3_{k2}_{book}")
    if so is None or k % so.fp4_rows_window():
        return frozenset()
    served = frozenset(range(rows[0], rows[1] + 1))
    if unit == TENSOR_CORE and k2 % 2 == 0:
        from kyojin_core.backends.exl3_rows import few_rows
        served |= few_rows(k, 16 * int(trellis.shape[1]), k2 // 2, book)
    return served


def trellis_product(trellis, book: str, xh, y):
    """y [M, n] (fp16 saturated, or fp32) = xh fp16 [M, k] @ the decoded trellis: rotated rows in, rows to rotate out"""
    (kt, nt, w), M = trellis.shape, int(xh.shape[0])
    launch(lib(f"exl3_{w // 8}_{book}").fp4_rows_launch, xh, trellis, 0, 1.0, 0, y, int(y.dtype == torch.float32), M, 16 * nt, 16 * kt, 16 * kt, 16 * nt)
    return y


def loadable(fmts, stored, dev, asked: bool = False) -> tuple:
    """`fmts` without the ones only this kernel reads, unless KYOJIN_STORED_ROWS is set (or `asked`: another knob names these formats) and it runs on `dev`; `stored`: the formats of the pack (no other library
    is built). Off by default. Time of the matrix decoded to fp16 at load / this one, K x N 5120 x 17408 and 2048 x 5120 (sm_86 | gfx11): 1..16 rows
    1.8-3.5 | 2.6-6.7, 32 rows 1.2-1.7 | 2.2-3.8, 64 rows 0.7-1.0 | 1.8-2.4. Prompts (5120 x 17408, backends/prompt_rows): 128 rows 0.65-0.75 | 1.4-1.6,
    256 rows 0.5-0.55 | 1.25, 512 rows 0.75-0.9 | 0.86-0.94, 1024 rows 0.85 | 1.0-1.15. A third of the memory.
    FP8 (3072 x 4096 .. 17408 x 5120, half the memory of the fp16 matrix a pack loads as): 1..32 rows 1.2-1.6 | 1.1-3.1, 64 rows 0.8-1.5 | 1.7-2.6, prompts of 128 rows
    0.3-0.7 | 0.6-1.7, 512 rows 0.5 | 0.6-1.0, 2048 rows 0.8 | 0.8-1.0.
    MXFP4 (5120 x 17408, 6656 x 6656, 2048 x 5120, a quarter of the memory): 1..16 rows 2.7-3.8 | 1.0-3.6, 32 rows 1.5-2.3 | 1.6-2.7, 64 rows 0.9-1.6 | 1.5-2.5,
    prompts, the better of the prompt kernel and decode + GEMM, 128 rows 0.5-0.7 | 1.2-1.6, 512 rows 0.7-0.8 | 0.8-1.0, 2048 rows 0.9 | 0.9-1.3."""
    unit = _caps.of(torch.device(dev)).matrix_unit if asked or settings.get("KYOJIN_STORED_ROWS") else ""
    return tuple(f for f in fmts if f not in ROWS_ONLY_FMTS or (unit and f in stored and lib(f, dev) is not None))


def decode(fmt, qs, meta, n, k, base=None, out=None):
    """the fp16 matrix [n, k] the products of `fmt` multiply by, without the global scale"""
    w = torch.empty((n, k), dtype=torch.float16, device=qs.device) if out is None else out
    launch(lib(fmt).fp4_rows_decode, qs, meta, scale_base(fmt) if base is None else base, w, n, k)
    return w


def _scales_fit(m) -> bool:
    """every code * 2^(scale - base) of an MXFP4 stack is a finite fp16; read back once per stack, never inside a capture"""
    if m.mode != MXFP4_FMT or m.row_ptrs is not None:                    # row_ptrs: the loader already bounded the scales (packed_experts.E8M0_KERNEL)
        return True
    fit = m.__dict__.get("_fp4_fit")
    if fit is None:
        if _caps.capturing():
            return False
        fit = m._fp4_fit = int(m.scales.max()) <= EXPERT_SCALE[MXFP4_FMT][0] + 13
    return fit


def live_experts(dev):
    """ext/csrc/live_cols.cu where the experts behind a ReLU are stored by input (Caps.experts_by_input), else None"""
    from kyojin_core.backends.block_exp_triton import _cols_lib
    return _cols_lib() if _caps.of(dev).experts_by_input else None


@dataclass(frozen=True)
class Stack:
    """one stored projection of the E experts as fp4_experts_launch reads it: codes and scales of expert 0 with the bytes to the next row / expert / up row, or
    (`at`, `up_at`) a device table with the address of each expert's rows, their scales expert[1] bytes behind the codes"""
    fmt: str
    n_out: int
    n_in: int
    row: tuple                 # bytes from one row to the next: (codes, scales)
    q: object = 0
    scales: object = 0
    factor: object = 0
    expert: tuple = (0, 0)
    up: tuple = (0, 0)
    at: object = 0
    up_at: object = 0
    by_input: bool = False

    @staticmethod
    def of(m, ff: int = 0, interleaved: bool = False):
        """a graph/packed_experts.PackedExperts stack; ff: rows of its gate half, 0 = one matrix"""
        up, step = (1, 2) if interleaved else (ff, 1)                        # rows from a gate row to its up row, and to the next gate row
        (eq, rq), (em, rm) = m.q.stride()[:2], m.scales.stride()[:2]
        return Stack(m.mode, ff or m.n_out, m.n_in, (rq * step, rm * step), m.q, m.scales, 0 if m.factor is None else m.factor, (eq, em), (rq * up, rm * up) if ff else (0, 0),
                     by_input=m.by_input)


def takes(fmts, widths, experts: int, T: int, k: int, act: str, dev) -> bool:
    """T rows of k out of `experts` in these formats and input widths are this kernel's: the measured table (linear_route.expert_rows), a library, a width it reads"""
    return (act in ACTS and k <= MAX_SLOTS and expert_rows(_caps.of(dev).matrix_unit, T, k, experts, *fmts, width=min(widths)) and all(lib(f) is not None for f in fmts)
            and all(w >= MIN_K and w % lib(f).fp4_rows_window() == 0 for f in fmts for w in widths))


def _stack_ok(m) -> bool:
    return (m.q.dtype == torch.uint8 == m.scales.dtype and not any(v % lib(m.mode).fp4_rows_align() for v in (m.q.stride(0), m.q.stride(1), m.q.data_ptr()))
            and m.q.stride(2) == 1 == m.scales.stride(2) and _scales_fit(m))


class ExpertRows(RowKernels):
    """the routed experts of a few rows: slots grouped by expert on the device, each distinct expert read once per 8 (CUDA) or 16 (gfx11) of its rows; three
    launches (two for one row, one more when gate and up have two formats), no host sync; MAX_SLOTS pairs at most, more rows go in slices. Buffers from the caller's scratch: stable addresses in a captured
    graph. `inner`: the stack that holds gate and up (or up alone, relu2), or the pair (gate, up)."""
    weighted, max_slots = True, MAX_SLOTS

    def __init__(self, sc, inner: tuple, down: Stack, act: str, beta: float = 0.0, linear_beta: float = 0.0, limit: float = 0.0, out=None):
        self.o, self.out = get_ops("torch"), out
        self.sc, self.inner, self.dn, self.kind, self.curve = sc, inner, down, ACTS[act], (float(beta), float(linear_beta), float(limit))

    @staticmethod
    def of(sc, c):
        """the kernels of the call `c` (graph/packed_experts.PackedCall), None when they do not take it"""
        gu, dn, act = c.gate_up, c.down, "relu2_clamp" if c.relu2 else c.act
        if c.w is None or not takes((gu.mode, dn.mode), (gu.n_in, dn.n_in), gu.n_expert, c.T, c.k, act, c.x.device) or not (_stack_ok(gu) and _stack_ok(dn)):
            return None
        return ExpertRows(sc, (Stack.of(gu, 0 if c.relu2 else c.ff, c.interleaved),), Stack.of(dn), act, c.beta, c.linear_beta, c.limit, c.x.dtype)

    @staticmethod
    def of_tables(sc, c, gate: Stack, up: Stack, down: Stack, act: str, limit: float, out=None):
        """three ggml stacks behind address tables; out: dtype of the sum over the slots, None = fp32"""
        if not takes((gate.fmt, up.fmt, down.fmt), (gate.n_in, down.n_in), int(gate.at.shape[0]), c.T, c.k, act, c.x.device):
            return None
        return ExpertRows(sc, (replace(gate, up_at=up.at),) if gate.fmt == up.fmt else (gate, up), down, act, limit=limit, out=out)

    def _buf(self, c, name, shape, dt):
        return scratch_buf(self.sc, c.x.device, (name, *shape), shape, dt)

    def _run(self, kind, m: Stack, x, topk, y, gate=0, wt=0):
        base, gs = EXPERT_SCALE.get(m.fmt, (0, 1.0))
        launch(lib(m.fmt).fp4_experts_launch, kind, x, *self.slots, m.q, m.scales, m.at, m.up_at, m.factor, base, gate, wt, y, int(y.dtype == torch.float32), int(y.shape[0]), topk,
               m.n_out, m.n_in, int(x.shape[1]), *m.row, *m.expert, *m.up, gs, *self.curve)
        return y

    def gate_up(self, c, ids):
        S, (*first, m) = c.T * c.k, self.inner
        ids, i64 = ids.contiguous(), int(ids.dtype == torch.int64)
        plan = 0
        if c.T > 1:
            so = lib(m.fmt)
            plan = self._buf(c, "fp4_plan", (so.fp4_plan_ints(S),), torch.int32)
            launch(so.fp4_plan_launch, ids, i64, S, plan)
        self.slots = (plan, ids, i64)
        from kyojin_core.backends.gemv_triton import half_sat
        x = half_sat(c.x)
        gate = self._run(DOWN, first[0], x, c.k, self._buf(c, "fp4_g", (S, m.n_out), torch.float32)) if first else 0
        return self._run(self.kind, m, x, c.k, self._buf(c, "fp4_h", (S, m.n_out), torch.float16), gate)

    def down(self, c, ids, h):
        y, wt = self._buf(c, "fp4_y", (int(h.shape[0]), self.dn.n_out), torch.float32), c.w.reshape(-1).float().contiguous()
        if not self.dn.by_input:
            return self._run(DOWN, self.dn, h, 1, y, wt=wt)
        base, gs = EXPERT_SCALE[self.dn.fmt]
        launch(live_experts(h.device).live_experts_launch, *self.slots, self.dn.q, self.dn.scales, *self.dn.expert, h, wt, y, gs, base, int(h.shape[0]), self.dn.n_out, self.dn.n_in)
        return y

    def total(self, y):
        """the bits of y.sum(1).to(out), in one launch"""
        from kyojin_core.backends.fastops_triton import slot_sum
        return slot_sum(y.reshape(-1, y.shape[-1]), *y.shape[:2], self.out or torch.float32)
