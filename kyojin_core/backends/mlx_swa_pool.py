"""MLX primitives of `rope_head_norm` and `attn_swa_pool` (window + gated-pool compressor + sink, k = v). The composition is graph/swa_block.py,
shared with torch; this module holds the state layout, the table upload and the Metal kernel calls. No model name: every size comes from the block
attrs and the weights.

State: FIXED shapes (graph.swa_block.open_state; ring wk / wpos, pool P = pool_cap // ratio + 1), so a T = 1 step is a pure function of
(tokens, pos, state tree) and compiles. Prefill (T > 1) reads host ints (pos[0]) and works on any chunk size / alignment: attention is [T, W + T + n_pool], never [T, T_total].
Parity with the torch kit in tests/ernie55/test_swa_pool_mx.py."""
from __future__ import annotations

import os

from kyojin_core.ext.mlx import flags as _flags

from kyojin_core.graph import swa_block as SB
from kyojin_core.graph.swa_block import SMALL_T

POOL_MIN_ROWS = 2048                                              # first compressed-entry pool allocation
FAST = os.environ.get("KYOJIN_FP32_MM", "").strip().lower() != "exact"  # GPU default plain matmul (~10% faster dec, +36% pf); exact hi/lo via KYOJIN_FP32_MM=exact or FAST=False (mlx_exact_rows)
POOL_CAP = int(os.environ.get("KYOJIN_SWA_POOL_CAP", "16384"))     # max position the pool / rope tables cover


def rec_on():
    """KYOJIN_MAC_SPEC=1: every state also keeps the rows of its last T <= SMALL_T call (fixed-shape arrays, compile-safe) so a rejected speculative tail rewinds with no replay"""
    return _flags.value("mac_spec").strip().lower() in ("1", "on", "true", "yes")


def _mx():
    import mlx.core as mx
    return mx


def mm32(a, b):
    """fp32 a @ b. On CPU (or KYOJIN_FP32_MM=exact), uses exact hi/lo bf16 splitting for 1e-3 reference parity.
    On GPU by default, runs a single native matmul (3x fewer GEMMs in attention prefill, ~10% faster decode)."""
    mx = _mx()
    mode = os.environ.get("KYOJIN_FP32_MM", "").strip().lower()
    if mode == "fast" or (FAST and mode != "exact" and mx.default_device() == mx.gpu):
        return a @ b
    return SB.exact_mm(_KIT.o, a, b)


def mm32_rows(a, b):
    """mm32 of token rows [T, K] (router, compressor): one row is exact as a plain matmul (1.6e-7 vs float64), no hi/lo split of the weight"""
    return a @ b if a.ndim == 2 and a.shape[0] == 1 else mm32(a, b)


def _out_dtype(q):
    mx = _mx()
    return q.dtype if q.dtype in (mx.float32, mx.float16, mx.bfloat16) else mx.float32


def sdpa_dtype():
    """the fused-SDPA form's dtype (fp16).
    ERNIE KL vs an exact-fp32 reference (KYOJIN_FP32_MM=exact loop), 8160 rows: fp16 6.2e-2 < batched fp32-fast 7.5e-2 < bf16 9.6e-2."""
    return _mx().float16


class _MlxSwaKit(SB.OpKit):
    """the fixed-shape state and the Metal kernels of graph.swa_block (see its module docstring)"""
    ring = ("wk", "wpos")
    fixed = True
    mm = staticmethod(mm32)

    @property
    def pool_cap(self):
        return POOL_CAP

    @property
    def min_rows(self):
        return POOL_MIN_ROWS

    def record(self):
        return rec_on()

    def work(self, q):
        return "float32"

    def project(self, x, c, each_row=False):
        """[T, hd] compressor projections (per token); the kernel is chosen by shape. each_row: the rows of N sessions, bitwise the T = 1 step of each"""
        from kyojin_core.graph.weight_cache import widened
        from kyojin_core.ext.mlx import gemv_rows32 as GD
        mx, o, W = _mx(), self.o, (c.ckv, c.cgate)
        xf = x.astype(mx.float32)
        parts = [xf[j:j + 8] for j in range(0, xf.shape[0], 8)] if each_row else [xf]
        if all(GD.supported(p, *W) for p in parts):                         # both projections in ONE launch, weights read as stored (bf16: no fp32 copy)
            outs = [GD.gemv_dual(p, *W) for p in parts]
            return outs[0] if len(outs) == 1 else tuple(o.concat(list(ys), 0) for ys in zip(*outs))
        W = [widened(o, w, mx.float32) for w in W]
        if each_row:                                                        # [N, 1, D]: one batched GEMV per weight (a GEMM of M = N is not exact)
            return tuple((xf[:, None] @ w.T[None])[:, 0] for w in W)
        if GD.supported(xf, W[0]):                                          # T = 2..8 rows: one weight read for all rows (the fp32 GEMM path is 3-4x the GEMV)
            return tuple(GD.gemv_rows(xf, w) for w in W)
        return tuple(mm32_rows(xf, w.T) for w in W)

    def gated(self, blocks, c):
        return blocks                                                      # the open block already buffers the projections

    def rms(self, e, w, eps):
        return _mx().fast.rms_norm(e, w, eps)

    rope_limits = dict(step=2, least=0, rest=0, pow2=False)

    def rope_on(self, x, pos):
        mx = _mx()
        return x.dtype in (mx.float16, mx.bfloat16, mx.float32) and mx.default_device().type == mx.gpu

    def rope_launch(self, x, pos, *, n_head, head_dim, rope_dim, base, eps, norm, inverse, yarn):
        from kyojin_core.ext.mlx import rope_head_norm as rhn
        c, s = self.tables(rope_dim, base, yarn)
        return rhn.rope_head_norm_fused(x, pos, c, s, n_head=n_head, head_dim=head_dim, rope_dim=rope_dim, eps=eps, norm=norm, inverse=inverse)

    def sdpa_sinks(self, q, k, v, scale, mask, sinks):
        return _mx().fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)

    def set_rows(self, a, idx, v):
        return self.o.ring_write(a, idx, v, 0)

    def put_row(self, pool, b, row):
        return _mx().slice_update(pool, row, b.reshape(1), (0,))

    def slot_fused(self, state, c, rows, pos):
        """one fused launch instead of ~15 for decode / verify rows (same values, fp32 reorder only)"""
        from . import mlx_swa_comp as SC
        T = rows[0].shape[0]
        if not (SC.enabled() and SC.supported(c.head_dim, T, c.ratio)):
            return None
        cos, sin = self.tables(c.rope_dim, c.base, c.yarn)
        f32 = _mx().float32
        state["pk"], state["ps"], state["pool"] = SC.update(*rows, pos, state["pk"], state["ps"], state["pool"], c.cape.astype(f32),
                                                            c.cnorm.astype(f32), cos, sin, eps=c.eps, rope_dim=c.rope_dim)
        return state["pool"]

    def fused(self, q, keys, kpos, pos, pool, sinks, c, scale):
        """decode / verify rows: ONE launch (ring + pool + sink), no mask / score tensors"""
        from kyojin_core.ext.mlx import swa_pool_dec as SD
        if not SD.supported(q, keys, pool):
            return None
        return SD.attend(q, keys, kpos, pos, pool, sinks, window=c.window, ratio=c.ratio, scale=scale, out_dtype=_out_dtype(q))

    def chunk(self, q, keys, kpos, pos, pool, sinks, c, scale):
        """prompt chunk on the GPU: the NAX flash kernel, else the fused SDPA form; None on CPU (the batched block form runs)"""
        mx = _mx()
        if mx.default_device() != mx.gpu:
            return None
        from kyojin_core.ext.mlx import swa_pool_flash as SF                # one NAX kernel, no glue (ERNIE 8K: 12.9 -> 5.0 ms)
        if SF.enabled() and SF.supported(q, keys, pool, window=c.window):
            return SF.attend(q, keys, kpos, pos, pool, sinks, window=c.window, ratio=c.ratio, scale=scale, dtype=sdpa_dtype(),
                             out_dtype=_out_dtype(q))
        return SB.swa_blocks_fused(self.o, self, q, keys, kpos, pos, pool, sinks, window=c.window, ratio=c.ratio, scale=scale, qb=64,
                                   dtype=sdpa_dtype())

    def lanes(self, q, keys, kpos, pos, pools, sinks, c, scale):
        """ONE launch for the N lanes"""
        from kyojin_core.ext.mlx import swa_pool_dec as SD
        if not SD.supported(q[:1], keys[0], None if pools is None else pools[0]):
            return None
        mx = _mx()
        return SD.attend_lanes(q[:, None], mx.stack(keys), mx.stack(kpos), pos[:, None], pools, sinks, window=c.window, ratio=c.ratio,
                               scale=scale, out_dtype=_out_dtype(q))


_KIT = _MlxSwaKit("mlx")


class MlxSwaPool(SB.SwaBatched):
    swa_ops, swa_kit = "mlx", _KIT
