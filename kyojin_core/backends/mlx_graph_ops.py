# SPDX-License-Identifier: MIT
"""MLX implementations for kyojin_core.graph (OpTable and batched-row helpers)."""
from __future__ import annotations

import contextlib

import mlx.core as mx
import numpy as np

from kyojin_core.backends.common import make_project_out
from kyojin_core.backends.mlx_fused_ops import MlxFusedOps
from kyojin_core.backends.registry import FRAMEWORKS
from kyojin_core.graph.fixed_state import row
from kyojin_core.graph.grouped_experts import first_tiles
from kyojin_core.graph.ops import _Shared

TOPK_KERNEL_MIN = 16384      # keys a row from which top_idx runs the top-k kernel: below it a full argsort costs the same


def _metal_project(y, Rm, w):
    from kyojin_core.ext.mlx.gpu_port_glue import project_out as kernel
    return kernel(y, Rm, w) if mx.default_device() == mx.gpu else None


def _host_directions(R, _y):
    """ablit's refusal directions (a tensor of the fitting runtime, or numpy) as a fp32 array"""
    import numpy as np
    return mx.array(np.asarray(R.detach().cpu().float() if hasattr(R, "detach") else R, np.float32))


class MlxOps(MlxFusedOps, _Shared):
    kind = "mlx"
    xp = mx
    array = staticmethod(mx.array)
    FP16_STREAM = False             # mlx: per-graph stream dtype, no fp32 -> fp16 cast of block outputs
    HEAD_SCREEN = True              # graph/head_screen: 43 200 greedy tokens over 3 models, 0 different; 1 row 12.09 -> 10.57, 2.66 -> 2.39, 12.72 -> 12.72 ms
    HEAD_SCREEN_ROWS = 8            # hidden rows of a pass it was measured on
    HC_OUT16 = None                 # hc_input_norm: the reference array's own dtype
    ANGLE = "float32"               # dtype of the rotary angles: Metal has no fp64
    def rows_repeated(self, x) -> bool: return False
    def capturing(self, x) -> bool: return False
    POS_CONTIGUOUS = True           # rope reads pos[0] as the offset: a block reading pos runs per session

    GQA_FOLD = False                # the fused SDPA takes fewer KV heads (folded rows round differently in bf16)

    def as_long(self, values, dev): return mx.array(values, dtype=mx.int32)
    def own_copy(self, x): return x

    def __init__(self):
        self.mx = mx

    def rmsnorm(self, x, w, eps): return self.mx.fast.rms_norm(x, w, eps)
    def rms32(self, x, w, eps): return self.mx.fast.rms_norm(x.astype(self.mx.float32), w, eps)

    def linear(self, x, w, bias=None):
        y = x @ w.T
        return y if bias is None else y + bias

    def _rope1(self, x, pos, dims, base):
        if isinstance(pos, int) or getattr(pos, "ndim", 1) == 0:
            return mx.fast.rope(x, dims, traditional=False, base=base, scale=1.0, offset=pos)
        return super()._rope1(x, pos, dims, base)

    _inv: dict = {}
    def rope_inv(self, dims, base, dev=None):
        """kept per (dims, base): a step rotates twice per indexer layer. Evaluated before it is kept: every thread reads it, and a lazy
        array can only be evaluated by the thread that made it ("There is no Stream(gpu, N) in current thread")"""
        key = int(dims), float(base)
        if key not in self._inv:
            inv = super().rope_inv(*key, dev)
            self.mx.eval(inv)
            self._inv[key] = inv
        return self._inv[key]

    def sdpa(self, q, k, v, mask=None, scale=1.0):
        return self.mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)

    def key_rows(self, q, k, v, idx, valid, scale, sinks, pos_q, pos_k, window):
        """prompt rows (T > 8), K >= 1024: each row reads its keys in place, fp32 online softmax"""
        if q.shape[0] <= 8 or sinks is not None or window:
            return None
        from kyojin_core.ext.mlx import sparse_attn as SA
        if SA.slice_takes(q, k, v, idx.shape[1]):
            return SA.slice_attention(q, k, v, idx, valid, scale)
        from kyojin_core.ext.mlx import sdpa_len as SL
        q4, (k4, v4) = q.transpose(1, 0, 2)[None], (x.reshape(1, 1, *x.shape[::2]) if x.shape[1] == 1 else x.transpose(1, 0, 2)[None] for x in (k, v))
        if not SL.routes_tokens(q4, k4, v4, idx):
            return None
        return SL.sdpa_tokens_rows(q4.astype(k.dtype), k4, v4, scale, idx, valid)[0].transpose(1, 0, 2).astype(q.dtype)

    def key_attend(self, q, k, v, ids, ok, scale, sinks):
        # BACKEND-ONLY: the fused sdpa, not gpu_port_glue.sparse_gqa (proven equal in tests/ext/test_portable_sparse_gqa.py): that core reads each key once per
        # query head and is 0.16-0.25x of it on Metal (T 1-8, 32-64 heads, K 1024-2048: 0.26-0.57 -> 1.1-2.4 ms)
        if sinks is not None:
            return super().key_attend(q, k, v, ids, ok, scale, sinks)
        if k.shape[1] == 1:                                      # one key head: flat rows, no swapped unit axis (that costs a copy, +0.05 ms a call)
            kk, vv = (x.reshape(-1, x.shape[2])[ids][:, None] for x in (k, v))
        else:
            kk, vv = (x[ids].swapaxes(1, 2) for x in (k, v))
        return self.sdpa(q[:, :, None].astype(k.dtype), kk, vv, mask=ok[:, None, None, :], scale=scale)[:, :, 0].astype(q.dtype)

    def softmax(self, x, axis=-1): return self.mx.softmax(x, axis=axis, precise=True)
    def argsort(self, x, axis=-1): return self.mx.argsort(x, axis=axis)
    PAIR_ID_DTYPE = None            # the routing's own dtype
    def pair_groups(self, flat, k, n_expert):
        """(order, inverse, sorted ids, row of each sorted pair) in one launch of the portable grouping core; None: off the GPU, > 1024 experts, no pair"""
        if mx.default_device() != mx.gpu or n_expert > 1024:
            return None
        from kyojin_core.ext.mlx import gpu_port_glue as G
        return G.moe_group(flat, k)
    def expert_order(self, flat, n_expert): return mx.argsort(flat)
    def sorted_counts(self, ids, n): return np.bincount(np.array(ids).astype(np.int64), minlength=n).tolist()
    def unsort(self, y, order, inv=None): return y[mx.argsort(order) if inv is None else inv]
    def expert_tiles(self, flat, n_expert, tile):
        """(order, first row of every expert, first tile of every expert) of the flat expert ids, uint32: one counting-sort launch up to 1024 experts"""
        flat = flat.astype(mx.uint32)
        if n_expert <= 1024:
            from kyojin_core.ext.mlx.foreign_kqgmm import csort
            order, first, off = csort(flat, n_expert, tile)
            return order, off, first
        off = mx.concatenate([mx.zeros((1,), mx.int32), mx.cumsum(mx.zeros((n_expert,), mx.int32).at[flat.astype(mx.int32)].add(1))])
        return mx.argsort(flat).astype(mx.uint32), off.astype(mx.uint32), first_tiles(self, off, tile).astype(mx.uint32)

    def top_sorted(self, x, k):
        """the k largest along the last axis, descending -> (values, indices)"""
        i = self.top_idx(x, k)                                       # ties by id; a long float row takes the top-k kernel, not a sort of every key
        return mx.take_along_axis(x, i, axis=-1), i

    def gather(self, x, idx, axis=0): return self.mx.take(x, idx, axis=axis)
    def cast(self, x, dtype):
        """same dtype = the array itself (as torch): graph/poshint knows the pass's position slices by identity"""
        dt = getattr(self.mx, dtype) if isinstance(dtype, str) else dtype
        return x if x.dtype == dt else x.astype(dt)

    def put(self, a, device=None, non_blocking=False): return self.mx.array(a)         # unified memory: no device argument
    def host(self, x):
        import numpy as np
        return np.array(x)
    def to(self, x, device, non_blocking=False): return x
    def device_of(self, x): return None
    def contiguous(self, x): return x
    def owned(self, x): return x
    def amax(self, x, axis): return self.mx.max(x, axis=axis)
    def eval(self, *xs): self.mx.eval(*xs)
    def submit(self, *xs): self.mx.async_eval(*xs)

    def from_rows(self, n, parts):
        parts = list(parts)
        return parts[0] if len(parts) == 1 else self.mx.concatenate(parts, axis=0)

    TRACES = FRAMEWORKS["mlx"]["traces"]                   # lazy arrays: a whole draft compiles to one function, buffers are replaced
    def nograd(self): return contextlib.nullcontext()
    def compile(self, fn):
        from kyojin_core.ext.mlx.kernels import traced
        return self.mx.compile(traced(fn))
    def overwrite(self, bufs, rows): return [row(rows, r) for r in range(len(bufs))]          # new arrays
    def set_rows(self, buf, start, rows):
        return self.mx.slice_update(buf, rows.astype(buf.dtype), self.mx.array([start], dtype=self.mx.int32), (0,))
    def fq8(self, x):
        from kyojin_core.backends.mlx_act_fakequant import fake_quant_fp8_ue8m0
        return fake_quant_fp8_ue8m0(x)
    def fq8_linear(self, x, w, be):
        from kyojin_core.backends.mlx_mla_dsa import _apply_lin_fq8
        return _apply_lin_fq8(x, w)
    def norm_kernel(self, x, w, eps, be):
        from kyojin_core.backends.mlx_mla_dsa import _rms_norm
        return _rms_norm(x, w, eps)
    def pair_rope(self, dims, base, device, scaling=None):
        from kyojin_core.backends.mlx_mla_dsa import _MlaDsaRoPE
        return _MlaDsaRoPE(dims, base, scaling)
    def sink_attend(self, q, kv, mask, sinks, scale):
        return self.mx.fast.scaled_dot_product_attention(q, kv, kv, scale=scale, mask=mask, sinks=sinks)
    def row_invariant(self):
        from kyojin_core.engine.exl3_route import row_invariant
        return row_invariant()

    def row_invariant_ok(self, w) -> bool:
        """w is a linear whose rows keep their bits whatever the row count of the launch (under row_invariant()): a plain array weight does not promise it"""
        while w is not None and not hasattr(w, "row_invariant_ok"):
            w = getattr(w, "inner", None)
        return w is not None and w.row_invariant_ok()

    def release_cache(self): pass
    def markov(self, w1, w2, prev: int): return (w2 @ w1[:, prev].astype(w2.dtype)).astype(self.mx.float32)
    def draft_device(self, table, dev): return None
    def draft_packed(self, dev) -> bool:
        """a drafter's stored matrices stay packed: the kernels that serve a target pack's stored linears read them"""
        return mx.metal.is_available() and mx.default_device() == mx.gpu
    def stored_weight(self, w, dtype):
        """a stored matrix handle as the linear that serves it, rows in `dtype`: its arrays on the device now, the file's bytes let go"""
        from kyojin_core.ext.mlx import foreign_linear as FL
        lin = FL.make_linear(FL.tensor_pack(w), out_dtype=dtype)
        mx.eval([a for a in vars(lin.dev).values() if isinstance(a, mx.array)])
        return lin
    def packed_linear(self, x, w, owner): return w(x)
    DRAFT_F32 = False           # block drafters: every row in the pack's dtype
    def draft_glu(self, g, u): return self.mx.sigmoid(g.astype(self.mx.float32)).astype(g.dtype) * g * u
    def top_any(self, x, k): return self.top_idx(x, k)                               # ties to the lowest index: a pick is a function of the scores
    def draft_attends(self) -> bool: return True
    def draft_attend_sessions(self, q, k, v, rings, anchors, window: int, ctx_window: int, causal: bool):
        from kyojin_core.ext.mlx import draft_attn as DA
        if not (DA.mx.default_device() == DA.mx.gpu and DA.takes(q, rings)):
            return None
        return DA.attend(q, k, v, rings, anchors, q.shape[-1] ** -0.5, window=window, ctx_window=ctx_window, causal=causal)
    def draft_attend(self, q, k, v, ck, cv, ok):
        mx = self.mx
        m = mx.where(ok, mx.array(0.0, dtype=q.dtype), mx.array(-3e4, dtype=q.dtype))
        o = mx.fast.scaled_dot_product_attention(q[None], mx.concatenate([ck, k.astype(ck.dtype)], axis=1)[None],
                                                 mx.concatenate([cv, v.astype(cv.dtype)], axis=1)[None], scale=q.shape[-1] ** -0.5, mask=m[None, None])
        return o.transpose(0, 2, 1, 3).reshape(q.shape[1], -1)
    def drop_from(self, p, c, empty): return self.mx.where(p >= c, self.mx.array(empty, dtype=p.dtype), p)
    def group_conv(self, x, base, dyn, gs, nb, side):
        from kyojin_core.ext.mlx.gpu_port_glue import LAUNCH
        from kyojin_core.graph import glue_ops as GO
        return GO.group_conv(LAUNCH, x, base, dyn, gs, nb, side)
    def ring_write(self, buf, slots, rows, axis):
        """buf with `rows` at the (distinct, wrapping) slots of `axis`, functional and traceable"""
        out = mx.array(buf)                                                # setitem rebinds in place: a new handle first
        out[(slice(None),) * axis + (slots,)] = rows.astype(buf.dtype)
        return out
    def load_file(self, path, device): return self.mx.load(path)
    def quantize(self, w): return self.mx.quantize(w, group_size=64, bits=8)
    def quantized_mm(self, x, q):
        w, sc, bi = q
        return self.mx.quantized_matmul(x.astype(sc.dtype), w, sc, bi, transpose=True, group_size=64, bits=8)
    def softplus(self, x): return self.mx.logaddexp(x, 0.0)
    def where(self, c, a, b): return self.mx.where(c, a, b)
    def clamp_min(self, x, v): return self.mx.maximum(x, v)
    def top_idx(self, x, k):
        """the k best of the last axis, best first, ties -> lowest index first. A long float row (a vocabulary: the drafter head's candidates) goes through
        the exact top-k kernel instead of sorting every key (15 x 202K rows 1.9 -> 1.3 ms, 120 rows 8.5 -> 1.3 ms; 1K..4K keys: a tie)"""
        mx = self.mx
        if x.shape[-1] < TOPK_KERNEL_MIN or not 0 < k <= x.shape[-1] or x.dtype not in (mx.float32, mx.float16, mx.bfloat16):
            return mx.argsort(-x, axis=-1)[..., :k]                                  # stable
        from kyojin_core.ext.mlx.idx_topk import topk_exact
        rows = x.reshape(-1, x.shape[-1])
        ix = topk_exact(rows, k)                                                     # by index; the stable sort of their scores puts them best first
        ix = mx.take_along_axis(ix, mx.argsort(-mx.take_along_axis(rows, ix, axis=-1), axis=-1), axis=-1)
        return ix.reshape(*x.shape[:-1], k)
    def cast_like(self, x, ref): return x.astype(ref.dtype)
    def silu(self, x): return x * self.mx.sigmoid(x)
    def sort(self, x, axis): return self.mx.sort(x, axis=axis)
    def repeat_heads(self, x, rep, axis): return self.mx.repeat(x, rep, axis=axis)
    def take_along(self, x, idx, axis=-1): return self.mx.take_along_axis(x, idx, axis=axis)       # idx broadcasts against x off `axis`
    def token_argmax(self, x):                                           # graph/token_guard; int32: mx.argmax is uint32
        am = self.mx.argmax(x, axis=-1)
        best = self.mx.take_along_axis(x, am[..., None], axis=-1)[..., 0]
        return self.mx.where(best > float("-inf"), am.astype(self.mx.int32), -1)
    def permute(self, x, *axes): return x.transpose(*axes)
    def relu(self, x): return self.mx.maximum(x, 0.0)
    def arange(self, a, b, device=None, dtype=None): return self.mx.arange(a, b, dtype=self.mx.int32 if dtype is None else dtype)
    def positions(self, pos, ref):
        """a short run is built from its host values: a block that asks for them back (graph/poshint) waits for no launch"""
        return self.mx.array(list(pos), dtype=self.mx.int32) if not self.is_tensor(pos) and len(pos) <= 64 else super().positions(pos, ref)

    def eye(self, n, ref): return self.mx.eye(n, dtype=ref.dtype)
    def addmm(self, base, a, b): return base + a @ b
    def layer_norm(self, x, w, bias, eps): return self.mx.fast.layer_norm(x, w, bias, eps)

    def gelu_tanh(self, x):
        import mlx.nn as nn
        return nn.gelu_approx(x)

    def fp8_round(self, x): return self.mx.from_fp8(self.mx.to_fp8(x), self.mx.float32)

    def fused(self, key, fn):
        """fn compiled once per key: the elementwise chains fuse (same fp32 ops, same order)"""
        f = self._fused.get(key)
        if f is None:
            f = self._fused[key] = self.mx.compile(fn)
        return f

    _fused: dict = {}
    def zeros(self, shape, dtype, ref=None): return self.mx.zeros(shape, getattr(self.mx, dtype) if isinstance(dtype, str) else dtype)
    def falses(self, shape, like): return self.mx.zeros(shape, dtype=self.mx.bool_)
    def put_along(self, x, idx, src, axis): return self.mx.put_along_axis(x, idx, src, axis=axis)

    def slice_update(self, a, b, start, axis):
        """b written into a at `start` (int or [1] array) along `axis`"""
        at = start if isinstance(start, self.mx.array) else self.mx.array([start], dtype=self.mx.int32)
        return self.mx.slice_update(a, b, at, (axis,))

    def pow2_ceil(self, x):
        mx = self.mx
        bits = x.astype(mx.float32).view(mx.int32)
        exp = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).astype(mx.int32)
        return ((exp + 127) << 23).view(mx.float32)

    def same(self, a, b) -> bool: return mx.array_equal(a, b)
    def is_tensor(self, x) -> bool: return isinstance(x, mx.array)
    def owns_data(self, x) -> bool: return True

    def empty(self, shape, dtype, ref=None): return self.zeros(shape, dtype, ref)
    def as_index(self, a, like):
        import numpy as np
        return mx.array(np.ascontiguousarray(a)).astype(like.dtype)
    project_out = staticmethod(make_project_out(
        key_fn=lambda _y: "gpu", convert_r=_host_directions, fused_fn=_metal_project,
        to_f32=lambda y: y.astype(mx.float32), cast_to=lambda z, dt: z.astype(dt)))

    def sync_device(self) -> None:
        mx.synchronize()
