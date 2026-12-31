# SPDX-License-Identifier: MIT
"""Native MLX side of the MLA-DSA attention block (catalog `attn_mla_dsa`). The composition is graph/mla_dsa.py; here: the MLX overrides of its
table (projections, norms, rotary, sinks), the Metal kernel routes that override its hooks, and the pooled batched decode.
100% pure MLX + kyojin_core native: ZERO mlx_vlm and ZERO kyojin_mlx dependencies."""
from __future__ import annotations

from collections import OrderedDict

import mlx.core as mx

from kyojin_core.backends.fmt_kind import is_exl3
from kyojin_core.engine.exl3_state import lru
from kyojin_core.graph import mla_dsa as MD
from kyojin_core.graph.block_select import key_blocks
from kyojin_core.graph.lazy_fold import _lazy_put
from kyojin_core.graph.mla_block import ROW_BLOCK, decode_index_ok, scan_rows
from kyojin_core.graph.mla_dsa_state import DsaState
from kyojin_core.kv.mla_dsa_plan import (
    build_idx_pool_table as _build_idx_pool_table,
    build_kv_pool_table as _build_kv_pool_table,
    lane_groups as _plan_lane_groups,
    rope_inv_freqs_np as _rope_inv_freqs_np,
)
from .mlx_act_fakequant import fake_quant_fp8_ue8m0
from .mlx_graph_ops import MlxOps
from .mlx_mla_dsa_cache import PROGRAM_ROWS, MlaDsaCache, MlxCacheOps  # noqa: F401

_SHARED = {"last": -1, "cache": None}

DSA_DECODE_INDEX = True                                                             # decode indexer on the dsa_decode score + select kernels (_run_indexer)


def _solo_rows(x: mx.array) -> bool:
    """inside mlx_exact_rows.scope() (the row-exact verify), a 2..8 row block runs its projections one row at a time: the T=1 GEMV bits. The fp8
    fake-quant after them turns a 1-ulp GEMV vs GEMM difference into whole fp8 steps (ds41: 1.3 % mean rel at the first attention block)"""
    from kyojin_core.backends import mlx_exact_rows as XR
    if not XR._DEPTH[0] or x.ndim < 2:
        return False
    n = x.size // x.shape[-1]
    return 2 <= n <= 8


def _by_row(x: mx.array, f) -> mx.array:
    """f applied to each row of x [.., D] on its own, the results back in x's leading shape"""
    sh = x.shape
    x2 = x.reshape(-1, sh[-1])
    y = mx.concatenate([f(x2[i:i + 1].reshape((1,) * (len(sh) - 1) + (sh[-1],))).reshape(1, -1) for i in range(x2.shape[0])], axis=0)
    return y.reshape(*sh[:-1], y.shape[-1])


def _apply_lin(x: mx.array, w) -> mx.array:
    if _solo_rows(x):
        return _by_row(x, lambda r: _apply_lin(r, w))
    if isinstance(w, mx.array):
        return x @ w.T
    return w(x)


def _apply_lin_fq8(x: mx.array, w) -> mx.array:
    """Apply fp8-ue8m0 fake-quant + linear, fusing fp8 directly into EXL3 rot/GEMV when supported."""
    if not isinstance(w, mx.array) and is_exl3(w):
        return _by_row(x, lambda r: w(r, fq8=True)) if _solo_rows(x) else w(x, fq8=True)
    sh = x.shape
    x2 = x if x.ndim == 2 else x.reshape(-1, sh[-1])
    y = _apply_lin(fake_quant_fp8_ue8m0(x2), w)
    return y if x.ndim == 2 else y.reshape(*sh[:-1], y.shape[-1])


# BACKEND-ONLY: fused mx.fast.rms_norm / rms_cast kernel; max abs diff vs block_math.rms_norm 3.9e-3 (fp16 randn [4096, 1536]; 0 for bf16), speedup 2.25x ([4096, 1536]; 1.05x at 1 row), M-series Mac
def _rms_norm(x: mx.array, w: mx.array, eps: float) -> mx.array:
    from kyojin_core.ext.mlx import rms_cast
    if rms_cast.usable(x, w):
        return rms_cast.rms_norm_cast(x, w, eps)
    y = mx.fast.rms_norm(x, w, eps)
    if x.size == x.shape[-1] and x.dtype == mx.float16 == w.dtype and mx.default_device() == mx.gpu:
        return _lazy_put(y, "norm", (x, w, float(eps), None))                     # one row: the product (or the ring writer) that reads it computes it
    return y if y.dtype == x.dtype else y.astype(x.dtype)


# BACKEND-ONLY: one complex64 product; graph/sparse_mla.rotate (two products and a sum per half) differs in the last bit (4.8e-7 fp32, 9.8e-4 fp16)
@mx.compile
def _apply_index_rotary(x: mx.array, cos: mx.array, sin: mx.array, rope_dim: int) -> mx.array:
    dtype = x.dtype
    passive = x[..., :-rope_dim]
    rot = x[..., -rope_dim:].astype(mx.float32).view(mx.complex64)
    freqs = mx.stack([cos, sin], axis=-1).reshape(*cos.shape[:-1], rope_dim).view(mx.complex64)
    out = (rot * freqs).view(mx.float32)
    return mx.concatenate([passive, out.astype(dtype)], axis=-1)


class _MlaDsaRoPE:
    """graph/ops._Shared.pair_rope on the vendor's fused rope (one launch)"""
    def __init__(self, dims: int, base: float, scaling_config: dict | None = None):
        self.dims = dims
        self.freq_scale = 1.0
        self._freqs = mx.array(_rope_inv_freqs_np(dims, base, scaling_config))
        self._cache = {}

    def _get_freqs(self, hd: int, inverse: bool = False) -> mx.array:
        key = (hd, inverse)
        freqs = self._cache.get(key)
        if freqs is None:
            f = -self._freqs if inverse else self._freqs
            nope = (hd - self.dims) // 2
            if nope > 0:
                f = mx.concatenate([mx.full((nope,), mx.inf), f])
            freqs = self._cache[key] = f
        return freqs

    def __call__(self, x: mx.array, offset: int = 0, inverse: bool = False) -> mx.array:
        hd = x.shape[-1]
        return mx.fast.rope(x, hd, traditional=True, base=None, scale=1.0, offset=offset, freqs=self._get_freqs(hd, inverse))


class MlxDsaOps(MD.DsaTable, MlxCacheOps):
    """the MLX table of graph/mla_dsa.py. Methods naming a module function look it up at call time (tests replace them)."""
    float16, float32, int32, bool_ = mx.float16, mx.float32, mx.int32, mx.bool_

    def lin(self, x, w): return _apply_lin(x, w)
    def lin_fq8(self, x, w): return _apply_lin_fq8(x, w)
    def rms(self, x, w, eps): return _rms_norm(x, w, eps)
    def fq4_keys(self, x): return self._fq4(x, 32, False, super().fq4_keys)
    def fq4_pool(self, x): return self._fq4(x, 16, True, super().fq4_pool)
    def fq4_keys_packed(self, x): return self._fq4_packed(x, 32, False, super().fq4_keys)
    def fq4_pool_packed(self, x): return self._fq4_packed(x, 16, True, super().fq4_pool)

    def _fq4(self, x, block: int, e4m3: bool, chain):
        return self._fq4_packed(x, block, e4m3, chain)[0]

    def _fq4_packed(self, x, block: int, e4m3: bool, chain):
        from kyojin_core.ext.mlx.fp4_blocks import fp4_rows
        y = fp4_rows(x, block, e4m3)
        return (chain(x), None) if y is None else (y[0], y[1:])

    def rotary(self, x, cos, sin, rope_dim): return _apply_index_rotary(x, cos, sin, rope_dim)
    def sdpa_sinks(self, q, k, v, mask, scale, sinks): return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)
    has_ced = True

    def write_row(self, buf, row, at):
        """one launch writing in place: the buffer is lent to the program as its only writer (MlaDsaCache.open_layer)"""
        if mx.default_device() != mx.gpu:
            return super().write_row(buf, row, at)
        out, _ = self.append_rows([row.astype(buf.dtype).reshape(1, -1)], [[buf]], [1], at.reshape(1), mx.zeros((1, 1)))
        return out[0][0]

    def exact_rows(self):
        from kyojin_core.backends import mlx_exact_rows as XR
        return XR._DEPTH[0]

    # -------------------------------------------------- one-launch attention of decode / verify rows (DsaLayer.step_inputs)
    def on_gpu(self): return mx.default_device() == mx.gpu

    @property
    def step_max_ids(self):
        from kyojin_core.ext.mlx import fuse_attn as fa
        return fa.KMAX if fa.ENABLED else 0

    def step_ok(self, q, ring, heads):
        from kyojin_core.ext.mlx import sparse_attn as DA
        return DA.usable(q, ring, heads)

    def step_attend(self, a, q_raw, kv, ring, pool, ids, pos: int):
        """-> (rows [T, H, D] after the inverse rope, the ring behind each of the T rows [T, W, D])"""
        from kyojin_core.ext.mlx import fuse_attn as fa
        T, rd, sinks = q_raw.shape[1], a.rope.dims, a.w["sinks"].astype(mx.float32)
        traced = isinstance(pos, mx.array)
        if T == 1:
            rt, it = _traced_rope(a.rope, pos, 1, (rd,)) if traced else fa.rope_tables(a.rope, pos)
            at = pos.reshape(1) if traced else fa.pos_array(pos)
            new = fa.kv_ring(kv, ring, rt, at, rd)
            return fa.attend(q_raw, new, pool, ids, sinks, rt, it, at, a.n_heads, rd, a.scale), new
        rt, it = _traced_rope(a.rope, pos, T, (T, rd)) if traced else fa.rope_range(a.rope, pos, T)   # one table per pass for all layers: stacking per-row tables was 2T copy launches a layer
        at = mx.arange(T, dtype=mx.int32) + pos if traced else fa.pos_range(pos, T)
        rings = fa.kv_apply(ring, fa.kv_proc(kv.squeeze(0), rt, rd), at)      # squeeze: an integer index is a gather launch on Metal
        return fa.attend_rows(q_raw.squeeze(0), rings, pool, ids.squeeze(0), sinks, rt, it, at, a.n_heads, rd, a.scale), rings

    # -------------------------------------------------- the rows of several sessions (graph/mla_dsa_rows)
    attend_sessions = 11                    # sparse_attn.SESS_MAX (Metal 31-buffer cap: 2 * 11 + 9 = 31)
    index_sessions = 9                      # idx_score.SESS_MAX (3 * 9 + 4 = 31 for packed keys)
    pool_rows_max = 262144                  # rows copied side by side for the pooled kernels (fp4 ~72 MB, dense ~256 MB)

    def index_pool(self, rows, lens):
        from kyojin_core.ext.mlx import idx_score as IS
        keys, n = [r.kit.index_k for r in rows], sum(lens)
        flat = lambda xs: mx.concatenate([x[:m] for x, m in zip(xs, lens)], axis=0)
        kw = dict(cand_pool=None if rows[0].cand is None else flat([r.cand.reshape(-1) for r in rows]))
        try:
            if hasattr(keys[0], "codes"):
                pool = flat([k.codes[0] for k in keys]), flat([k.scales[0] for k in keys])
                if pool[0].shape != (n, 64) or pool[1].shape != (n, 4):
                    return None
            else:
                pool = flat(keys)
            return IS.scores_pooled(mx.stack([r.kit.q for r in rows]), mx.stack([r.kit.weights for r in rows]), pool,
                                    mx.array(_build_idx_pool_table(lens), dtype=mx.int32), max(lens), **kw)
        except Exception:                               # pooled kernel unavailable: the per-session buffers
            return None

    def index_rows(self, rows):
        from kyojin_core.ext.mlx import idx_score as IS
        try:
            return IS.scores_sessions(mx.stack([r.kit.q for r in rows]), mx.stack([r.kit.weights for r in rows]), [_stored(r.kit.index_k, True) for r in rows],
                                      mx.array([r.n for r in rows], dtype=mx.int32), tuple(r.n for r in rows), None if rows[0].cand is None else [r.cand for r in rows])
        except Exception:
            if not hasattr(rows[0].kit.index_k, "codes"):
                raise                                   # only the packed kernel may be unavailable
            return None

    def index_select(self, a, sc, width, rows):
        from kyojin_core.ext.mlx import idx_topk as D
        lens, S = mx.array([r.n for r in rows], dtype=mx.int32), len(rows)
        masks = D.candidate_mask_sessions(sc, width, lens, S, a.cand_topk_blocks) if a.is_cand_src else None
        return D.select_sessions(sc, width, lens, S, a.idx_topk), masks

    def pool_lens(self, rows):
        ring, D = rows[0].ring, rows[0].ring.shape[-1]
        if D != 512 or any(r.ring.shape != ring.shape or r.ring.dtype != ring.dtype for r in rows):
            return None
        packed = [hasattr(r.pool, "codes") for r in rows]
        if ring.dtype == mx.float16 and all(packed) and all(getattr(r.pool, "block", 0) == 16 and getattr(r.pool, "e4m3", False) for r in rows):
            return [int(r.pool.n) for r in rows]
        return None if any(packed) or len({r.pool.dtype for r in rows}) != 1 else [r.pool.size // D for r in rows]

    def attend_pool(self, a, rows, q, kv, lens):
        from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as DA
        poss, D, rd = tuple(r.pos for r in rows), rows[0].ring.shape[-1], a.rope.dims
        rt, it, _ = _sess_tables(a.rope, poss)
        tbl = mx.array(_build_kv_pool_table(lens, poss), dtype=mx.int32)
        rings = fa.kv_ring_pooled(kv, mx.concatenate([r.ring for r in rows], axis=0), rt, tbl, rd)
        flat = lambda xs, d: mx.concatenate([x.reshape(-1, d)[:n] for x, n in zip(xs, lens)], axis=0)
        packed = hasattr(rows[0].pool, "codes")
        pool = flat([r.pool.codes for r in rows], D // 2) if packed else flat([r.pool for r in rows], D)
        out = DA.attend_pooled(q, rings, pool, mx.stack([r.ids.reshape(-1).astype(mx.int32) for r in rows]), a.w["sinks"].astype(mx.float32), rt, it, tbl,
                               a.n_heads, rd, a.scale, fa.tensor_unit_trunc(), pools=flat([r.pool.scales for r in rows], D // 16) if packed else None)
        return out, rings

    joins_rows = True

    def attend_rows(self, a, rows, q, kv, n: int = 1):
        from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as DA
        rt, it, at = _sess_tables(a.rope, tuple(r.pos for r in rows), n)
        if n == 1:
            rings = fa.kv_ring_sessions(kv, [r.ring for r in rows], rt, at, a.rope.dims)
        else:                                                               # n causal rows a session: the ring behind each of them
            rings = fa.kv_apply_sessions([r.ring for r in rows], fa.kv_proc(kv, rt, a.rope.dims), at, n)
        return DA.attend_sessions(q, rings, [r.pool for r in rows], [r.ids for r in rows], a.w["sinks"].astype(mx.float32), rt, it, at,
                                  a.n_heads, a.rope.dims, a.scale, fa.tensor_unit_trunc(), n), rings


_DSA = MlxDsaOps()


_trace_memo: dict = {}          # what the layers of one trace share: {key: (the traced position, held so its id stays its own, value)}


def _per_trace(key: tuple, pos, make):
    """make() once per trace for every layer that asks with the same traced position (the eager step builds these tables once a step too)"""
    hit = _trace_memo.get((*key, id(pos)))
    if hit is None:
        hit = _trace_memo[(*key, id(pos))] = (pos, make())
    return hit[1]


def _traced_rope(rope, pos, n: int, shape: tuple):
    """fuse_attn.rope_tables / rope_range at a traced first position: the same `mx.fast.rope` probe, its offset an array"""
    from kyojin_core.ext.mlx import fuse_attn as fa
    d = rope.dims

    def make():
        probe = mx.tile(mx.array([1.0, 0.0]), (n, d // 2)).reshape(1, 1, n, d)
        return tuple(mx.fast.rope(probe, d, traditional=True, base=None, scale=1.0, offset=pos, freqs=rope._get_freqs(d, inv)).reshape(shape)
                     for inv in (False, True))
    return _per_trace(("rope", fa.rope_key(rope), shape), pos, make)


class MlaDsaState(DsaState):
    """One layer's state. It takes part in compiled steps through the program protocol of engine/graph_decode_ops.program_round: program_begin
    lends the cache's arrays to the program in one dict, program_end puts the program's arrays back and moves `n` (the traced code does neither)."""
    cache_cls = MlaDsaCache
    _shared = _SHARED
    step_rows = PROGRAM_ROWS
    program_lanes = 1                   # most sessions of one program: N sessions compiled run the kernels one by one, the eager step joins them
    host_only = ("n", "cache", "attn", "prog", "_call")       # never baked into a program: the position and the arrays are its inputs
    prog = _call = None

    def program_ready(self, rows: int) -> bool:
        return 1 <= rows <= self.step_rows and self.cache.program_ready(self.layer, self.spec["mla_dsa"], self.n + rows, _DSA.step_max_ids)

    def program_begin(self, rows: int) -> dict:
        if self.prog is None:
            self.prog = {}
        self._call = (self.n, rows)
        _trace_memo.clear()
        self.cache.open_layer(self.layer, self.spec["mla_dsa"], self.n, rows, self.prog)
        return self.prog

    def program_end(self, ran: bool = True) -> None:
        if self._call is None:
            return
        (n, rows), self._call = self._call, None
        self.cache.close_layer(self.layer, self.spec["mla_dsa"], n, rows, self.prog, ran)
        if ran:
            self.n = n + rows
        _trace_memo.clear()
        self.prog.clear()                                   # no second reference to the buffers: eager appends stay in place


_sess_tab: OrderedDict = OrderedDict()


def _stored(keys, one: bool):
    """the scoring kernels' key operand: packed keys as (codes, scales), dense keys as they are"""
    if not hasattr(keys, "codes"):
        return keys
    return (keys.codes[0], keys.scales[0]) if one else (keys.codes, keys.scales)


class _DecodeRow(MD.ExactRows):
    """one decode row on the score + radix-select kernels: q [32, 128], weights [32], dense keys [n, 128] or packed keys. Same rounding points and tie rule as
    the exact form, head sum in 4 partial sums (a near tie can flip). DSA_DECODE_INDEX off: the exact form"""

    rows, mask_rows = 1, 0

    def __init__(self, *args):
        from kyojin_core.ext.mlx import idx_topk as D
        super().__init__(*args)
        self.ids_min_keys, self.nn = D.SEL_MULTI_MIN, mx.array([self.n], dtype=mx.int32)

    def can_wait(self, cache) -> bool:
        return self.layer.idx_topk <= self.n < self.ids_min_keys and self.q.dtype == mx.float16

    def scores(self, cand):
        from kyojin_core.ext.mlx import idx_score as IS
        return IS.score_rows(self.q, self.weights, _stored(self.index_k, True), lens=self.n, t_max=self.n, cand=None if cand is None else cand.reshape(-1))[0]

    def block_scores(self, width: int):
        from kyojin_core.ext.mlx import idx_score as IS

        def score(kept, t0):
            one = lambda keys: IS.score_rows(self.q, self.weights, keys, lens=self.n, t_max=self.n, blocks=kept[0])[None]
            try:
                return one(_stored(self.index_k, True))
            except Exception:                           # packed kernel unavailable: score the unpacked keys with the dense kernel
                if not hasattr(self.index_k, "codes"):
                    raise
                return one(self.index_k.dense()[0, :self.n])
        return score, 1

    def columns(self, sc, k: int):
        from kyojin_core.ext.mlx import idx_topk as D
        m = int(sc.shape[1])
        return D.select(sc[0], mx.array([m], dtype=mx.int32), m, k)[None]

    def top(self, sc):
        from kyojin_core.ext.mlx import idx_topk as D
        return D.select(sc, self.nn, self.n, self.k).reshape(1, 1, -1)

    def top_and_mask(self, sc):
        from kyojin_core.ext.mlx import idx_topk as D
        a = self.layer
        return self.top(sc), D.candidate_mask(sc, self.nn, self.n, a.cand_topk_blocks, a.cand_block_size).reshape(1, 1, self.n)

    def top_and_ids(self, sc):
        from kyojin_core.ext.mlx import idx_topk as D
        a = self.layer
        return self.top(sc), D.candidate_blocks(sc, self.nn, self.n, a.cand_topk_blocks, a.cand_block_size)[None]


class _VerifyRows(MD.ExactRows):
    """2..8 rows of one session in one launch per kernel"""
    in_blocks = None

    def scores(self, cand):
        from kyojin_core.ext.mlx import idx_score as IS
        T = self.q.shape[1]
        return IS.score_rows(self.q.reshape(T, 32, 128), self.weights.reshape(T, 32), _stored(self.index_k, False), lens=self.lens[:, 0].astype(mx.int32),
                             t_max=self.n, cand=None if cand is None else cand[0].reshape(T, self.n), sess=mx.zeros((T,), dtype=mx.int32))

    def top(self, sc):
        from kyojin_core.ext.mlx import idx_topk as D
        return D.topk_mt(sc, self.lens[:, 0].astype(mx.int32), self.k)[None].astype(mx.int32)

    def top_and_mask(self, sc):
        from kyojin_core.ext.mlx import idx_topk as D
        idxs, mask = D.select_fused(sc, self.lens[:, 0].astype(mx.int32), self.k, self.layer.cand_topk_blocks, self.layer.cand_block_size)
        return idxs[None].astype(mx.int32), mask[None]


class _PackedRows(MD.ExactRows):
    """any row count over packed keys: the scores read the codes, the selection is the exact one"""
    in_blocks = None

    def scores(self, cand):
        q, w, keys, nn = self.q, self.weights, self.index_k, self.index_k.n
        B, T = q.shape[:2]
        if not (B == 1 and self.layer._kernel_heads(q, w) and keys.codes.shape[0] == 1 and (cand is None or (cand.shape[-1] == nn and cand.size == T * nn))):
            return super().scores(cand)
        from kyojin_core.ext.mlx import idx_score as IS
        sc = IS.score_rows(q.reshape(T, 32, 128), w.reshape(T, 32), _stored(keys, False), lens=mx.full((T,), nn, dtype=mx.int32), t_max=nn,
                           cand=None if cand is None else cand.reshape(T, nn), sess=mx.zeros((T,), dtype=mx.int32)).reshape(1, T, nn)
        return mx.where(mx.arange(nn)[None, None, :] < self.lens[None], sc, -mx.inf)


def _sess_tables(rope, poss: tuple, n: int = 1):
    """(rt_all [S * n, rd], it_all [S * n, rd], pos int32 [S * n]) of the n rows from each session's position, for the sessions' kernels: built once
    per step (every layer of that rope reuses them), from the same tables the one-session path reads (fuse_attn.rope_tables / rope_range)."""
    from kyojin_core.ext.mlx import fuse_attn as fa

    def make():
        at = mx.array([p + j for p in poss for j in range(n)], dtype=mx.int32)
        if n == 1:
            return *(mx.stack(t) for t in zip(*(fa.rope_tables(rope, p) for p in poss))), at
        return *(mx.concatenate(t, axis=0) for t in zip(*(fa.rope_range(rope, p, n) for p in poss))), at

    return lru(_sess_tab, (fa.rope_key(rope), poss, n), make, 16)


_idx_dense_memo: list = []    # (codes_ref, scales_ref, n, gen, dense_fp16) active only inside prefill_cache_scope


def clear_dense_memo() -> None:
    """Drop transient memoized decoded index_k tables at chunk boundaries."""
    _idx_dense_memo.clear()


def _dense_index_k(index_k):
    from kyojin_core.kv import packed_slots as _PS
    gen = int(getattr(index_k, "gen", 0))
    if not hasattr(index_k, "codes") or not _PS.dense_memo_active() or gen <= 0:
        return _DSA.dense(index_k).astype(mx.float16)
    codes_ref, scales_ref, n = index_k.codes, index_k.scales, int(index_k.n)
    for e in _idx_dense_memo:
        if e[0] is codes_ref and e[1] is scales_ref and e[2] == n and e[3] == gen:
            return e[4]
    dense = _DSA.dense(index_k).astype(mx.float16)
    _idx_dense_memo[:] = [e for e in _idx_dense_memo if not (e[0] is codes_ref and e[1] is scales_ref)]
    _idx_dense_memo.append((codes_ref, scales_ref, n, gen, dense))
    del _idx_dense_memo[:-1]
    return dense


class _PromptRows(MD.ExactRows):
    """the rows of a prompt chunk on the fused prefill kernels, scored block by block. Past ~64K keys the cost of a chunk must not grow with the past
    (pf_flat): plain and source layers rank block maxima instead of a [T, n] score matrix, the source keeps block ids instead of a [T, n] mask"""

    def __init__(self, layer, q, index_k, weights, lens, n: int, start: int):
        super().__init__(layer, q, _dense_index_k(index_k), weights.astype(mx.float16), lens, n)
        self.at = (start, layer.compress_ratio)

    def scores(self, cand):
        """score(t0, rows) -> [rows, n]"""
        from kyojin_core.ext.mlx import pf_idx_scores as DI
        if self.layer.uses_cand and cand is None:
            raise RuntimeError("candidate consumer layer: the source layer left neither a candidate mask nor block ids for this chunk")
        score = lambda t0, r: DI.scores_range(self.q, self.index_k, self.weights, *self.at, t0, r)
        return score if cand is None else lambda t0, r: mx.where(cand[0, t0:t0 + r], score(t0, r), -mx.inf)

    def block_scores(self, width: int):
        from kyojin_core.ext.mlx import pf_flat as PF
        if self.layer.cand_block_size != PF.BS:
            return super().block_scores(width)
        kb = key_blocks(_DSA, self.index_k[0], PF.BS)
        return lambda kept, t0: PF.gathered_scores(self.q, self.index_k, kb, self.weights, kept, *self.at, t0), ROW_BLOCK

    def _scan(self, score, fn):
        return scan_rows(_DSA, score, self.q.shape[1], fn)

    def top(self, score):
        from kyojin_core.ext.mlx import pf_idx_scores as DI
        return self.seen(self._scan(score, lambda t0, sc: DI.topk_block(sc, self.k)))

    def top_and_mask(self, score):
        from kyojin_core.ext.mlx import idx_topk as IX, pf_flat as PF, pf_idx_scores as DI
        nb, bs = self.layer.cand_topk_blocks, self.layer.cand_block_size
        fused = PF.METAL_OPT and bs == PF.BS and (self.at[0] + 1) // self.at[1] >= self.layer.idx_topk

        def both(t0, sc):
            lens = self.lens[t0:t0 + sc.shape[0]]
            if fused:
                return IX.select_fused(sc, lens[:, 0].astype(mx.int32), self.k, nb, bs)
            return DI.topk_block(sc, self.k), MD.select_candidate_blocks(_DSA, sc[None], lens, nb, bs)[0]
        idxs, masks = self._scan(score, both)
        return self.seen(idxs), masks[None]

    def top_and_ids(self, score):
        idxs, mask = self.top_and_mask(score)
        return idxs, MD.candidate_ids(_DSA, mask[0], self.layer.cand_topk_blocks, self.layer.cand_block_size)

    def select(self, score):
        from kyojin_core.ext.mlx import pf_flat as PF
        a = self.layer
        nb = a.cand_topk_blocks if a.is_cand_src else 0
        if a.cand_block_size == PF.BS and not a.uses_cand and PF.bmax_ok(self.q, self.index_k, self.weights, a.idx_topk, *self.at, nb):
            idxs, ids = PF.block_topk(self.q, self.index_k, self.weights, *self.at, self.k, nb)
            return self.seen(idxs), None, ids
        return super().select(score)


class _MlaDsaAttn(MD.DsaLayer):
    """one layer on Metal: every hook tries its fused kernel and falls back to the composition of DsaLayer"""
    o = _DSA

    def __init__(self, cfg: dict, layer_idx: int, weights: dict):
        super().__init__(_DSA, cfg, layer_idx, weights)

    def _kernel_heads(self, *xs) -> bool:
        """the shape and dtype the 32 x 128 fp16 indexer kernels take"""
        return self.idx_head_dim == 128 and self.idx_n_heads == 32 and all(x.dtype == mx.float16 for x in xs) and mx.default_device() == mx.gpu

    def _prompt_rows(self, batch: int, seqlen: int) -> bool:
        return batch == 1 and seqlen >= 32 and self._kernel_heads()

    def _rope_index_query(self, q, start_pos: int, seqlen: int):
        if self._prompt_rows(q.shape[0], seqlen) or q.shape[0] == 1 and seqlen == 1 and self._kernel_heads(q):
            from kyojin_core.ext.mlx import pf_idx_scores as DI
            end = start_pos + seqlen
            cos, sin = self.o.index_cos_sin(end, self.rope_dim, self.compress_theta, self.yarn)
            return DI.fq4_rot(q.astype(mx.float16), cos[start_pos:end], sin[start_pos:end], self.rope_dim)      # one kernel for rotary + FP4 round trip
        return super()._rope_index_query(q, start_pos, seqlen)

    def _row_kit(self, q, index_k, weights, start_pos: int, seqlen: int, cache):
        batch, n = q.shape[0], (start_pos + seqlen) // self.compress_ratio
        if self._prompt_rows(batch, seqlen):
            return _PromptRows(self, q, index_k, weights, self._lens(start_pos, seqlen), n, start_pos)
        if seqlen == 1 and weights.dtype != q.dtype and index_k.dtype == q.dtype:
            weights = weights.astype(q.dtype)   # the decode kernels take the head weights in the query dtype (the prefill chain casts them the same way)
        packed = hasattr(index_k, "codes")
        half = q.dtype in (mx.float16, mx.bfloat16) and q.dtype == weights.dtype == index_k.dtype
        if decode_index_ok(batch, seqlen, DSA_DECODE_INDEX, self.idx_n_heads, self.idx_head_dim, n, half, mx.default_device() == mx.gpu,
                           self.is_cand_src and seqlen == 1, self.cand_block_size):
            if seqlen == 1:
                return _DecodeRow(self, q.reshape(32, 128), index_k if packed else cache.index_k[0, :n], weights.reshape(32), n, n)
            return _VerifyRows(self, q, index_k if packed else cache.index_k[:1, :n], weights, self._lens(start_pos, seqlen), n)
        return (_PackedRows if packed else MD.ExactRows)(self, q, index_k, weights, self._lens(start_pos, seqlen), n)

    def _index_query_traced(self, q, start_pos, seqlen: int, cap: int):
        if not (q.shape[0] == 1 and seqlen == 1 and self._kernel_heads(q)):
            return super()._index_query_traced(q, start_pos, seqlen, cap)
        from kyojin_core.ext.mlx import pf_idx_scores as DI
        def make():
            cos, sin = self.o.index_cos_sin(cap * self.compress_ratio, self.rope_dim, self.compress_theta, self.yarn)
            rows = self._span(start_pos, 0, seqlen)
            return cos[rows], sin[rows]
        cos, sin = _per_trace(("index", self.rope_dim, self.compress_theta, self.yarn, seqlen), start_pos, make)
        return DI.fq4_rot(q.astype(mx.float16), cos, sin, self.rope_dim)

    def _row_kit_traced(self, q, index_k, weights, start_pos, seqlen: int):
        """the kit `_row_kit` takes for these rows, over the whole key capacity"""
        if seqlen == 1 and weights.dtype != q.dtype and index_k.dtype == q.dtype:
            weights = weights.astype(q.dtype)
        half = q.dtype in (mx.float16, mx.bfloat16) and q.dtype == weights.dtype == index_k.dtype
        kit = MD.ExactRows
        if half and self._kernel_heads() and mx.default_device() == mx.gpu:
            kit = _VerifyRows                      # one row too: the one-row score kernel is not exact with fewer visible keys than it is given
        return kit(self, q, index_k, weights, self._lens(start_pos, seqlen), index_k.shape[1])

    def _fast_q(self, qr, start_pos: int):
        if qr.shape[0] != 1 or qr.shape[1] < 64 or mx.default_device() != mx.gpu:
            return None
        from kyojin_core.ext.mlx import pf_glue as PG
        if PG.wq_b_ok(self.w["q_b"], qr, self.n_heads, self.head_dim):
            return PG.wq_b_rope(self.w["q_b"], qr, self.rope, start_pos, self.n_heads, self.head_dim)   # dense decode + fp16 matmul + finalize/rope in one pass
        return None

    def _q_rope(self, q_raw, start_pos: int, batch: int, seqlen: int):
        if batch == 1 and seqlen >= 64 and mx.default_device() == mx.gpu:
            from kyojin_core.ext.mlx import pf_glue as PG
            if PG.supported(q_raw, self.head_dim, self.rope_dim) and q_raw.shape == (1, seqlen, self.n_heads * self.head_dim):
                return PG.q_rope(q_raw, self.rope, start_pos, self.n_heads, self.head_dim)    # wq_b out -> rope tail -> [H, T, D] in one pass
        return super()._q_rope(q_raw, start_pos, batch, seqlen)

    def _attend(self, q, window_kv, pool, idxs, start_pos: int, cache, defer_out: bool):
        batch, seqlen = q.shape[0], q.shape[2]
        if batch == 1 and seqlen >= 64 and mx.default_device() == mx.gpu:          # kyojin-mac attn_prefill._attention prompt path
            from kyojin_core.ext.mlx import attn_prefill as ap
            from kyojin_core.ext.mlx import pf_glue as PG
            pieces = (not defer_out) and PG.wo_a_ok(self.w["o_a"], q)             # the attention output goes to wo_a per launch group, read in place
            out = None
            if self.compress_ratio:
                if pool.shape[1] and ap.supported(q, window_kv, pool) and idxs.ndim == 3 and idxs.shape[1] == seqlen and window_kv.shape[1] >= seqlen:
                    out = ap.sparse_attention(q, window_kv, pool, idxs, self.scale, self.w["sinks"], self.window_size, chunks=pieces)
            elif ap.supported(q, window_kv, window_kv) and window_kv.shape[1] >= seqlen:
                # window-only layer: the sparse kernel with an empty pool (window band + sinks) instead of a dense masked SDPA over every row
                out = ap.sparse_attention(q, window_kv, window_kv[:, :1], mx.zeros((1, seqlen, 0), dtype=mx.int32), self.scale, self.w["sinks"],
                                          self.window_size, chunks=pieces)
            if out is not None:
                return out
        return super()._attend(q, window_kv, pool, idxs, start_pos, cache, defer_out)

    def _finish(self, out, start_pos: int, batch: int, seqlen: int, defer_out: bool):
        if mx.default_device() == mx.gpu and batch == 1 and seqlen >= 16:
            from kyojin_core.ext.mlx import pf_glue as PG
            if isinstance(out, list) or (not defer_out and PG.wo_a_ok(self.w["o_a"], out)):
                return _apply_lin(PG.wo_a_prompt(self.w["o_a"], out, self.rope, start_pos), self.w["o_b"])
            if seqlen >= 64 and PG.supported(out, self.head_dim, self.rope_dim):
                return self.emit(PG.o_rope_inv(out, self.rope, start_pos, self.o_groups), defer_out)     # inverse rope + regroup transpose in one pass
        return super()._finish(out, start_pos, batch, seqlen, defer_out)


class MlxAttnMlaDsa(MD.DsaBlock):
    """graph/mla_dsa.DsaBlock on MLX"""
    dsa_ops = _DSA
    dsa_layer = staticmethod(lambda o, cfg, layer_idx, weights: _MlaDsaAttn(cfg, layer_idx, weights))
    join_min = 5                     # ds41 8K, one group of 4: 41.2 ms per step row by row, 42.6 ms joined (the group-wide indexer barrier costs more
    #                                  than the launches it saves)

    def _batch_ok(self, states, x, rows: int) -> bool:
        a = states[0].attn
        return _DSA.on_gpu() and (rows > 1 or bool(_DSA.step_max_ids and a.compress_ratio) and a.head_dim == 512
                                  and all((st.n + 1) // st.attn.compress_ratio > 0 for st in states))

    def _groups(self, n: int) -> list:
        from kyojin_core.ext.mlx import kernels as KN
        return _plan_lane_groups(n, KN.fuse_rows())


BLOCKS = {"attn_mla_dsa": "Native MLX MLA-DSA attention (window ring + compressed pool + two-level indexer + grouped o_a/o_b)"}
