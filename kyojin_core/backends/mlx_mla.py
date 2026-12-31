"""MLX `attn_mla_absorbed` in the CATALOG layout (graph builders: q | kva | pos [| allow] + n_head / kv_lora / rope_dim / window, weights k_b v_b sinks?,
state kv). Same op order as kyojin_mlx.foreign_skeleton_mla.MlaAttention.attend (fp32 scores, q_pe . k_pe added, fp32 softmax with the sink column);
the rope of q_pe / k_pe (consecutive pairs = llama.cpp NORM) is done at the token positions because the graph carries no per-head rope node
(the absorbed form of attn_mla). State: MlaKV (latent + roped key rows). The C3 kernel layout (qa, q_pe, buf, off, ...) stays on the same method name: the
catalog call is told apart by the n_head keyword. Composition and state: graph/mla_forward.py, graph/mla_state.py; here the MLX / Metal primitives."""
from __future__ import annotations

from contextlib import suppress
from functools import partial

import mlx.core as mx

from kyojin_core.backends.common import make_state_factory
from kyojin_core.backends.mlx_graph_ops import MlxOps
from kyojin_core.graph import mla_forward as F, mla_state as ST
from kyojin_core.graph.mla_ops import fit_cols, gather_dec_ok, round_up  # noqa: F401
from kyojin_core.graph.mla_state import CAP_MIN, FixedConvState, FixedRecState, cap_bucket, rewind_mla  # noqa: F401
from kyojin_core.graph.ops import get_ops


class Q8Mat:
    """A GGUF Q8_0 weight [..., O, K] (blocks of 32 along K: one fp16 d + 32 int8 i, w = d * i) kept 8-bit as MLX affine quantization, group 32 along K:
    q = i + 128 (uint8 packed 4 per uint32), scale = d, bias = -128 d, scales / biases fp32 (fp16 biases would not hold -128 d exactly). dequant() is the exact
    fp32 tensor the dense binder made (d * i, both exact in fp32). Read as the MLA absorb weights k_b [H, R, nope] / v_b [H, vd, R]: the products contract
    their last axis (the Q8_0 block axis), so x @ w^T is one batched quantized_matmul(transpose=True) over 1/4 of the fp32 bytes. Other readers (prefill
    paths) take the array methods below: the exact fp32 dequant, lazy (never built on a decode step that does not read it)."""
    __slots__ = ("wq", "scales", "biases", "shape")
    dtype = mx.float32                                    # the dense binder's dtype: the products and every reader see fp32 as before

    def __init__(self, wq, scales, biases, shape):
        self.wq, self.scales, self.biases, self.shape = wq, scales, biases, tuple(int(x) for x in shape)

    @classmethod
    def from_q8_0(cls, raw, shape):
        """raw uint8 [rows, K / 32 * 34] (GGUF Q8_0 rows: per block fp16 d, then 32 int8) -> Q8Mat of `shape` [..., K]"""
        import numpy as np
        K = int(shape[-1])
        b = np.ascontiguousarray(raw).reshape(-1, K // 32, 34)
        d = np.ascontiguousarray(b[:, :, :2]).view(np.float16)[..., 0].astype(np.float32)
        q = (b[:, :, 2:].view(np.int8).astype(np.int16) + 128).astype(np.uint8)
        lead = tuple(int(x) for x in shape[:-1])
        wq = np.ascontiguousarray(q.reshape(-1, K)).view("<u4").reshape(*lead, K // 4)
        sc = d.reshape(*lead, K // 32)
        return cls(mx.array(wq), mx.array(sc), mx.array(sc * np.float32(-128.0)), shape)

    ndim = property(lambda s: len(s.shape))
    nbytes = property(lambda s: s.wq.nbytes + s.scales.nbytes + s.biases.nbytes)

    def arrays(self): return (self.wq, self.scales, self.biases)
    def dequant(self): return mx.dequantize(self.wq, self.scales, self.biases, group_size=32, bits=8)
    def astype(self, dt): return self.dequant().astype(dt)
    def swapaxes(self, a, b): return self.dequant().swapaxes(a, b)

    def matmul_t(self, x):
        """x [..., K] @ w^T -> [..., O] fp32 (x read as fp32, as the dense fp32 weights read it)"""
        return mx.quantized_matmul(x.astype(mx.float32), self.wq, self.scales, self.biases, transpose=True, group_size=32, bits=8)


def _absorb(x, w):
    """an MLA absorb product x @ w^T over w's last axis (qa = q_nope @ k_b^T, o = o_lat @ v_b^T) in w's dtype; a Q8Mat w: batched quantized_matmul"""
    if isinstance(w, Q8Mat):
        return w.matmul_t(x)
    return x.astype(w.dtype) @ w.swapaxes(-1, -2)


def _absorb16(x, w):
    """the same product of prompt rows as an fp16 GEMM (fp32 accumulate) over w's fp16 copy (a Q8Mat: its exact dequant), when _f16_absorb allows it: a Q8_0 k_b / v_b
    read by 8K rows ran an fp32 quantized_matmul (glm NoPE DSA layer 17.7 -> 5.0 ms for both products at 8K rows, rel err 3e-4 -> 8e-4 vs exact fp32)"""
    return x.astype(mx.float16) @ w.astype(mx.float16).swapaxes(-1, -2)


def _f16_absorb(k_b, v_b) -> bool:
    """absorb products of the kernel path as fp16 GEMMs (fp32 accumulate): the fp32 result is rounded to fp16 anyway. fp32 / fp16 weights only (bf16 range != fp16)."""
    return k_b is not None and v_b is not None and k_b.dtype in (mx.float32, mx.float16) and v_b.dtype in (mx.float32, mx.float16)


def _tile_eval(x):
    """eager prefill: evaluate each query tile as it is built so its fp32 scores / probabilities are freed before the next tile (the lazy graph kept every tile's [1, H, tile, S] alive:
    32K cache x 2K rows = 25 GiB, 128K x 8K = ~100 GiB, and ran 1.9x slower). Not allowed inside mx.compile (a traced call keeps the lazy graph)."""
    with suppress(ValueError):                           # raised inside a compile / vmap transformation
        mx.eval(x)


def _dsa_pf_ok(qa, lat, rope_dim, sinks, window) -> bool:
    """Eager prompt rows of a NoPE absorbed MLA (rope_dim 0, a latent width sparse_attn.takes, no sink, no window) on the GPU take
    the fused flash kernel dsa_latent_flash (V1 GLM-5.3 prefill, flag glm_dsa_pf) over per-row key lists instead of the [H, tile, S] fp32 score matrices."""
    if rope_dim or sinks is not None or window or mx.default_device() != mx.gpu:
        return False
    from kyojin_core.ext.mlx import sparse_attn as GD
    return GD.ENABLED and qa.shape[1] % 32 == 0 and GD.takes(qa.shape[-1]) and lat.shape[-1] == qa.shape[-1]


class _FlashLists(F.ListKernel):
    """the fused flash kernel over key lists (sparse_attn.latent_attention)"""
    pad = 32

    def place(self, rows, cnt, n, W):
        from kyojin_core.ext.mlx import vis_ids as VI
        return VI.ids_from_vis(rows, W)[0] if VI.supported(rows) else super().place(rows, cnt, n, W)

    def attend(self, q, pool, ids, cnt, scale, R, sinks):
        from kyojin_core.ext.mlx import sparse_attn as SA
        return SA.latent_attention(q[None], pool[None, None], ids[None], scale)[0]


DECOMP_MAX = 262144
HEADS_MIN = 512      # rows from which window rows decompress their keys per head (64 heads, window 512 | 2048: 256 rows x0.82 | x0.74, 512 x1.09 | x1.09, 2048 x1.27 | x1.49)


def _decomp_on(S: int) -> bool:
    """Full causal prompt rows take the non-absorbed form (mla_forward.heads_prefill) instead of the absorbed SDPA over [latent | k_pe].
    DECOMP_MAX caps the key count S: the decompressed K / V hold 2 * H * S * head_dim values per layer (ERNIE 5.5 at S = 262144: ~17 GB fp16 transient), longer contexts keep the absorbed SDPA."""
    return S <= DECOMP_MAX


class _MlaOps(MlxOps):
    """The MLX table of graph/mla_forward.py and graph/mla_state.py. Methods naming a module function look it up at call time (tests replace them)."""

    def zeros(self, shape, dtype, ref=None): return mx.zeros(shape, dtype=dtype)
    def broadcast(self, x, shape): return mx.broadcast_to(x, shape)

    def rope_at(self, x, dims, traditional, base, offset):
        return mx.fast.rope(x, dims, traditional=traditional, base=base, scale=1.0, offset=offset)

    def sdpa_sinks(self, q, k, v, mask, scale, sinks):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask, sinks=sinks)

    def gpu(self): return mx.default_device() == mx.gpu

    def absorb(self, x, w): return _absorb(x, w)
    def absorb16(self, x, w): return _absorb16(x, w)
    def f16_absorb(self, k_b, v_b): return _f16_absorb(k_b, v_b)
    def tile_eval(self, x): _tile_eval(x)
    def select_ok(self, kind, s, sinks, window): return s.fixed and _dsa_pf_ok(s.qa, s.lat[None, None], s.P, sinks, window)

    def list_kernel(self, s, sinks): return _FlashLists(self)
    short_rows = 8                     # rows of a decode / verify step (the step kernels); more = eager prompt rows

    # full causal prompt rows, K / V decompressed per head: one fused causal SDPA (it joins the sink). "causal" is aligned bottom-right by MLX (query i
    # of T sees keys <= S - T + i): tests/mlx/test_mlx_mla_decomp.py
    def heads_ok(self, s): return s.S >= s.T and _decomp_on(s.S)
    def heads_dtype(self, s): return s.lat.dtype
    def heads_query(self, s, dt): return mx.concatenate([s.q_nope.astype(dt), s.q_pe.astype(dt)], -1) if s.P else s.q_nope.astype(dt)
    def heads_weight(self, w, dt): return w.astype(dt)
    def heads_up(self, lat, w): return lat[None] @ w                                  # [H, S, d]

    def heads_window(self, s, window):
        from .mlx_dense_ops import _window_arg
        return self.gpu() and _window_arg() and s.v_b is not None and s.S >= s.T >= HEADS_MIN

    def heads_attend(self, q, k, kpe, v, n0, b0, sinks, scale, window=0):
        if kpe.shape[-1]:
            k = mx.concatenate([k, mx.broadcast_to(kpe[None], (k.shape[0], *kpe.shape))], -1)
        more = {"window_size": window} if window else {}
        y = mx.fast.scaled_dot_product_attention(q, k[None], v[None], scale=scale, mask="causal", sinks=None if sinks is None else sinks.astype(k.dtype), **more)
        return y[0].swapaxes(0, 1), None

    def latent_rows(self, kind, s, sel, sinks, window, short):
        if short:
            return F.latent_step(self, s, kind, sel, sinks, window)
        return _sdpa_prefill(s.qa, s.q_pe, s.lat, s.kpe, s.S - s.T, sinks, s.scale) if kind == "full" and s.S >= s.T else None

    def decode_vec(self, qa, q_pe, kv, off, mode, mask, sinks, scale, window):
        from kyojin_core.ext.mlx import mla_decode_vec as _mv
        return _mv.attend(qa, q_pe, kv, off, mode, mask, sinks, scale, window)

    def latent_takes(self, kv_lora, rope_dim):
        """widths the step kernels run: the vector kernel's (it serves every selection kind); the matrix-unit one checks its own on top"""
        from kyojin_core.ext.mlx import mla_decode_vec as _mv
        return _mv.takes(kv_lora, rope_dim)

    def decode_kernel(self, kind, qa, q_pe, kv, off, sel, sinks, scale, window):
        return self.decode_vec(qa, q_pe, kv, off, {"mask": 1, "ids": 2}.get(kind, 0), sel, sinks, scale, window)

    def dense_tile(self, T, H, K): return 64 if (T > 64 and K > 1024) else T

    def decode_nax(self, qa, q_pe, kv, off, sinks, scale, window, n):
        """None = the matrix-unit kernel does not take these shapes / this key count"""
        from kyojin_core.ext.mlx import mla_dec_nax as _mn
        if _mn.supported(qa, q_pe, kv) and n >= _mn.MIN_C:
            return _mn.attend(qa, q_pe, kv, off, sinks, scale, window)
        return None

    def window_ids(self, T, n, window):
        """windowed layers: each row's window slots as its key list; None = kernel off"""
        from kyojin_core.ext.mlx import mla_flash_pf as _F
        return _F.window_ids(T, n, window) if self.gpu() else None

    def flash_pf(self, qa, q_pe, rows, ids, scale, sinks):
        from kyojin_core.ext.mlx import mla_flash_pf as _F
        if self.gpu() and _F.supported(qa, q_pe, rows, ids, sinks):
            return _F.attend(qa, q_pe, rows, ids, scale, sinks)
        return None

    def flash_ref(self, *a):
        from kyojin_core.ext.mlx import mla_flash_pf
        return mla_flash_pf.reference(*a)


class _Rows:
    """the absorbed query [1, H, N * T, R] of all sessions; [a:b] = the rows of one"""

    def __init__(self, qa): self.qa = qa
    def __getitem__(self, at): return self.qa[:, :, at]


class _SessionOps(_MlaOps):
    """the table of one session of mla_sessions: its absorbed query is given, its step launch is handed back (mla_forward.StepAsk)"""

    def __init__(self, qlat, k_b):
        super().__init__()
        self.qlat, self.k_b = qlat, k_b

    def absorb(self, x, w): return self.qlat if w is self.k_b else super().absorb(x, w)

    def decode_kernel(self, kind, *a):
        return F.StepAsk(super().decode_kernel, kind, *a)

    def decode_nax(self, qa, q_pe, kv, off, sinks, scale, window, n):
        from kyojin_core.ext.mlx import mla_dec_nax as _mn
        if not (_mn.supported(qa, q_pe, kv) and n >= _mn.MIN_C):
            return None
        return F.StepAsk(lambda kind, qa, q_pe, kv, at, sel, *a: _mn.attend(qa, q_pe, kv, at, *a), "nax", qa, q_pe, kv, off, None, sinks, scale, window)


class _SessionsOps(_MlaOps):
    """the table of mla_sessions: q_nope / q_pe [1, H, N * T, .] and positions [N * T] of all sessions' rows"""

    def __init__(self, q_pe, pos, k_b, v_b, T):
        super().__init__()
        self.q_pe, self.pos, self.k_b, self.v_b, self.T = q_pe, pos, k_b, v_b, T

    def absorb(self, x, w=None): return super().absorb(x, self.v_b if w is None else w)

    def absorb_q(self, q_nope):
        self.whole = _Rows(self.absorb(q_nope, self.k_b))
        return self.whole

    def join_latents(self, parts):
        """the sessions' step launches as one over all their key buffers; rows another route already computed, or launches that differ, one by one"""
        from kyojin_core.ext.mlx import mla_dec_nax as _mn, mla_decode_vec as _mv
        T, asks = self.T, all(isinstance(p, F.StepAsk) for p in parts)
        if not asks or len(parts) * T != self.pos.shape[0] or len({p.key() for p in parts}) != 1:
            return mx.concatenate([p.run() if isinstance(p, F.StepAsk) else p for p in parts], 2)
        a, out = parts[0], []
        qa, q_pe = self.whole.qa.astype(a.qa.dtype), self.q_pe.astype(a.q_pe.dtype)
        for i in range(0, len(parts), _mv.MS_SLOTS):
            some = parts[i:i + _mv.MS_SLOTS]
            at = slice(i * T, (i + len(some)) * T)
            one = (qa[:, :, at], q_pe[:, :, at], [p.kv for p in some], self.pos[at])
            if a.kind == "nax":
                out.append(_mn.attend_sessions(*one, a.sinks, a.scale, a.window))
                continue
            sel = None
            if a.kind == "mask":
                C = max(p.kv.shape[2] for p in some)
                sel = mx.concatenate([fit_cols(self, p.sel.reshape(T, -1), C) for p in some])
            elif a.kind == "ids":
                sel = mx.concatenate([p.sel.reshape(T, -1) for p in some])
            out.append(_mv.attend_sessions(*one, {"mask": 1, "ids": 2}.get(a.kind, 0), sel, a.sinks, a.scale, a.window))
        return out[0] if len(out) == 1 else mx.concatenate(out, 2)


def mla_batch(be, q, kva, pos, allow, *, states, T, n_head, kv_lora, rope_dim, window, rope_base, masked, k_b, v_b, sinks):
    """a decode / verify step of len(states) sessions x T rows: mla_sessions with the ropes and both absorb products once over all rows.
    states: stores graph/mla_state.shared_offsets takes"""
    N = len(states)
    q_nope, q_pe, _ = F._split_q(_O, q, n_head, rope_dim)
    held = ST.shared_offsets(states)
    if held is None:                                      # fixed stores write at pos, growing ones behind the rows they hold
        at = pos.astype(mx.int32)
        off = at.reshape(N, T)[:, 0]
    else:
        at = mx.array([n + i for n in held for i in range(T)], dtype=mx.int32)
        off = mx.array(held, dtype=mx.int32)
    if rope_dim:                                          # every session at its own offset, the key rows stay one array
        kpe = kva[:, kv_lora:kv_lora + rope_dim].reshape(N, 1, T, rope_dim)
        kva = mx.concatenate([kva[:, :kv_lora], _O.rope_at(kpe, rope_dim, True, rope_base, off).reshape(N * T, rope_dim)], -1)

    def one(q, kva, pos, allow, *, state, qlat):
        return F.mla_graph(_SessionOps(qlat, k_b), q, kva, pos, allow, n_head=n_head, kv_lora=kv_lora, rope_dim=rope_dim, window=window, rope_base=rope_base,
                           masked=masked, k_b=k_b, v_b=v_b, sinks=sinks, state=state, rope_q=False, rope_k=False)
    return F.mla_sessions(_SessionsOps(q_pe, at, k_b, v_b, T), be, one, q_nope, (q, kva, pos.astype(mx.int32), allow), states, T)


_O = _MlaOps()
_sdpa_prefill = partial(F.sdpa_prefill, _O)


class MlaKV(ST.MlaKV):
    ops = _O
    gqa_write = ST.gqa_write


class FixedMlaKV(ST.FixedMlaKV):
    ops = _O


class FixedBiasSinkKV(ST.FixedBiasSinkKV):
    ops = _O


def _tq_state(spec, cap=None):
    """KYOJIN_TQ on and the kv spec eligible (backends/mlx_tq_kv: shapes only): a FixedTqKV (fixed buffers, mx.compile-safe) under new_state_fixed when the
    window allows it, else a growing TqGqaKV; None = not TurboQuant"""
    from kyojin_core.backends import mlx_tq_kv
    cfg = mlx_tq_kv.tq_config()
    if not mlx_tq_kv.eligible(spec, cfg):
        return None
    if cap is not None and mlx_tq_kv.fixed_ok(spec, cfg):
        return mlx_tq_kv.FixedTqKV(cap, spec, cfg)
    return mlx_tq_kv.TqGqaKV(spec, cfg)


def _new_mlx_state(slot, spec, cap=None):
    """the state object of a graph slot: growing, or with fixed buffers of `cap` rows (compiled decode) for the kinds that have them"""
    k, fixed = spec.get("kind"), cap is not None
    if k == "kv":
        if (tq := _tq_state(spec, cap)) is not None:
            return tq
        if spec.get("bias_sink"):
            return FixedBiasSinkKV(cap, spec) if fixed else {}   # {}: filled by its block, as swa_pool and the token history below
        if "mla_dsa" in spec:
            from .mlx_mla_dsa import MlaDsaState
            return MlaDsaState(spec)
        return FixedMlaKV(cap, spec) if fixed else MlaKV(spec)
    if k == "idx":
        from .mlx_dsa_indexer import IdxState
        return IdxState(cap, spec)
    if k == "kpool":
        from .mlx_sparse_mla import FixedKpoolLn, KpoolState
        return FixedKpoolLn(cap, spec) if fixed and spec.get("form") == "ln" else KpoolState(spec)
    if k == "ngram" and "engram" in spec:
        from .mlx_engram import QkEngramState
        return QkEngramState(spec)
    if k in ("swa_pool", "ngram"):
        return {}
    if k == "recurrent":
        from .mlx_gqa_gdn import RecState
        return FixedRecState(spec) if fixed else RecState(spec)
    if k not in ("conv", "ple", "qsa"):
        return None
    if not fixed:
        return {"spec": dict(spec)}                              # token / conv tails, pooled key rows + tail
    if k == "conv":
        return FixedConvState(spec)
    from .mlx_hc_qsa_ple import FixedPleState, FixedQsaState
    return FixedPleState(spec) if k == "ple" else FixedQsaState(cap, spec)


new_state = make_state_factory(_new_mlx_state)


def new_state_fixed(cap):
    """new_state with fixed-shape buffers; pass to Executor / the stepper for compiled decode"""
    return partial(_new_mlx_state, cap=cap)


mla_graph = partial(F.mla_graph, _O)       # the catalog `attn_mla_absorbed` block
