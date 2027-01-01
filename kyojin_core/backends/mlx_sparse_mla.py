"""MLX blocks of the sparse-index MLA family: rope_heads (q pre-roped per head, mrope sections), attn_mla (catalog absorbed MLA, key roped
inside, optional allow mask) and the launches of the k-pool indexer (graph/kpool_block). State objects: KpoolState, FixedKpoolLn."""
from __future__ import annotations

import numpy as np
from kyojin_core.graph import kpool_plan as _plan
from kyojin_core.graph import mla_state as _ST
from kyojin_core.graph import sparse_mla as _SM
from kyojin_core.graph.kpool_block import KpoolIndexerBlocks
from kyojin_core.graph.latent_mixer import LatentMixerBlocks
from kyojin_core.graph.mla_ops import gather_dec_ok
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import held


class FixedKpoolLn(_ST.RingBlocks):
    """the NoPE k-pool indexer state of compiled decode"""
    ops = get_ops("mlx")


class KpoolState(_ST.KpoolState):
    @property
    def ops(self):
        from .mlx_mla import _O
        return _O


def _km(m):
    from .mlx import _km as k
    return k(m)


class SparseMlaBlocks(LatentMixerBlocks, KpoolIndexerBlocks):
    OPS = get_ops("mlx")

    def rope_launch(self, x, pos, *, dims, base, mode, head_major=False):
        """mx.fast.rope at one offset, pos[0]: positions are contiguous by contract, an array pos stays an array (compiled steps).
        squeeze, never x[0]: an integer index is a gather launch of the whole array, with a copy in front of it"""
        import mlx.core as mx
        T = x.shape[0]
        if isinstance(pos, mx.array):
            off = pos[0]
        else:
            p = np.asarray(pos).astype(np.int64)
            assert T == 1 or (np.diff(p) == 1).all(), "rope_heads: positions must be contiguous"
            off = int(p[0])
        return self._rope_core(x[None].transpose(0, 2, 1, 3), off, dims=dims, base=base, mode=mode).transpose(0, 2, 1, 3).squeeze(0)

    def rope_heads_sessions(self, x, pos, rope_pos=None, *, sessions, rows, dims, base, head_dim=None, mode="neox", mrope_section=None, mrope_interleaved=True):
        """batched decode (mlx_batch_decode.run_batch_mx): `sessions` sessions of `rows` contiguous rows each, session r at positions pos[r * rows] + i, in ONE
        rope (per-session offsets array) instead of one call per session. Same op per row as rope_heads. None = not handled (mrope rows): per-session calls."""
        import mlx.core as mx
        if rope_pos is not None or not isinstance(pos, mx.array) or pos.ndim != 1:
            return None
        hd = head_dim or x.shape[-1]
        xh = x.reshape(sessions, rows, -1, hd).transpose(0, 2, 1, 3)
        off = pos.reshape(sessions, rows)[:, 0].astype(mx.int32)
        return self._rope_core(xh, off, dims=dims, base=base, mode=mode).transpose(0, 2, 1, 3).reshape(x.shape)

    rope_heads_sessions.compile_safe = True                         # pure array ops: mlx_batch_decode may trace it

    @staticmethod
    def _rope_core(xh, off, *, dims, base, mode):
        """rope of xh [B, H, T, hd] at offset off (int, scalar array, or [B] array: one offset per batch row)"""
        import mlx.core as mx
        def rot(v, b):
            return mx.fast.rope(v, dims, traditional=(mode == "norm"), base=b, scale=1.0, offset=off)

        return _SM.rope_split(get_ops("mlx"), xh, dims=dims, mode=mode, base=base, rot=rot)

    @property
    def MLA_OPS(self):
        from .mlx_mla import _O
        return _O

    def mla_weights(self, q, H, R, nope, k_b, v_b, kv_b):
        return (k_b, v_b) if k_b is not None else self._split_kv_b(kv_b, H, R, nope)

    def attn_mla_batch(self, q, kva, pos, allow=None, *, states, rows, n_head, kv_lora, rope_dim, window, rope_base=1e4, masked=False, k_b=None, v_b=None,
                       kv_b=None, sinks=None, **_):
        """graph/batch.run_batch hook: one attention launch over the key buffers of all sessions (backends/mlx_mla.mla_batch). None = per-session loop"""
        from .mlx_mla import _O, mla_batch
        N, T = len(states), int(rows)
        states = [self.mla_store(st, pos, kv_lora) for st in states]
        if N < 2 or T > _O.short_rows or q.shape[0] != N * T or _ST.shared_offsets(states) is False:
            return None
        k_b, v_b = self.mla_weights(q, n_head, kv_lora, q.reshape(N * T, -1).shape[1] // n_head - rope_dim, k_b, v_b, kv_b)
        return mla_batch(self, q, kva, pos, allow, states=states, T=T, n_head=n_head, kv_lora=kv_lora,
                         rope_dim=rope_dim, window=window, rope_base=rope_base, masked=masked, k_b=k_b, v_b=v_b, sinks=sinks)
    attn_mla_batch.compile_safe = True                  # shape-static branches, no host reads

    def _split_kv_b(self, kv_b, H, R, nope):
        """k_b [H, R, nope], v_b [H, vd, R] of a combined kv_b, contiguous, once per weight object (graph/mla_state.split_kv_b)"""
        def make():
            import mlx.core as mx
            dense = kv_b
            if not isinstance(kv_b, mx.array):                              # a stored-format kv_b (ForeignLinear / affine dict, e.g. the GLM MTP layer): its dense matrix = the linear applied to the identity
                dense = self._linear(mx.eye(R, dtype=mx.float32), kv_b).T
                mx.eval(dense)
            k_b, v_b, _, _ = _ST.split_kv_b(dense, H, R, nope)
            out = mx.contiguous(k_b), mx.contiguous(v_b)
            mx.eval(*out)
            return out
        return held(self.__dict__.setdefault("_kvb_split", {}), (kv_b,), (H, R, nope), make)

    # ---- k-pool indexer launches (graph/kpool_block)
    kpool_wide_rows = False                  # the products run in the stream's dtype, their results in fp32
    end_block_in_tail = False                # the reference rule of the NoPE form (transformers glm5_next): a block competes once its last row is visible
    kpool_store = staticmethod(lambda state: state)
    fused_kernels = staticmethod(lambda x: None)
    capturing = staticmethod(lambda x: False)
    has_positions = staticmethod(lambda pos, rows: False)

    def kpool_mm(self, o, a, w): return o.cast(self.linear(a, weight=w), "float32")
    def kpool_head_mix(self, o, cur, w): return self.kpool_mm(o, cur, w) if type(w) is dict else cur @ o.cast(w, "float32").T
    def kpool_rms(self, o, v, w, eps): return o.rms32(v, o.cast(w, "float32"), eps)

    def rope_blocks(self, o, pk, p0, k, rope):
        import mlx.core as mx
        rot = lambda v, b: mx.fast.rope(v, rope[0], traditional=True, base=b, scale=float(k), offset=p0)
        return _SM.rope_split(o, pk[None, None], dims=rope[0], mode="norm", base=rope[1], rot=rot)[0, 0]

    def causal_when_all_kept(self, o, cur, T, select_tail, rope):
        return rope is None and bool(select_tail)

    def score_rows(self, H, P):
        """the most query rows (multiple of 512, >= 512) whose [rows, H, P] fp32 products fit 512 MB"""
        return max(512, (512 * 2 ** 20 // (H * max(P, 1) * 4)) // 512 * 512)

    def prompt_scores(self, iq, pk, wt, n0, k, tail, scale, rows):
        """prompt rows: fp16 matmul + fp32 H-reduce (top-k set overlap 0.9997 with fp32); a decode / verify row keeps the fp32 scores"""
        import mlx.core as mx
        from kyojin_core.ext.mlx import idx_scores16 as I16
        if not pk.shape[0]:
            return mx.zeros((iq.shape[0], 0))
        if rows <= 8 or not I16.supported(iq, pk):
            return None
        o = get_ops("mlx")
        return _plan.mask_visible(o, I16.scores(iq, pk, wt, iq.shape[2], 1.0 if scale is None else scale), o.arange(n0, n0 + iq.shape[0]), o.arange(0, pk.shape[0]) * k + (k - 1), tail)

    def top_blocks3(self, sc, n):
        """the n best visible blocks of each row, ties to the lower id"""
        import mlx.core as mx
        if n <= 0:
            return None, mx.zeros((sc.shape[0], 0), dtype=mx.int32), mx.zeros((sc.shape[0], 0), dtype=mx.bool_)
        order = _km("idx_topk").topk(sc, n)
        return None, order, order >= 0

    def keeps_blocks(self, pos, n_tot, k):
        return (pos.shape[0] > 8 and n_tot >= k) or gather_dec_ok(n_tot, pos.shape[0])


BLOCKS = {
    "rope_heads": "mx.fast.rope on the trailing dims of each head (norm = traditional), contiguous positions",
    "attn_mla": "mlx_mla.mla_graph (catalog absorbed MLA, key roped inside, allow mask)",
    "kpool_indexer": "graph/kpool_block over idx_scores16 / idx_topk",
}
