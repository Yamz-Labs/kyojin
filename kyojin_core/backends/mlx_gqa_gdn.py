"""MLX primitives of the GQA + gated-delta-net family: the score kernels and TurboQuant store behind graph/gqa_block, the delta-rule and fused
kernels behind graph/gdn_layer. State object: RecState."""
from __future__ import annotations

from kyojin_core.graph import gdn_layer as _GL
from kyojin_core.graph import gqa_block as _QB
from kyojin_core.graph.gdn_ops import RecState                      # noqa: F401  (mlx_mla and the callers build it from here)
from kyojin_core.graph.key_attn import attend_keys
from kyojin_core.graph.ops import get_ops as _get_ops
from kyojin_core.graph.qsa_allow import KeyAllow

_MO = _get_ops("mlx")


def _fast_rule(q, k, v, gamma, beta, S):
    """mx.fast gated delta update of one session's rows [T, H, d] -> (out [T, H, dv], S)"""
    import mlx.core as mx
    out, S = mx.fast.gated_delta_update(q[None], k[None], v[None], gamma[None], beta[None], S)
    return out[0], S


STOCK_FEW_ROWS = 32                 # rows x (heads / kv heads) the vector kernel of mx.fast sdpa takes under an array mask


def _sdpa_dec(q, k, v, *, scale, mask=None):
    """mx.fast sdpa, with spec verify rows on the split-K NAX kernel of ext/mlx/sdpa_dec. 2 <= T <= 8: from 4096 keys, and from T * keys = 8192 at 4 rows
    or more (H 32 KV 2 D 128, 2048 keys: 8 rows 126 -> 73 us; 2 rows 36 -> 59 stay stock). 8 < T <= 32 under a bool mask (a draft tree): from the key count
    of sdpa_dec.route, as the stock kernel leaves its few-row form above 8 rows (same shape, T 16 at 1K / 2K / 4K keys 0.15 / 0.27 / 0.52 ms ->
    0.09 / 0.09 / 0.10).
    From 1024 keys where the rows folded over the heads of a kv head pass STOCK_FEW_ROWS: the stock call then runs softmax and matmuls on whole arrays
    (H 32 KV 2 D 128, 1024 keys: 3 rows 71 -> 61 us, 4 rows 73 -> 62, 8 rows 76 -> 71; 2048 keys, 3 rows: 114 -> 66).
    R = 1 stays on the stock 2-pass vector kernel: the split-K one is slower there (q35 128K 2.2 -> 4.1 ms, q27 5.6 -> 12.1 ms)."""
    import mlx.core as mx
    T, N = q.shape[2], k.shape[2]
    few = T * (q.shape[1] // max(1, k.shape[1])) <= STOCK_FEW_ROWS or not isinstance(mask, mx.array)
    if 2 <= T <= 8 and (N >= 4096 or T >= 4 and T * N >= 8192 or N >= 1024 and not few) or 8 < T <= 32 and isinstance(mask, mx.array):
        from kyojin_core.ext.mlx import sdpa_dec
        o = sdpa_dec.route(q, k, v, scale, mask)
        if o is not None:
            return o
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)


class _GqaKern(_QB.Kern):
    """the mx.fast / split-K kernels of one graph/gqa_block call"""

    def __init__(self, n_kv: int, head_dim: int):
        import mlx.core as mx
        super().__init__(_MO, n_kv, head_dim)
        self.fused = hasattr(mx.fast, "scaled_dot_product_attention")

    @staticmethod
    def positions(pos):
        import mlx.core as mx
        return pos if isinstance(pos, mx.array) else mx.array(pos, dtype=mx.int32)

    @staticmethod
    def key_span(x, lo, n):
        """keys [lo, lo + n) of a store [1, Hkv, S, d], lo a one-element array"""
        import mlx.core as mx
        return mx.slice(x, lo, (2,), (*x.shape[:2], n, x.shape[3]))

    def sdpa(self, q, K, V, mask):
        import mlx.core as mx
        if isinstance(mask, str):
            if mask == "causal":
                from .mlx_dense_ops import causal_sdpa
                return causal_sdpa(q, K, V, self.scale)
            return mx.fast.scaled_dot_product_attention(q, K, V, scale=self.scale, mask=mask)
        return _sdpa_dec(q, K, V, scale=self.scale, mask=mask)

    def window_rows(self, q, K, V, window):
        from .mlx_dense_ops import causal_sdpa
        return causal_sdpa(q, K, V, self.scale, window)

    def block_rows(self, q, K, V, allow):
        from kyojin_core.ext.mlx import sdpa_len
        return sdpa_len.allow_rows(q, K, V, allow, self.scale)

    def row_kernel(self, q, K, V, pos, allow, masked, window=0):
        """one decode row: the block-sparse kernel, else the live length (pos + 1) as an array input (no bool mask over the bucket)"""
        import mlx.core as mx
        from kyojin_core.ext.mlx import sdpa_len
        block = hasattr(allow, "top_b")
        if not (block or masked is None) or not sdpa_len.routes(q, K, V):
            return None
        if block:
            return sdpa_len.sdpa_blocks(q, K, V, self.scale, allow.top_b, allow.cc, allow.q_ends, allow.r)
        gate = {} if self.gate is None or self.gate.size != q.size else {"gate": self.gate}
        self.gated = bool(gate)
        return sdpa_len.sdpa_len(q, K, V, self.scale, mx.minimum(pos[:1].astype(mx.int32) + 1, K.shape[2]), window=window, **gate)

    def early(self, q, K, V, pos, allow):
        """a per-row key selection (graph/key_attn): before any mask is built"""
        if not isinstance(allow, KeyAllow) or self.n_kv != 1:
            return None
        T, H = q.shape[2], q.shape[1]
        if T <= 8:
            # BACKEND-ONLY: decode / verify rows launch the fused sdpa straight from the store; through attend_keys the same kernels take 1.02x (T 3-8, K 1500-2048)
            import mlx.core as mx
            k, v, ids = K[0, 0], V[0, 0], allow.idx[0:T]
            y = mx.fast.scaled_dot_product_attention(q[0, :, 0:T].transpose(1, 0, 2)[:, :, None, :].astype(k.dtype), k[ids][:, None], v[ids][:, None],
                                                     scale=self.scale, mask=allow.valid[0:T, None, None, :])
            return y[:, :, 0, :].reshape(T, H * self.head_dim).astype(q.dtype).reshape(T, H, self.head_dim).transpose(1, 0, 2)[None]
        k, v = (x.reshape(-1, 1, self.head_dim) for x in (K, V))
        return attend_keys(_get_ops("mlx"), q.squeeze(0).transpose(1, 0, 2), k, v, allow.idx, allow.valid, self.scale).transpose(1, 0, 2)[None]

    # ---- fused multi-session decode (ext/mlx/msattn) ----
    def sessions_ready(self, n_head, n_kv, head_dim):
        from kyojin_core.ext.mlx import msattn, sdpa_len
        self.min_keys, self.group = sdpa_len.MIN_KEYS, msattn.MS_SLOTS
        return msattn.sessions_ok(n_head, n_kv, head_dim)

    def len_sessions(self, q, ks, vs, lens, window=0):
        from kyojin_core.ext.mlx import msattn
        return msattn.sdpa_len_sessions(q, ks, vs, self.scale, lens, window)

    def tree_rows(self, q, ks, vs, lens, window, live, tree):
        from kyojin_core.ext.mlx import msattn
        vis = tree.once(("rows_vis", window), lambda: msattn.tree_vis(tree.words(), tree.depth, lens - q.shape[2], window))
        return msattn.sdpa_rows_sessions(q, ks, vs, self.scale, lens, window, live, tree=vis)

    def rows_sessions(self, q, ks, vs, lens, window, live):
        from kyojin_core.ext.mlx import msattn
        return msattn.sdpa_rows_sessions(q, ks, vs, self.scale, lens, window, live)

    def shared_sessions(self, q, ks, vs, lens, n, live):
        from kyojin_core.ext.mlx import msattn
        return msattn.sdpa_shared_sessions(q, ks, vs, self.scale, lens, n, live)

    def block_sessions(self, q, ks, vs, blks, meta, r):
        from kyojin_core.ext.mlx import msattn
        return msattn.sdpa_blocks_sessions(q, ks, vs, self.scale, blks, meta, r)


class GqaGdnBlocks:
    """Qwen3.5 family blocks on MLX: graph/gqa_block over mx.fast sdpa and the split-K kernels, graph/gdn_layer over ext/mlx/gdn_fuse and
    mx.fast.gated_delta_update, with fixed-shape compile-safe states (FixedMlaKV / FixedRecState)."""

    attn_gqa, attn_gqa_batch = _QB.attn_gqa, _QB.attn_gqa_batch
    gdn, gdn_batch = _GL.gdn, _GL.gdn_batch

    # ---- graph/gqa_block primitives ----
    gqa_ops, kv_static = _MO, False
    gqa_kern = staticmethod(_GqaKern)

    def kv_dense_store(self):
        from kyojin_core.backends.mlx_tq_kv import tq_config
        return tq_config() is None

    def gqa_quantized(self, q, k_new, v_new, pos, allow, *, state, **dims):
        return state.attend(q, k_new, v_new, pos, allow=allow, **dims)

    # ---- graph/gdn_layer primitives ----
    gdn_ops, gdn_inplace = _MO, False
    fast_rule = staticmethod(_fast_rule)

    @staticmethod
    def gdn_fast_ok(n_k, n_v):
        import mlx.core as mx
        return hasattr(mx.fast, "gated_delta_update") and mx.default_device() == mx.gpu and n_v % n_k == 0

    @staticmethod
    def gdp_kernels(x, norm, **geo):
        from kyojin_core.ext.mlx import gdn_fuse
        return gdn_fuse.GDP

    def gdn_kernels(self, x, states, T, **kw):
        from .mlx_gdn_v1 import v1_stages
        return v1_stages(self.__dict__.setdefault("_gdn_v1", {}), x, states, T, **kw)


BLOCKS = {
    "split_gate": "mx slice per head [q | gate]",
    "gdn": "mx sequential gated delta rule (fp32), conv state + S state",
    "attn_gqa": "mx causal GQA over a growing KV (fp32 softmax)",
}
