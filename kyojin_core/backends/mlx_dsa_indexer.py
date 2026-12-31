"""MLX key store of the DSA token indexer (graph/tokidx.select): the fp16 key buffer, the score and top-k launches."""
from __future__ import annotations

from kyojin_core.graph.mla_state import GrowingRows
from kyojin_core.graph.ops import get_ops

BLOCKS = {"token_indexer": "graph/tokidx over idx_score / idx_topk"}


IK_DTYPE = "float16"                                              # key storage of the DSA indexer (float32 for the exactness test)


class IdxState(GrowingRows, dict):
    """the DSA token_indexer's per-token keys of one '*' sublayer: ik [cap, d] fp16 written at the call's positions (rewind = overwrite, like the fixed
    KV). cap None (new_state): rows grow by concatenation after truncating to pos[0]"""

    grows = (("ikT", 1),)
    ops = property(lambda self: get_ops("mlx"))

    def __init__(self, cap=None, spec=None):
        super().__init__()
        self._set_cap(cap or None)
        self.spec = spec or {}
        self.fixed = cap is not None
        self.live = None
        if not self.fixed:
            self.grow_cap = None                                    # grows by itself: not one of the stepper's stores


from kyojin_core.engine.indexer_policy import VERIFY_MAX_ROWS  # noqa: E402
from kyojin_core.ext.mlx import idx_pick as _IP, idx_score as _IS, idx_topk as _IT  # noqa: E402
from kyojin_core.graph import tokidx as _TI  # noqa: E402
from kyojin_core.graph.mla_ops import fit_cols  # noqa: E402
from kyojin_core.graph.poshint import host_pos  # noqa: E402
from kyojin_core.graph.qsa_allow import DenseAllow  # noqa: E402
from kyojin_core.kv import own_rows  # noqa: E402


class _Keys(_TI.KeyStore):
    """ikT [d, cap]: keys stored transposed, the scoring matmul of a decode step reads them as they are"""
    session_rows = VERIFY_MAX_ROWS

    def append(self, o, state, k, pos):
        import mlx.core as mx
        T, d = k.shape
        dt = getattr(mx, IK_DTYPE)
        kT, have = k.astype(dt).T, state.get("ikT")
        if not state.fixed:                                      # rows from pos[0] on are rewritten: cut, then concatenate
            n0 = host_pos(pos)
            state["ikT"] = mx.concatenate([mx.zeros((d, 0), dtype=dt) if have is None else have[:, :n0], kT], 1)
            N = n0 + T
        else:
            if have is None:
                have = mx.zeros((d, state.cap), dtype=dt)
            elif have.shape[1] != state.cap:                     # a prefix snapshot made at another capacity: the rows past the prefix are rewritten
                have = fit_cols(o, have, state.cap)
            state["ikT"] = mx.slice_update(have, kT, mx.concatenate([mx.zeros((1,), dtype=mx.int32), pos[:1]]), (0, 1))
            # a step of a few rows may be compiled: no host read of the position
            N = host_pos(pos) + T if T > VERIFY_MAX_ROWS else min(int(state.live or state.cap), state.cap)
        if state["ikT"].shape[1] < N:
            raise ValueError(f"idx keys {tuple(state['ikT'].shape)} but N={N}: fixed={state.fixed} cap={state.cap} live={state.live} T={T}")
        return N

    def append_sessions(self, o, states, q, k, pos):
        if any(not st.fixed or st.get("ikT") is None or st["ikT"].shape[1] != st.cap for st in states):
            return None
        q = own_rows.append(o, states, ("ikT",), (k,), pos, q)
        return None if q is None else ([min(int(st.live or st.cap), st.cap) for st in states], q)

    def block_rows(self, T, H, N):
        """rows per block: scores are bit-identical at any size; the radix top-k runs one threadgroup per row, small blocks leave the GPU idle"""
        return max(1, _IS.block_elems() // max(1, H * N))

    def operand(self, o, state, N, flat):
        import mlx.core as mx
        keys = state["ikT"][:, :N]
        return (mx.contiguous(keys.T), "dense", N) if flat else (keys, "trans", N)     # prompt rows: [N, d], transposed once per call

    def scores(self, q, w, keys, pos):
        return _IS.score_rows(q, w, keys[0], lens=pos + 1, t_max=keys[2], layout=keys[1])

    def session_scores(self, q, w, states, live, pos):
        # a row past its session's live bucket scores what `scores` lets it see: the bucket
        import mlx.core as mx
        T = q.shape[0] // len(states)
        lens = mx.minimum(pos + 1, mx.repeat(mx.array(live, dtype=mx.int32), T))
        return _IS.score_rows_sessions(q, w, [st["ikT"][:, :n] for st, n in zip(states, live)], lens, max(live))

    def stream(self, state, q, w, pos, K):
        """the ids straight from the scoring product (idx_pick) where it applies"""
        N = host_pos(pos) + q.shape[0]
        keys = self.operand(None, state, N, True)[0]
        if not _IP.takes(q, w, keys, N, K):
            return None
        return _IP.best_rows(q, w, keys, pos + 1, N, K)

    def topk(self, sc, K): return _IT.topk(sc, K)
    def compact(self, q, N, K, streamed): return N >= GATHER_MIN * K
    def dense(self, allow): return DenseAllow(allow.mask)


KEYS = _Keys()
GATHER_MIN = 2          # the attention gathers the ids from N >= GATHER_MIN * top_k keys (below it the dense [T, N] mask is as cheap)
