# SPDX-License-Identifier: MIT
"""token_indexer over N sessions x a few decode rows (graph/batch.run_batch), written once over a backend's hooks."""
from __future__ import annotations

from kyojin_core.backends import caps
from kyojin_core.graph.arena import ArenaStates
from kyojin_core.graph.tokidx import front, select_sessions
from kyojin_core.graph.weight_cache import cast_weight

FRONT_ROWS = 16    # rows of one projection launch: the most any small dense weight reads as one-row products (fastops_triton.dense_gemv_ok), so a row's keys do not depend on the sessions beside it


def _arena_kernels(be, probe, p) -> bool:
    """the slot arena's index kernels exist here for this index shape, 8 verify rows included"""
    if not caps.on_accel(probe):
        return False
    from kyojin_core.backends import tokidx_static, torch_key_attn_rows as KR
    return tokidx_static.enabled() and KR.indexes(int(p["n_head"]), int(p["head_dim"]), int(p["top_k"]), 8)


class TokenIndexerBatch:
    """hook: index_keys(x, state), the graph/tokidx.KeyStore of a state (graph/latent_mixer)"""

    def token_indexer_batch(self, x, pos, *, states, rows, n_head, head_dim, top_k, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts):
        """the q / k / w layer norms and the three dense projections run ONCE over all rows (each weight matrix is read once per step instead
        of once per session, one launch replaces N), then every session appends its key rows to its own state and tokidx.select_sessions picks the top-K
        (same selection as the per-session loop: tests/backends/test_token_indexer_batch.py, tests/mlx/test_mlx_token_indexer_batch.py). Returns one
        KeyAllow / dense mask / None per session, or None (per-session loop) when not eligible. A captured step is eligible where the key store takes
        every row in its own launches (KeyStore.captures): fixed shapes, no host read. Several rows a session ask the same eagerly, so that both runs launch alike."""
        N, T, o = len(states), int(rows), self.OPS
        if isinstance(states, ArenaStates):                         # SlotArena.why_not let torch backends with `_arena_kernels` in
            from kyojin_core.backends.tokidx_static import arena_select
            q, k, w = front(o, lambda a, m: self.linear(a, weight=m), x, n_head, head_dim, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts)
            return arena_select(states, q, k, w, pos.reshape(-1), top_k, T)
        if N < 2 or x.ndim != 2 or x.shape[0] != N * T or not (o.TRACES or caps.on_accel(x)):
            return None
        keys = [self.index_keys(x, st) for st in states]
        if T > keys[0].session_rows or not o.is_tensor(pos) or pos.reshape(-1).shape[0] != N * T or len({type(k) for k in keys}) > 1:
            return None
        if not o.TRACES and (T > 1 or caps.capturing()) and not keys[0].captures(states, N * T, int(n_head), int(head_dim)):   # eager == captured
            return None
        cache = self.__dict__.setdefault("_indexer_w32", {})          # the norm weights widened once, as token_indexer does
        q_norm, q_norm_bias, k_norm, k_norm_bias = (cast_weight(o, cache, a, "float32") for a in (q_norm, q_norm_bias, k_norm, k_norm_bias))
        proj = lambda a: front(o, lambda a, m: self.linear(a, weight=m), a, n_head, head_dim, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts)
        if o.TRACES or N * T <= FRONT_ROWS:
            q, k, w = proj(x)
        else:
            q, k, w = (o.concat(p, 0) for p in zip(*(proj(x[i:i + FRONT_ROWS]) for i in range(0, N * T, FRONT_ROWS))))
        return select_sessions(o, keys, states, q, k, w, o.cast(pos.reshape(-1), o.INDEX), top_k)
    token_indexer_batch.arena = True
    token_indexer_batch.arena_verify = lambda be: True                      # keys at their positions: a rewind is the row count
    token_indexer_batch.arena_store = ("ikbuf", "ikbuf16")                   # the session keeps them, the arena holds their address row
    token_indexer_batch.arena_selects = True                                # its output is a selection of keys, read by the arena's attention
    token_indexer_batch.arena_kernels = _arena_kernels
    token_indexer_batch.compile_safe = True                 # shape-static branches; the key count is the state's live bucket, no host read
