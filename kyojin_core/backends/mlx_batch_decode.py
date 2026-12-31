"""Batched decode over N sessions on the MLX backend (generic: any graph, any block set).

One graph pass with one row per session (each session at its own position). Row-wise blocks (norms, linears, hc_*, MoE route + experts, head) run ONCE
on the stacked [N, ...] activations, so the weights (the bulk of the bytes: routed experts) are read once per step for all sessions. Blocks that own
per-session state (attention caches, engram history) run once per session on that session's row against that session's own state; the rows are stacked
back. The walker is graph/batch.run_batch, the rounds engine/graph_decode_ops.CompiledRounds, the single-sequence stepper engine/stepper_ops:
only the MLX op table is here (one table for both).

`lanes` = Stepper objects (each with its own Executor / state, sharing the backend and the weights). Nothing here knows a model family."""
from __future__ import annotations

import importlib

from kyojin_core.engine import graph_decode_ops as R_


def _mx():
    import mlx.core as mx
    return mx


def _sibling(module: str, name: str):
    """an op table entry forwarding to a sibling backend module, imported on first use"""
    def call(self, *args, **kw):
        return getattr(importlib.import_module(".mlx_" + module, __package__), name)(*args, **kw)
    return call


class _Table:
    """the MLX OpTable of engine/graph_decode_ops.CompiledRounds, graph/round_pass.py and engine/stepper_ops.Stepper"""
    def int32(self, v):
        mx = _mx()
        return v.astype(mx.int32) if isinstance(v, mx.array) else mx.array(v, dtype=mx.int32)

    def is_dev(self, v):
        return isinstance(v, _mx().array)

    def cat_rows(self, parts: list):
        from kyojin_core.graph.ops import get_ops
        cat_rows = get_ops("mlx").cat_rows
        return cat_rows(parts)

    def concat_rows(self, parts):
        return _mx().concatenate(parts, axis=0)

    def stack_rows(self, parts):
        return _mx().stack(parts, axis=0)

    def cat_last(self, parts):
        return _mx().concatenate(parts, -1)

    def mean32(self, v):
        return v.astype(_mx().float32).mean(1)

    def argmax(self, lg):
        from kyojin_core.graph.token_guard import token_argmax
        return token_argmax(lg)

    token_argmax = argmax

    def clamp_min(self, x, v):
        return _mx().maximum(x, v)

    def eval(self, *a):
        _mx().eval(*a)

    def async_eval(self, *a):
        _mx().async_eval(*a)

    def synchronize(self):
        _mx().synchronize()

    def compile(self, fn, inputs, outputs):
        from kyojin_core.ext.mlx.kernels import traced
        return _mx().compile(traced(fn), inputs=inputs, outputs=outputs)

    @property
    def array_type(self):
        return _mx().array

    def span(self, a, b):
        return _mx().arange(a, b, dtype=_mx().int32)

    def broadcast(self, x, shape):
        return _mx().broadcast_to(x, shape)

    def own_rows(self, buf, row: int, axis: int):
        """buf in one contiguous allocation of its own (kv/own_rows): copied only if it is shared; row `row`, not written yet, is cleared"""
        mx = _mx()
        shape = [1 if i == axis else d for i, d in enumerate(buf.shape)]
        return mx.slice_update(mx.contiguous(buf), mx.zeros(shape, dtype=buf.dtype), mx.array([row], dtype=mx.int32), (axis,))

    def shared_rows_ok(self) -> bool:
        """a decode step of many sessions may read their common first rows once (kv/shared_rows)"""
        from kyojin_core import settings
        from kyojin_core.ext.mlx import msattn
        return settings.get("KYOJIN_SHARED_ROWS") and msattn.shared_ok()

    def set_cache_limit(self, v):
        return _mx().set_cache_limit(v)

    def cache_bytes(self):
        return _mx().get_cache_memory()

    def clear_cache(self):
        _mx().clear_cache()

    def flush_lane(self, ln):
        ROUNDS.flush_lane(ln)

    ple_feed = _sibling("hc_qsa_ple", "ple_feed")
    cap_bucket = _sibling("mla", "cap_bucket")

    def ensure_pool(self, v, b):
        from .mlx_swa_pool import _KIT
        _KIT.ensure_pool(v, b)

    def gdp_ok(self, nk: int, nv: int) -> bool:
        from kyojin_core.ext.mlx.gdn_fuse import _gdp_fused_ok, gdp_batched
        return bool(gdp_batched() and _gdp_fused_ok(1, 3, 128, 64, nk, nv))


XP = _Table()
ROUNDS = R_.CompiledRounds(XP)                       # the compiled rounds of this backend: knobs, program caches and the state pool live there
STAT = ROUNDS.STAT
run_batch_mx, flush_pool, flush_lane = ROUNDS.forward, ROUNDS.flush_pool, ROUNDS.flush_lane
batch_step, batch_launch = ROUNDS.batch_step, ROUNDS.batch_launch
batch_verify, batch_prefill = ROUNDS.batch_verify, ROUNDS.batch_prefill
