# SPDX-License-Identifier: MIT
"""GraphRunner: the engine Runner (kyojin_core.runner) over graph.exec.Executor for any backend (MLX, CPU reference, ROCm, CUDA).

No model code here. A session cache = the executor's per-slot state dicts (+ the position counter). What the Runner adds to the Executor:
  make_cache()           fresh states (a pristine copy taken when the runner is built)
  prefill_chunk(c, ids)  Executor.run(tokens, pos) on rows [c.pos, c.pos+T) -> logits [1, V] (last row)
  step(bc, tokens)       one decode row per cache (the graph executor is single-sequence: max_rows = 1 unless told otherwise)
  snapshot / restore / fork / nbytes    the whole-state copy of every stepper (engine/stepper_ops.snapshot_state_map): value arrays shared, writable
                         ones copied at snapshot and at restore
"""
from __future__ import annotations

from typing import Sequence

from kyojin_core import arrays
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.stepper_ops import restore_state_map, snapshot_state_map
from kyojin_core.vision import graph_hook, mrope


class Cache:
    """live session cache: executor states by slot + number of rows already fed + the mrope decode delta (vision/mrope.py)"""
    __slots__ = ("states", "pos", "rope_delta")

    def __init__(self, states: dict, pos: int = 0, rope_delta: int = 0):
        self.states, self.pos, self.rope_delta = states, pos, rope_delta


class Snap:
    """frozen cache: per-slot frozen states (never aliased with anything a live session writes) + pos + billed bytes"""
    __slots__ = ("frozen", "pos", "size", "rope_delta")

    def __init__(self, frozen: dict, pos: int, size: int, rope_delta: int = 0):
        self.frozen, self.pos, self.size, self.rope_delta = frozen, pos, size, rope_delta


def _is_array(v) -> bool:
    return hasattr(v, "shape") and hasattr(v, "nbytes")


def _bytes(v) -> int:
    return sum(int(a.nbytes) for _, a in arrays.leaves(v, _is_array))


def _thaw(frozen: dict) -> dict:
    states: dict = {}
    restore_state_map(states, frozen)
    return states


class GraphRunner:
    kind = "graph"

    def __init__(self, executor, device=None, max_rows: int = 1, input_tokens: str = "tokens", input_pos: str = "pos", output: str = None,
                 to_dev=None):
        """to_dev(list of ints) -> the backend's index array (default: int64 on `device` of the torch backends)"""
        self.ex = executor
        self.to_dev = to_dev or (lambda values: get_runtime("torch").int_array(values, device))
        self.max_rows = max_rows
        self.in_tok, self.in_pos = input_tokens, input_pos
        self.out = output or executor.g.outputs[0]
        self._blank = snapshot_state_map(executor.state)                   # the pristine states the executor was built with
        self.ex.state = _thaw(self._blank)                       # the executor never owns a session: every call binds the cache's states

    # ---- engine contract
    def make_cache(self) -> Cache:
        return Cache(_thaw(self._blank), 0)

    def snapshot(self, cache: Cache) -> Snap:
        fz = snapshot_state_map(cache.states)
        return Snap(fz, cache.pos, _bytes(fz), cache.rope_delta)

    def restore(self, snap: Snap) -> Cache:
        return Cache(_thaw(snap.frozen), snap.pos, snap.rope_delta)

    def fork(self, cache: Cache) -> Cache:
        return self.restore(self.snapshot(cache))

    def nbytes(self, c) -> int:
        if isinstance(c, Snap):
            return c.size
        if isinstance(c, list):
            return sum(self.nbytes(x) for x in c)
        return _bytes(c.states)

    def seg_bytes(self, cache) -> int:
        return 0

    def shared_parts(self, cache) -> dict:
        return {}

    def _rows(self, out, T: int):
        """the run's output as [T, V] rows"""
        return out.reshape(-1, out.shape[-1])

    def _join(self, rows: list):
        return arrays.of(rows[0]).concat(rows)

    def _run(self, cache: Cache, ids, rope=None):
        ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        T = len(ids)
        tok = self.to_dev(ids)
        pos = self.to_dev(list(range(cache.pos, cache.pos + T)))
        extra = mrope.feed(self.ex.g, pos, cache.rope_delta, rope, self.to_dev)
        self.ex.state = cache.states
        try:
            out = self.ex.run(**{self.in_tok: tok, self.in_pos: pos}, **extra)[self.out]
        finally:
            self.ex.state = {}
        cache.pos += T
        if rope is not None:
            cache.rope_delta = rope.delta
        return self._rows(out, T)

    def prefill_chunk(self, cache: Cache, ids: Sequence[int], vl=None, positions=None, **kw):
        """vl = (image spans, chunk start) of an image request (engine Session.vl): the vision hook places the image rows for this run.
        positions = vision.mrope.RopeRows of the chunk (mrope packs, image prompts): fed as rope_pos, its delta kept on the cache."""
        with graph_hook.applied(self.ex, vl, len(ids)):
            return self._run(cache, ids, positions)[-1:]

    def batch(self, caches: list) -> list:
        return list(caches)

    def unbatch(self, bc, n: int) -> list:
        return list(bc)[:n]

    def step(self, bc, tokens):
        toks = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        return self._join([self._run(c, [int(t)])[-1:] for c, t in zip(bc, toks)])
