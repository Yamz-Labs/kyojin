"""THE Runner contract (spec v2): what the graph builder (B1) returns for one loaded model, what the engine (A1) drives, what the
speculation loop (A5) verifies on, and what `kyojin add` (B2) checks against a reference. One object, four users.

Required (A1, = kyojin_mlx Backend protocol of today, ENGINE_CORE_SPEC 1.1):
  make_cache() / snapshot(cache) / restore(snap) / fork(cache) / nbytes(cache)
  prefill_chunk(cache, ids) -> logits [1, V] (last position; ids on the backend chunk grid)
  batch(caches) -> bc ; unbatch(bc, n) -> caches ; step(bc, tokens [N]) -> logits [N, V]
Optional:
  make_cache_for(need), adapt_cache(snap, need), seg_bytes(cache), shared_parts(cache)          (A1 memory / prefix cache)
  spec_verify_bc(bc, token_lists) -> verify handle with .commit(accepted, ...)                  (A5 BatchedVerify)
  draft_many(jobs), lookup_drafts(rows, depths)                                                  (A5 drafters)
  kv_layout() -> {kind: KVLayout}  (default: ModelConfig.kv_layout)  ; mem_gib_per_1k()         (A4 memguard, /v1/stats)
B2 view: `as_check_runner(runner)` gives .logits(ids) / .generate(ids, n) (greedy) on top of the required methods.
"""
from __future__ import annotations

from typing import Any, List, Protocol, Sequence, runtime_checkable


@runtime_checkable
class Runner(Protocol):
    def make_cache(self) -> Any: ...
    def snapshot(self, cache) -> Any: ...
    def restore(self, snap) -> Any: ...
    def fork(self, cache) -> Any: ...
    def nbytes(self, cache) -> int: ...
    def prefill_chunk(self, cache, ids: Sequence[int]) -> Any: ...
    def batch(self, caches: list) -> Any: ...
    def unbatch(self, bc, n: int) -> list: ...
    def step(self, bc, tokens) -> Any: ...


@runtime_checkable
class SpecRunner(Runner, Protocol):
    def spec_verify_bc(self, bc, token_lists: Sequence[Sequence[int]]) -> Any: ...


def _argmax(row) -> int:
    row = row.tolist() if hasattr(row, "tolist") else list(row)
    while row and isinstance(row[0], list):                 # [1, V] -> [V]
        row = row[0]
    return max(range(len(row)), key=row.__getitem__)


class CheckRunner:
    """B2 Runner (.logits / .generate) over an engine Runner. Greedy, one user, whole prompt in one chunk call."""

    def __init__(self, runner: Runner, tokenize=None):
        self.r = runner
        if tokenize is not None:
            self.tokenize = tokenize

    def logits(self, ids: Sequence[int]):
        return self.r.prefill_chunk(self.r.make_cache(), list(ids))

    def generate(self, ids: Sequence[int], n: int) -> List[int]:
        c = self.r.make_cache()
        nxt = _argmax(self.r.prefill_chunk(c, list(ids)))
        out = [nxt]
        bc = self.r.batch([c])
        from kyojin_core import device
        for _ in range(n - 1):
            nxt = _argmax(self.r.step(bc, device.get().ids([nxt])))      # tokens as the engine passes them: a device int32 vector
            out.append(nxt)
        return out


def as_check_runner(runner: Runner, tokenize=None) -> CheckRunner:
    return CheckRunner(runner, tokenize)
