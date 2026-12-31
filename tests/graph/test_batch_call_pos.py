# SPDX-License-Identifier: MIT
"""graph/batch.py _call_batch_pos: a `<block>_batch` hook sees the run's per-row device positions as be._batch_pos while it runs (restored after, also
on error)."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.graph import batch


class _Be:
    pass


def test_call_batch_sets_and_restores_batch_pos():
    be, seen = _Be(), []
    be._batch_pos = "outer"
    pos = torch.tensor([5, 9, 2])

    def hook(x, *, a, states, rows):
        seen.append((be._batch_pos, a, states, rows))
        return x + 1

    out = batch._call_batch_pos(be, hook, [torch.zeros(3, 2)], {"a": 1}, ["s0", "s1", "s2"], 1, pos)
    assert torch.equal(out, torch.ones(3, 2))
    assert seen[0][0] is pos and seen[0][1:] == (1, ["s0", "s1", "s2"], 1)
    assert be._batch_pos == "outer"


def test_call_batch_restores_on_error():
    be = _Be()

    def hook(*a, **k):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        batch._call_batch_pos(be, hook, [], {}, [], 1, torch.tensor([1, 2, 3]))
    assert be._batch_pos is None
