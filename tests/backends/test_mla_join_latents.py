# SPDX-License-Identifier: MIT
"""MlaStoreOps.join_latents (CPU): which sessions' step launches share one launch, what runs alone, and the rows staying in their order; _joined."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_mla_ops import MlaStoreOps, _joined, _StoreAsk  # noqa: E402

H, R = 2, 4


def asks(N, M, log):
    def launch(kind, qa, q_pe, state, pa, allow, sinks, scale, window):
        log.append(("alone", state["who"]))
        return torch.full((M, H, R), float(state["who"]))
    return [_StoreAsk(launch, "full", torch.zeros(M, H, R), None, {"who": s, "k": torch.zeros(1, 6)}, torch.zeros(M), None, None, 1.0, 0)
            for s in range(N)]


def ops(log, refuse=False):
    o = object.__new__(MlaStoreOps)

    def joined(group):
        log.append(("joined", *(a.state["who"] for a in group)))
        return None if refuse else torch.cat([torch.full((a.qa.shape[0], H, R), float(a.state["who"])) for a in group])
    o._decode_sessions = joined
    return o


@pytest.mark.parametrize("N,M,want", [
    (8, 1, [("joined", *range(8))]),
    (4, 4, [("joined", 0, 1), ("joined", 2, 3)]),
    (5, 4, [("joined", 0, 1), ("joined", 2, 3), ("alone", 4)]),
    (3, 8, [("alone", 0), ("alone", 1), ("alone", 2)]),
])
def test_grouped_by_rows(N, M, want):
    log = []
    out = ops(log).join_latents(asks(N, M, log))
    assert log == want
    assert torch.equal(out, torch.arange(N).repeat_interleave(M).float()[:, None, None].expand(-1, H, R))


def test_a_refused_group_runs_one_by_one():
    log = []
    out = ops(log, refuse=True).join_latents(asks(4, 4, log))
    assert log == [("joined", 0, 1), ("alone", 0), ("alone", 1), ("joined", 2, 3), ("alone", 2), ("alone", 3)]
    assert torch.equal(out, torch.arange(4).repeat_interleave(4).float()[:, None, None].expand(-1, H, R))


def test_joined_rows_are_a_view_when_they_already_lie_together():
    x = torch.arange(24.0).reshape(12, 2)
    got = _joined([x[0:4], x[4:8], x[8:12]])
    assert got.data_ptr() == x.data_ptr() and torch.equal(got, x)
    other = _joined([x[4:8], x[0:4]])
    assert other.data_ptr() != x.data_ptr() and torch.equal(other, torch.cat([x[4:8], x[0:4]]))
