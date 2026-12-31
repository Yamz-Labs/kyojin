"""Host waits of the sparse-attention selections: a counter on every call that makes the host wait for a device value (a scalar read, a nonzero, a
copy to the host). The selections keep their ids in fixed-size device buffers with a device-side count, so the counter must stay at 0.
On a GPU the driver-level guard (torch.cuda sync debug mode "error") runs over the same paths."""
import contextlib

import pytest

torch = pytest.importorskip("torch")
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from kyojin_core.backends import kpool_pf as KP  # noqa: E402
from kyojin_core.graph import poshint  # noqa: E402
from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402

GPU = torch.cuda.is_available()
DEV = "cuda" if GPU else "cpu"
WAITS = ("_local_scalar_dense", "nonzero", "masked_select", "equal", "unique")


class HostWaits(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split("::")[-1]
        if name in WAITS or (name == "_to_copy" and str((kwargs or {}).get("device", DEV)).startswith("cpu") and args[0].is_cuda):
            self.seen.append(name)
        return func(*args, **(kwargs or {}))


@contextlib.contextmanager
def no_waits():
    old = torch.cuda.get_sync_debug_mode() if GPU else None
    with HostWaits() as h:
        if GPU:
            torch.cuda.set_sync_debug_mode("error")
        try:
            yield h
        finally:
            if GPU:
                torch.cuda.set_sync_debug_mode(old)
    assert h.seen == []


def test_the_counter_counts():
    x = torch.arange(8, device=DEV)
    with HostWaits() as h:
        x.max().item(), x.nonzero(), bool((x > 3).any()), x.tolist()
    assert len(h.seen) >= 3


def _pool_scores(T, P, k, ties):
    g = torch.Generator(device=DEV).manual_seed(P)
    n_tot = P * k
    pos = torch.arange(n_tot - T, n_tot, device=DEV)
    sc = torch.randn(T, P, device=DEV, generator=g)
    sc = torch.round(sc * 4) / 4 if ties else sc
    return sc.masked_fill(~(torch.arange(P, device=DEV)[None] * k + k - 1 < pos[:, None]), float("-inf")), pos, n_tot


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("P", [1024, 8192])
def test_block_selection_and_its_key_lists(P, ties):
    T, k, n = 40, 4, 127
    sc, pos, n_tot = _pool_scores(T, P, k, ties)
    KP.top_set(sc, n), PoolRows(*KP.topn(sc, 8)[1:], pos, k, True, n_tot).key_lists()                # builds and first launches
    with no_waits():
        ids = KP.top_set(sc, n)
        KP.top_order(sc, n)
        sel = PoolRows(ids, ids >= 0, pos, k, True, n_tot)
        lists, cnt = sel.key_lists()
        width = sel.row_width()
    assert lists.shape == (T, width) and int(cnt.max()) <= width
    assert torch.equal((lists >= 0).sum(1).to(cnt.dtype), cnt)


def test_the_nodes_of_a_pass_never_read_its_positions():
    """what the stores ask per layer (last row, a session's rows, the largest) comes from the pass's one host copy (graph/poshint)"""
    be, pos = type("Be", (), {})(), torch.arange(5000, 5064, device=DEV)
    prev = poshint.enter(be, pos)
    try:
        with no_waits():
            for _ in range(4):
                got = poshint.host_pos0(be, pos), poshint.host_pos(pos.reshape(-1), -1), poshint.host_pos(pos[8:16], -1), poshint.host_max(pos)
    finally:
        poshint.leave(be, prev)
    assert got == (5000, 5063, 5015, 5063)
