"""k-pool indexer dense allow mask (T > 1 rows: prefill / eager verify): the vectorized build (PoolRows.to_dense_mask, no host sync)."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph.qsa_allow import PoolRows


def test_kpool_allow_tail_and_blocks():
    pos = torch.tensor([5, 6, 7, 8])
    order = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]])
    take = torch.tensor([[True, False], [True, True], [False, False], [True, False]])
    a = PoolRows(order, take, pos, 4, True, 9).to_dense_mask()
    want = torch.zeros(4, 9, dtype=torch.bool)
    want[0, 0:4] = True; want[0, 4:6] = True                                  # block 0 + tail 4..5
    want[1, 0:7] = True                                                       # block 0 + its own block up to itself
    want[2, 4:8] = True                                                       # no block, tail 4..7
    want[3, 4:8] = True; want[3, 8:9] = True                                  # block 1 + tail 8
    assert torch.equal(a, want)
    b = PoolRows(order[:, :0], take[:, :0], pos, 4, False, 9).to_dense_mask()              # select_tail off: the tail starts after the last full block end
    want = torch.zeros(4, 9, dtype=torch.bool)
    for t, p in enumerate(pos.tolist()):
        want[t, p - ((p + 1) % 4) + 1:p + 1] = True
    assert torch.equal(b, want)
