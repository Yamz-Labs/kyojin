"""One observe / draft for every backend: the heads only differ by their array ops."""
import pytest

from kyojin_core.spec.heads.block_head import BlockHead
from kyojin_core.spec.heads.context_drafter import FixedDepthDrafter


class _G:
    states = {}


class _Ex:
    g = _G()

    def __init__(self, torch, vocab=None, log=None):
        self.torch, self.vocab, self.log, self.state = torch, vocab, log, None

    def run(self, **kw):
        if self.vocab:
            self.log.append(("draft", kw["tokens"].tolist(), kw["pos"].tolist()))
            return {"logits": self.torch.zeros(len(kw["pos"]), self.vocab)}
        self.log.append(("ctx", tuple(kw["hid"].shape), kw["pos"].tolist()))
        return {}


def test_one_observe_and_draft_for_every_backend():
    torch = pytest.importorskip("torch")
    V, log = 6, []
    w1, w2 = torch.zeros(2, V), torch.zeros(V, 2)
    w2[3, 0] = 1.0
    w1[0, :] = 1.0
    head = BlockHead(_Ex(torch, log=log), _Ex(torch, V, log), lambda k, sp: None, w1, w2, block=3, noise_id=5, window=4)
    assert isinstance(head, BlockHead)
    dr = FixedDepthDrafter(head)
    dr.reset([1, 2, 3, 4, 5, 6, 0])
    dr.feed(torch.zeros(6, 4))
    assert log[0] == ("ctx", (4, 4), [2, 3, 4, 5])                      # window cut keeps the last 4 rows
    assert dr.propose(2) == [3, 3]
    assert log[1] == ("draft", [0, 5, 5], [6, 7, 8])
    assert dr.propose(0) == []
