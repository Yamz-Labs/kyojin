# SPDX-License-Identifier: MIT
"""The host's side of the batched draft behind (no device): which rows it takes as fed, and when a round launches nothing"""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine.verify_ahead import DraftBehindMany  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from kyojin_core.spec.batch_runner import DeviceVerify  # noqa: E402
from kyojin_core.spec.heads.block_drafter import BlockDraftHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402


class _Head:
    OPS, _behind = "torch", None
    fed_behind = BlockDraftHead.fed_behind

    def __init__(self):
        self.fed, self.launched = [], 0

    def observe(self, st, taps, pos0=None):
        self.fed += taps[:, 0].tolist()
        st.n_ctx += int(taps.shape[0])

    def feed_together(self, sts, pieces):
        return []

    def draft_behind_many(self, sts, *a):
        self.launched += len(sts)


@pytest.mark.parametrize("pieces, fed", [
    ([[1, 2, 3]], []),                            # the rows the device kept: in already
    ([[1, 2]], [1, 2]),                           # the host kept fewer
    ([[1, 2], [9]], [1, 2, 9]),                   # ... and a plain round made up the count with another row
    ([[1, 2, 3], [9]], [1, 2, 3, 9])])
def test_only_the_round_fed_behind_is_taken_as_fed(pieces, fed):
    h, d = _Head(), ContextDrafter.__new__(ContextDrafter)
    d.head, d._pend, d._pend_n, d.ids, d._st = h, [], 0, list(range(11)), types.SimpleNamespace(n_ctx=10)
    h._many = DraftBehindMany([d._st], [10], lambda: [3], lambda: [[0], [13]], None, 0, 0, 3)
    for p in pieces:
        d.feed(torch.tensor([[float(x)] for x in p]))
    HO.flush_together([d])
    d.flush()
    assert h.fed == fed and d._st.n_ctx == 10 + sum(map(len, pieces))


class _Grammar:
    def verify(self, *a):
        return []


@pytest.mark.parametrize("drawn_on_host, drafts, launched", [(None, True, 4), (2, True, 0), (2, False, 3)])
def test_a_lane_drawn_on_the_host_that_drafts_stops_the_launch(monkeypatch, drawn_on_host, drafts, launched):
    from kyojin_core.spec import sampler
    monkeypatch.setattr(sampler, "may_draft", lambda p: p is None or drafts)
    h = _Head()
    drs = [types.SimpleNamespace(head=h, state=types.SimpleNamespace(n_ctx=4), ids=list(range(5))) for _ in range(4)]
    bc = types.SimpleNamespace(drafters=drs, rows=range(4), picks=[_Grammar() if i == drawn_on_host else None for i in range(4)])
    rows_of = {i: None if i == drawn_on_host else 4 * i for i in range(4)}
    DeviceVerify._draft_behind(types.SimpleNamespace(), bc, torch.zeros(16, 2), [0, 4, 8, 12], torch.zeros(4, 3, dtype=torch.long), [3] * 4,
                               torch.zeros(16, dtype=torch.long), rows_of)
    assert h.launched == launched
