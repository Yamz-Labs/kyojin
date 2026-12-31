# SPDX-License-Identifier: MIT
"""spec/batch_runner.DeviceVerify.run_rows: the batched verify pass runs under head_pick(pick_window(picks)), so graph/head_screen may serve it."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.batch_runner import DeviceVerify  # noqa: E402
from kyojin_core.spec.batch_spec import DeviceRows  # noqa: E402
from kyojin_core.spec.sampler import HEAD_TOPK  # noqa: E402
from kyojin_core.spec.state_iface import head_topk, head_window, in_head_pick  # noqa: E402

V = 16


def _pick(**kw):
    sp = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005, constraint=None, penalized=False)
    return _Picker(SimpleNamespace(**{**sp, **kw}))


class _Picker:
    def __init__(self, sp):
        self.sp = sp

    def __call__(self, logits):
        return 0


def _seen(monkeypatch, picks, depth=3, omit_picks=False):
    """(in_head_pick, window, top-k) inside the verify pass of one round over len(picks) lanes"""
    from kyojin_core.spec import sampler
    monkeypatch.setattr(sampler, "target_row", lambda logits, drafts, pick, bits: torch.zeros(len(drafts) + 1, dtype=torch.long))
    N, seen = len(picks), []

    class Graph:
        def run(self, toks, p0s, ks=None):
            seen.append((in_head_pick(), head_window(), head_topk()))
            return torch.zeros(int(toks.numel()), V)

        def outputs(self):
            return {"hn": torch.zeros(N * (depth + 1), 4)}

    bd = SimpleNamespace(run=lambda pend: torch.zeros((N, depth), dtype=torch.long))
    ver = DeviceVerify([None] * N, bd, lambda ks: (Graph(), depth + 1, False), torch.zeros((N, 1), dtype=torch.long),
                       torch.zeros((N, 1), dtype=torch.long), ["hn"])
    ver.bc = DeviceRows(range(N), [None] * N, [0] * N, [1] * N, picks=None if omit_picks else picks)
    ver.run_rows([[1] + [0] * depth for _ in range(N)])
    assert len(seen) == 1 and not in_head_pick()
    return seen[0]


@pytest.mark.parametrize("picks, window, topk", [
    ([None, None], 0.0, 0),                                              # greedy
    ([None, _pick()], 6.0, 0),                                           # min_p 0.005
    ([_pick(temperature=1.5), _pick()], 8.0, 0),                         # the widest lane wins
    ([None, _pick(top_k=20, top_p=0.95, min_p=0.0)], 0.0, HEAD_TOPK),    # top-k
])
def test_bounded_lanes_screen_the_verify_pass(monkeypatch, picks, window, topk):
    assert _seen(monkeypatch, picks) == (True, window, topk)


@pytest.mark.parametrize("full", [
    _pick(min_p=0.0),                                                    # min_p 0, top_k 0: the whole distribution
    _pick(penalized=True),
    _pick(constraint=object()),                                          # grammar
    lambda logits: 0,                                                    # a picker that states no law (logprobs and any other full-row reader)
], ids=["no_bound", "penalty", "grammar", "no_law"])
def test_one_lane_that_reads_the_full_row_keeps_the_full_head(monkeypatch, full):
    assert _seen(monkeypatch, [None, _pick(), full]) == (False, 0.0, 0)


def test_missing_pickers_keep_the_full_head(monkeypatch):
    """a round whose caller named no pickers: nothing says who reads the rows"""
    assert _seen(monkeypatch, [None, None]) == (True, 0.0, 0)
    assert _seen(monkeypatch, [None, None], omit_picks=True) == (False, 0.0, 0)


def test_a_one_row_pass_keeps_the_head_of_the_plain_round(monkeypatch):
    """its graph is the plain round's, run without head_pick: another capture key would rebuild that program at every change of round kind"""
    assert _seen(monkeypatch, [None, None], depth=0) == (False, 0.0, 0)


def test_a_pass_wider_than_max_rows_keeps_the_full_head_key(monkeypatch):
    """past head_screen.max_rows() the head stays full anyway, so head_pick must not split the graph cache key"""
    from kyojin_core.graph import head_screen
    for most, wide in ((8, (False, 0.0, 0)), (16, (True, 0.0, 0))):
        monkeypatch.setattr(head_screen, "max_rows", lambda: most)
        assert _seen(monkeypatch, [None, None, None], depth=3) == wide              # 3 * 4 = 12 rows
        assert _seen(monkeypatch, [None, None], depth=3) == (True, 0.0, 0)          # 2 * 4 = 8 rows
