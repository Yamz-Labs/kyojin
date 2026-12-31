# SPDX-License-Identifier: MIT
"""The verify rows of a seeded request on a lazy array library are drawn on the device by the rule of its plain draws: same uniforms, same tokens as
the host rule, a doubtful round redrawn on the host."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402

V, K = 9000, 6          # over two CDF blocks
LAWS = [dict(temperature=1.0, top_p=0.95, top_k=64), dict(temperature=0.7, top_k=8), dict(temperature=1.3, top_p=0.9, min_p=0.02, top_k=40),
        dict(temperature=1.0, top_p=0.8)]


def _logits(seed: int, rows: int = K + 1):
    x = np.random.default_rng(seed).normal(size=(rows, V)).astype(np.float32)
    x[:, seed % V:seed % V + 30] += 6.0
    return mx.array(x)


def _pick(law, seed):
    return S.make_pick(Sampling(seed=seed, **law))


def _drawn(logits, d, pick, at):
    """the target rows as a round reads them: the device draw, or the redraw where the device says it is in doubt"""
    late = []
    row = S.target_row(logits, d, pick, late, at)
    assert row is not None and len(late) == 1
    bad, redo = late[0]
    return (redo() if bool(bad) else row).tolist(), bool(bad)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("at", [None, [0, 1, 2, 1, 2, 3, 2]])          # a chain, a draft tree's depths
def test_device_rows_are_the_host_rows(law, at):
    doubts = 0
    for trial in range(12):
        x, d = _logits(17 * trial + 3), [1] * K
        a, b = _pick(law, trial), _pick(law, trial)
        want = S.host_row(x, d, a, at)
        got, bad = _drawn(x, d, b, at)
        doubts += bad
        assert got[:len(want)] == want and len(got) == K + 1
        # a draft equal to the draw goes on: the chain is walked as far as the drafts are the target's own tokens
        if at is None:
            full = _drawn(x, got[:K], b, None)[0]
            again = S.host_row(x, got[:K], a, None)
            assert full[:len(again)] == again and again[:len(want)] == want
    assert doubts < 12 or "top_k" not in law                              # the usual law is drawn on the device


def test_the_position_keeps_its_uniform_and_the_plain_draw_agrees():
    law = LAWS[0]
    x = _logits(5)
    a, b = _pick(law, 99), _pick(law, 99)
    row = _drawn(x, [0] * K, a, None)[0]
    plain = [b(x[j:j + 1]) for j in range(K + 1)]                         # one plain draw a position
    assert row == plain
    a.took(3)
    assert _drawn(x[3:], [0] * (K - 3), a, None)[0] == row[3:]


def test_a_doubtful_round_is_redrawn_on_the_host(monkeypatch):
    monkeypatch.setattr(S, "EDGE", 2.0)                                    # every row is "near a boundary"
    x = _logits(11)
    a, b = _pick(LAWS[0], 1), _pick(LAWS[0], 1)
    want = S.host_row(x, [1] * K, a, None)
    got, bad = _drawn(x, [1] * K, b, None)
    assert bad and got[:len(want)] == want and got[len(want):] == [-1] * (K + 1 - len(want))


def test_the_round_of_lanes_reads_the_seeded_rows():
    law = LAWS[0]
    xs = [_logits(21), _logits(22)]
    picks, twins = [_pick(law, 1), _pick(law, 2)], [_pick(law, 1), _pick(law, 2)]
    lists = [[5] + [1] * K, [7] + [1] * K]
    got = S.SampledRows(picks).round(xs, lists)
    for j in range(2):
        want = S.host_row(xs[j], lists[j][1:], twins[j])
        assert got[j][:len(want)] == want


def test_a_penalized_request_stays_on_the_host():
    pk = S.make_pick(Sampling(seed=1, frequency_penalty=0.5))
    assert pk.penalized and S.target_row(_logits(1), [1] * K, pk, []) is None


def test_lanes_of_one_cut_share_a_pass(monkeypatch):
    """a pass a lane costs more than the host rule from 4 lanes on; temperatures and top_p stay each lane's own, a doubt redraws its lane alone"""
    laws = [dict(temperature=t, top_p=p, top_k=64) for t, p in ((1.0, 0.95), (0.6, 0.8), (1.4, 0.97))] + [dict(temperature=1.0)]
    xs = [_logits(31 + j, 2 + j) for j in range(4)]
    lists = [[5] + [1] * (1 + j) for j in range(4)]
    passes, one = [], S._uniform_rows
    monkeypatch.setattr(S, "_uniform_rows", lambda jobs: passes.append(len(jobs)) or one(jobs))
    got = S.SampledRows([_pick(law, j) for j, law in enumerate(laws)]).round(xs, lists)
    assert sorted(passes) == [1, 3]
    for j, law in enumerate(laws):
        want = S.host_row(xs[j], lists[j][1:], _pick(law, j))
        assert got[j][:len(want)] == want
