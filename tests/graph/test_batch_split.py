# SPDX-License-Identifier: MIT
"""Framework-free row split / gather shared by the MLX batched rounds and graph/batch.py (torch backends)."""
from kyojin_core.engine.batch_decode_ops import split_rows
from kyojin_core.engine.decode_plan import gather_rows


def test_split_rows_gives_each_lane_its_contiguous_block():
    assert split_rows([0, 1, 2, 3, 4, 5], 3, 2) == [[0, 1], [2, 3], [4, 5]]
    assert split_rows(range(4), 4, 1) == [range(0, 1), range(1, 2), range(2, 3), range(3, 4)]


def test_gather_rows_single_output_stacks_the_session_results():
    assert gather_rows([[1], [2, 3]], 1, False, lambda parts: sum(parts, [])) == [1, 2, 3]


def test_gather_rows_multi_output_stacks_each_output_separately():
    res = [("a0", "b0"), ("a1", "b1")]
    assert gather_rows(res, 2, True, "+".join) == ("a0+a1", "b0+b1")


def test_the_longest_run_of_one_row_lanes():
    from kyojin_core.graph.batch import one_row_run
    assert one_row_run([(0, 1), (1, 2), (2, 9)]) == (0, 2)
    assert one_row_run([(0, 1), (1, 9), (9, 10), (10, 11), (11, 12), (12, 20)]) == (2, 5)
    assert one_row_run([(0, 1), (1, 9), (9, 10)]) is None and one_row_run([]) is None


def test_the_one_row_lanes_of_a_ragged_pass_share_one_call():
    import numpy as np
    from kyojin_core.graph.batch import split_lanes
    calls = []

    class Be:
        _cur_pos = None

        def attn_gqa(self, q, pos, allow, state):
            calls.append(("one", len(q)))
            state.append(len(q))
            return q * 2

        def hook(self, q, pos, allow, states, rows):
            if refuse:
                return None
            calls.append(("many", len(q), rows, self._batch_pos.tolist()))
            for s in states:
                s.append(1)
            return q * 2

    be, x, pos = Be(), np.arange(18.0).reshape(9, 2), np.arange(9)
    ranges, states = [(0, 3), (3, 4), (4, 5), (5, 6), (6, 9)], [[] for _ in range(5)]
    refuse = False
    res = split_lanes(be, "attn_gqa", be.hook, [x, pos, None], {}, ranges, 9, pos, states, (1, 4))
    assert np.array_equal(np.concatenate(res), x * 2) and states == [[3], [1], [1], [1], [3]]
    assert calls == [("many", 3, 1, [3, 4, 5]), ("one", 3), ("one", 3)]
    refuse = True
    assert split_lanes(be, "attn_gqa", be.hook, [x, pos, None], {}, ranges, 9, pos, states, (1, 4)) is None
    refuse = False
    assert split_lanes(be, "attn_gqa", be.hook, [x, pos, [1] * 5], {}, ranges, 9, pos, states, (1, 4)) is None      # a per-session value
    assert states == [[3], [1], [1], [1], [3]]


def test_a_convolution_over_n_sessions_reads_no_position_from_the_card():
    import types
    import pytest
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import conv_ring as CR, poshint
    reads, pos = [], torch.tensor([7, 3, 9])
    states = [{"spec": {"channels": 8}} for _ in range(2)]
    be, listed = types.SimpleNamespace(), poshint._listed
    poshint._listed = lambda x: reads.append(1) or listed(x)
    prev = poshint.enter(be, pos)
    try:
        for off in (0, 4) * 3:
            assert CR.batch_ring_table(torch, states, off, pos[1:3], "cpu", False) is not None
    finally:
        poshint.leave(be, prev)
        poshint._listed = listed
    assert len(reads) == 1 and [s["p"] for s in states] == [{0: 4, 4: 4}, {0: 10, 4: 10}]


def test_a_new_ring_table_is_sent_without_draining_the_queue():
    """a prompt pass whose sessions changed builds one table per convolution: a blocking upload waited for the card at each (75 ms a pass, 168 convolutions)"""
    import pytest
    torch = pytest.importorskip("torch")
    sent = []

    class Host:
        def __init__(self, t):
            self.t = t

        def to(self, dev, non_blocking=False):
            sent.append(non_blocking)
            return self.t.to(dev)

    class Lib:
        float32, int64 = torch.float32, torch.int64

        @staticmethod
        def tensor(v, dtype=None, **kw):
            assert "device" not in kw                                  # tensor(.., device=card) copies and waits
            return Host(torch.tensor(v, dtype=dtype))
    from kyojin_core.graph import conv_ring as CR
    states = [{"ring": torch.zeros(16, 8), "p": {}} for _ in range(3)]
    r0, ptrs = CR.batch_ring_table(Lib, states, 4, torch.tensor([5, 6, 7]), "cpu", False)
    assert sent == [True] and ptrs.tolist() == [st["ring"].data_ptr() + 16 for st in states] and [st["p"][4] for st in states] == [6, 7, 8]
    CR.batch_ring_table(Lib, states, 4, torch.tensor([6, 7, 8]), "cpu", False)
    assert sent == [True]                                              # the same sessions: kept
