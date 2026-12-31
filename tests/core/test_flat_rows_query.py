# SPDX-License-Identifier: MIT
"""graph/flat_rows.query_positions: the grid rows that exist keep their position, the others say -1"""
import pytest

from kyojin_core.graph.flat_rows import lane_positions, layout, query_positions


def test_rows_past_a_sessions_drafts_and_free_lanes_do_not_exist():
    ks, M, lanes = [2, 0, 3], 5, 4
    gp = lane_positions([10, 20, 30], M, lanes)
    q = query_positions(ks, gp, M)
    assert q == [10, 11, 12, -1, -1, 20, -1, -1, -1, -1, 30, 31, 32, 33, -1, -1, -1, -1, -1, -1]
    _, fi, offs = layout(ks, M, 16, lanes)
    assert all(q[g] == gp[g] for g in fi[:offs[-1]])               # every flat row reads a grid row that is computed


def test_the_op_stack_of_a_backend_reads_the_query_positions_of_its_owner():
    pytest.importorskip("torch")
    from kyojin_core.backends.torch_device import RUN_CONTEXT
    assert "_query_pos" in RUN_CONTEXT
