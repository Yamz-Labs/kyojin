# SPDX-License-Identifier: MIT
"""generic expert placement: the host expert set is spread over the index range, bounded, and empty for a zero fraction"""
import pytest
pytest.importorskip("torch")
from kyojin_core.backends.foreign_quant_kernels import _host_split_ids


def test_split_ids_spread_and_bounded():
    assert _host_split_ids(256, 0.0) == []
    ids = _host_split_ids(256, 0.125)
    assert len(ids) == 32 and ids == sorted(set(ids)) and ids[0] == 0 and ids[-1] < 256
    assert max(b - a for a, b in zip(ids, ids[1:])) <= 9
    assert len(_host_split_ids(8, 5.0)) <= 7                      # never every expert
    assert _host_split_ids(1, 0.5) == []
