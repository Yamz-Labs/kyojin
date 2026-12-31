# SPDX-License-Identifier: MIT
"""Multi-lane captured decode: every lane's engram reads are submitted before the first lane waits for its rows; the staged rows do not change."""
import types

import pytest

torch = pytest.importorskip("torch")

gd = pytest.importorskip("kyojin_core.backends.cuda.graph_decode")
from kyojin_core.engine.graph_decode_ops import Round  # noqa: E402

PARAMS = {"ngram": 3, "heads": 2, "mult": [3, 5, 7], "primes": [11, 13, 17, 19], "offs": [0, 16, 32, 48], "token_map": list(range(64)),
          "pad_id": 0, "head_dim": 4}


class Table:
    """the read-ahead contract of a row table: prefetch starts a read, rows waits for it"""

    def __init__(self, log, lane):
        self.log, self.lane = log, lane
        self.data = torch.randn(64, 4, generator=torch.Generator().manual_seed(0))

    def prefetch(self, ids):
        self.log.append(("submit", self.lane))

    def rows(self, ids):
        self.log.append(("wait", self.lane))
        return self.data[torch.as_tensor(ids)]


def lanes(log, n):
    out = []
    for lane in range(n):
        node = types.SimpleNamespace(block="engram", state="s", params=PARAMS, weights={"table": "t"})
        ex = types.SimpleNamespace(g=types.SimpleNamespace(nodes=[node]), state={"s": {}}, table=Table(log, lane))
        ex.w = lambda name, ex=ex: ex.table
        out.append(ex)
    return out


def staged(ex):
    return ex.state["s"]["_rows_T"][2]


def test_all_lanes_submit_before_the_first_wait_and_stage_the_same_rows():
    toks = torch.arange(1, 9)
    alone = lanes([], 4)
    for i, ex in enumerate(alone):
        gd._RowStage(ex, 2, "cpu")._prepare_engram(toks[2 * i:2 * i + 2])

    log = []
    exs = lanes(log, 4)
    round_ = types.SimpleNamespace(_estage=None, _stage=[gd._RowStage(ex, 2, "cpu") for ex in exs], execs=exs, rows=2, kind="batch", _ple_bufs={})
    Round._stage_rows(round_, toks)

    assert log == [("submit", i) for i in range(4)] + [("wait", i) for i in range(4)]
    for a, b in zip(alone, exs):
        assert all(torch.equal(x, y) for x, y in zip(staged(a), staged(b)))
