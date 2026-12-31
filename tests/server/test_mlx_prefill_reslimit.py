"""A Metal buffer resource limit in a prompt pass (alone or mixed with decode rows): the pass is never run again in place. The layer states take the
rows while the graph is built and st.n only moves after the eval, so a retry would read them twice. The lanes end with the exact Metal message, their
states are emptied and nothing of them is kept."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends.lane_store_mlx import MlxLaneStore  # noqa: E402
from kyojin_core.backends.mlx_state import _Lane  # noqa: E402
from kyojin_core.engine.lane_ops import park_lane  # noqa: E402
from tests.server.test_mlx_batch_reslimit import LIMIT, _host  # noqa: E402


class _St:
    """a lane state as the stepper's: one layer that holds its rows, `n` rows counted once the pass is evaluated"""

    def __init__(self):
        self.n, self.fails = 0, 0                    # fails: how many of the next passes raise, the rows already taken
        new_state = lambda *_: {"rows": []}
        self.ex = SimpleNamespace(state={"kv": new_state()}, new_state=new_state, g=SimpleNamespace(states={"kv": None}), vision=None, rope_delta=0)

    @property
    def rows(self) -> list:
        return self.ex.state["kv"]["rows"]

    def take_rows(self, part):
        self.rows.extend(part)

    def prefill(self, part):
        self.take_rows(part)
        if self.fails:
            self.fails -= 1
            raise LIMIT
        self.n += len(part)
        return "ok"

    def snapshot(self):
        return list(self.rows)


def _wave(monkeypatch, nfed):
    """the fake wave of test_mlx_batch_reslimit with real lanes that leave by the real park_lane; h.saved = the snapshots taken"""
    monkeypatch.setattr("kyojin_core.backends.mlx_memory.CACHE_GOV", False)
    h = _host(monkeypatch, nfed, [])
    h._flush_pipe = lambda: None
    h._C = lambda: 64
    h._pf_gate = SimpleNamespace()
    h.saved = []
    h.engine.pc_on, h.engine.disk = True, None
    h.engine._save_snap = lambda ids, *_: h.saved.append(list(ids))
    h.lanes.remove = lambda ln: h.lanes.pop(next(k for k, v in h.lanes.items() if v is ln))
    store = MlxLaneStore(h)
    h.lane_store_for = lambda _ln: store
    h._leave = lambda ln, r, extra: h.left.append((ln, r, park_lane(h, ln, r, extra)))
    for i, n in enumerate(nfed):
        ln = _Lane(_St())
        ln.st.prefill(list(range(n)))
        ln.fed, ln.pos, ln.s = list(range(n)), n, SimpleNamespace(ids=list(range(n + 8)), vl=None, max_new=9, n_gen=0)
        h.lanes[i] = ln
    return h, store


def _check_ended(h, lanes):
    assert [ln for ln, _, _ in h.left] == lanes and {r for _, r, _ in h.left} == {"error"}
    assert all(x["error"].startswith("Metal buffer resource limit exceeded") and "KYOJIN_MEM_BUDGET_GIB" not in x["error"] for _, _, x in h.left)
    assert all(ln.st.rows == [] and ln.st.n == 0 and ln.fed == [] for ln in lanes)          # the half written rows are gone
    assert h.saved == [] and not h.lanes and h.idle == lanes and h.freed == [1]            # never cached; the lanes are free again


def test_prefill_is_not_run_again(monkeypatch):
    h, store = _wave(monkeypatch, [40])
    ln = h.lanes[0]
    ln.st.fails = 1                                                                         # a second pass would succeed, on rows read twice
    assert store.prefill(ln, ln.s.ids[40:], None) is None
    _check_ended(h, [ln])
    prompt = list(range(48))
    assert ln.st.prefill(prompt) == "ok" and ln.st.rows == prompt and ln.st.n == 48        # the lane's next request reads its prompt once


@pytest.mark.parametrize("n_dec", [0, 1])
def test_mixed_pass_is_not_run_again(monkeypatch, n_dec):
    h, store = _wave(monkeypatch, [10, 20])
    lanes = list(h.lanes.values())
    calls = []

    def batch_prefill(sts, parts, head, **_):
        calls.append(len(sts))
        for st, part in zip(sts, parts):
            st.take_rows(part)
        if len(calls) == 1:
            raise LIMIT
        return [7] * len(head), None

    h.BD.batch_prefill = batch_prefill
    assert store.mixed(lanes, [[1], [2, 3]], [0, 1], n_dec) is None
    assert calls == [2]
    _check_ended(h, lanes)
