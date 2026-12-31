"""A cancelled reply on the MLX wave keeps its prefix state (the client's next turn has the same history), as on torch: a snapshot of the lane's rows
and its prompt's disk checkpoint. Only a whole state whose rows are the tokens the lane names, from the shortest reusable prefix on."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends.lane_store_mlx import MlxLaneStore  # noqa: E402
from kyojin_core.backends.mlx_state import _Lane  # noqa: E402
from kyojin_core.engine.lane_ops import park_lane  # noqa: E402

NS = ("ns",)


def _park(monkeypatch, *, rows=40, fed=40, half=0, reason="cancelled", in_flight=None, pc_min=8):
    """one batch lane leaves the wave for `reason` -> (snapshots taken, disk checkpoints written)"""
    monkeypatch.setenv("KYOJIN_PC_MIN", str(pc_min))
    saved, flushed = [], []
    engine = SimpleNamespace(pc_on=True, disk=object(), _save_snap=lambda ids, snap, tail, ns: saved.append((list(ids), snap, ns)),
                             _disk_flush=flushed.append)
    ln = _Lane(SimpleNamespace(n=rows, half_read=half, ex=None, snapshot=lambda: "state"))
    ln.fed, ln.fed_ns, ln.disk_pending = list(range(fed)), NS, "checkpoint"
    h = SimpleNamespace(engine=engine, ME=SimpleNamespace(_pc_ns=lambda: NS), lanes=[ln], idle=[], _pipe=None)
    if in_flight is not None:                                        # a step launched ahead reads this token: the state already holds its row
        h._pipe, ln.ahead = ([ln], "am"), in_flight
        monkeypatch.setattr("kyojin_core.engine.runtime_iface.get_runtime", lambda _n: SimpleNamespace(materialize=lambda _a: None))
    store = MlxLaneStore(h)
    h.lane_store_for = lambda _ln: store
    park_lane(h, ln, reason)
    assert h.lanes == [] and h.idle == [ln] and ln.fed == [] and ln.disk_pending is None
    return saved, flushed


def test_cancelled_reply_keeps_its_state(monkeypatch):
    saved, flushed = _park(monkeypatch)
    assert saved == [(list(range(40)), "state", NS)] and flushed == ["checkpoint"]


def test_cancelled_with_a_step_in_flight_keeps_its_token_too(monkeypatch):
    saved, _ = _park(monkeypatch, rows=41, fed=40, in_flight=99)
    assert saved == [([*range(40), 99], "state", NS)]


@pytest.mark.parametrize("why", [dict(rows=48),                    # rows of a pass that never completed
                                 dict(half=4),                     # a half read prompt
                                 dict(rows=7, fed=7),              # shorter than any reusable prefix
                                 dict(reason="error"), dict(reason="memory")])
def test_nothing_is_kept(monkeypatch, why):
    assert _park(monkeypatch, **why) == ([], [])
