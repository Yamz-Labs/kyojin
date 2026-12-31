"""Break-even gate telemetry: per-width snapshot, one reason per plain round of the MLX lanes, and the timeline's route labels."""
import importlib.util
import json
import os
from types import SimpleNamespace as NS

from kyojin_core.spec.policy import BreakEvenGate


def test_snapshot_holds_prices_acceptance_and_counters():
    g = BreakEvenGate()
    assert g.snapshot() == {}
    g.note(4, "plain.no_head")                                    # a width no gate has judged yet still reports
    assert g.snapshot()["4"]["reasons"] == {"no_head": 1} and "state" not in g.snapshot()["4"]
    g.plain(4, 96.0, True)
    g.plain(4, 96.0, False)
    g.plain(4, 96.0, None)
    g.observe(4, True, 8, 12, 0.120, True)
    g.observe(4, True, 8, 12, 0.500, False)                       # a capture in the round: counted, not priced
    g.took(4, 3, 2)
    d = g.snapshot()["4"]
    assert (d["state"], d["pms"], d["sms"], d["gain"], d["spec_round_ms"]) == ("on", 24.0, 15.0, 1.6, 120.0)
    assert (d["plain_priced"], d["plain_unpriced"], d["plain_warming"]) == (1, 1, 1)
    assert (d["spec_rounds"], d["spec_unsteady"], d["acceptance"]) == (1, 1, 0.6667)
    g.plain(4, 230.0, True)                                       # a slow priced round is visible
    assert g.snapshot()["4"]["plain_priced_slow"] == 1
    g.plain(2, 10.0, True, greedy=False)
    assert list(g.snapshot()) == ["2 sampled", "4"]
    json.dumps(g.snapshot())


def test_every_plain_round_of_the_lanes_gets_one_reason():
    from kyojin_core.backends.lane_store_mlx import MlxLaneStore
    engine = NS()
    store = MlxLaneStore(NS(engine=engine, spec=True))
    dec = [NS(dr=None, pk=None), NS(dr=None, pk=None)]
    assert not store.spec_ok(dec)
    store.plain_ran(dec, 50.0)
    store.plain_ran(dec, 50.0)                                    # no spec round tried since
    store.host.spec = False
    store.spec_ok(dec)
    store.plain_ran(dec, 50.0)
    d = engine._batch_gates["be"].snapshot()["2"]
    assert d["reasons"] == {"no_head": 1, "not_attempted": 1, "disabled": 1}
    assert "plain_priced" not in d                                # no gate asked for these rounds: not priced


def test_route_of_a_slow_plain_round_is_not_called_capture_without_one():
    path = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "serve_timeline.py")
    spec = importlib.util.spec_from_file_location("serve_timeline", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.decode_route(1.0, 0.096, [], [], []) == "graph"
    assert m.decode_route(1.0, 0.230, [], [], []) == "slow"
    assert m.decode_route(1.0, 0.230, [], [1.1], []) == "capture"
    assert m.decode_route(1.0, 0.230, [], [], [1.1]) == "new program"
    assert m.decode_route(1.0, 0.230, [1.1], [1.1], []) == "eager"
