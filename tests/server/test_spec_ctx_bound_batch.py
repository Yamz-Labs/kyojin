"""the spec context bound (graph_spec.SPEC_MAX_CTX) in the batch engine: a stepped batched spec round whose verify rows would pass the verified context returns False
(the caller decodes the round plain), logged once per request and counted in stats spec_ctx_off; 0 = no bound. Interim safety: the 245K
Q27 spec text degenerated on the RTX while plain was right."""
import types

import pytest

pytest.importorskip("torch")
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402


def _eng(pos):
    eng = object.__new__(BatchGraphEngine)
    eng.stats = {}
    eng.pool = types.SimpleNamespace(sess={i: {"pos": p} for i, p in enumerate(pos)})
    slots = [types.SimpleNamespace(sid=i, s=types.SimpleNamespace(ids=[0] * p), dr=types.SimpleNamespace(depth=3)) for i, p in enumerate(pos)]
    return eng, slots


@pytest.mark.parametrize("bound,pos,want", [("100", [10, 97], True), ("100", [10, 96], False), ("0", [10, 10 ** 6], False),
                                            (None, [30717, 10], False), (None, [10 ** 6, 10], False)])
def test_past_spec_bound(monkeypatch, capsys, bound, pos, want):
    if bound is not None:                                               # None = the default 0 = no bound
        monkeypatch.setattr("kyojin_core.spec.graph_spec.SPEC_MAX_CTX", int(bound))
    eng, slots = _eng(pos)
    assert eng._past_spec_bound(slots, 4) is want
    assert eng._past_spec_bound(slots, 4) is want                       # second round of the same requests: no new log line
    log = capsys.readouterr().out
    assert log.count("spec off: ctx") == (1 if want else 0)
    assert eng.stats.get("spec_ctx_off", 0) == (1 if want else 0)


def test_step_batch_spec_runs_plain_past_the_bound(monkeypatch):
    monkeypatch.setattr("kyojin_core.spec.graph_spec.SPEC_MAX_CTX", 100)
    eng, slots = _eng([200, 10])
    eng._bs_no_fit = None
    assert eng._spec_round(slots) is None                           # returns before touching the batch state (no _bs / pool.g needed)
