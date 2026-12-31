"""GraphSpec.generate(cached > 0) when the drafter refuses the prefix (reuse_prefix False after the pool's can_spec_prefix said yes):
never RuntimeError('graph spec: drafter cannot reuse prefix at cached=N'). It used to re-read the whole prompt (offset 0, states + drafter
reset); now the trunk keeps its hit and the head restarts on the suffix (cold head resume, tests/spec/test_spec_cold_resume.py)."""
import pytest

pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as GS  # noqa: E402


class _Stop(Exception):
    pass


class _Dr:
    def __init__(self, ok):
        self.ok, self.resets, self.reuse = ok, [], []

    def reset(self, ids):
        self.resets.append(len(ids))

    def reuse_prefix(self, ids, cached):
        self.reuse.append(cached)
        return self.ok


def _gs(dr, monkeypatch):
    g = object.__new__(GS.GraphSpec)
    g.ex = type("E", (), {"state": {}})()
    g.dr, g._used, g.conf, g.pcap, g.vdepth, g.graph = dr, True, False, 0, 1, False
    monkeypatch.setattr(GS, "arm_states", lambda *a, **k: None)
    resets = []
    monkeypatch.setattr(GS, "reset_states", lambda st: resets.append(1))

    def prefill(ids, **kw):
        g.seen = kw["offset"]
        raise _Stop
    g.prefill = prefill
    g.resets = resets
    return g


def test_refused_prefix_keeps_the_hit_with_a_cold_head(monkeypatch):
    dr = _Dr(False)
    g = _gs(dr, monkeypatch)
    with pytest.raises(_Stop):
        g.generate(list(range(50)), 4, (), cached=41)
    assert g.seen == 41 and dr.reuse == [41] and dr.resets == [9] and g.resets == []     # trunk states kept, head reset on rows 41 .. 49
    assert g._hb == 41


def test_accepted_prefix_keeps_the_offset(monkeypatch):
    dr = _Dr(True)
    g = _gs(dr, monkeypatch)
    with pytest.raises(_Stop):
        g.generate(list(range(50)), 4, (), cached=41)
    assert g.seen == 41 and dr.resets == [] and g.resets == []
