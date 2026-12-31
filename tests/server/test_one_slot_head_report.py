"""One slot without a warm-up: the pack's draft head binds with the session's decoder, so the engine makes it before the fast path report
(it used to print "draft head: none bound" on a server that then drafted every request)."""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
from kyojin_core.server import engine as engine_mod  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402


def _engine(nslots, spec_head=None, gspec=None):
    eng = object.__new__(BatchGraphEngine)
    eng.nslots, eng.sid, made = nslots, 0, []
    sess = {"gspec": gspec}

    def decoder(sid):
        made.append(sid)
        sess["gspec"] = object()
        return sess["gspec"]
    eng.pool = SimpleNamespace(sess={0: sess}, spec_head=spec_head, decoder=decoder)
    eng.log = lambda *a: None
    return eng, made


@pytest.fixture(autouse=True)
def _no_report(monkeypatch):
    monkeypatch.setattr(engine_mod.Engine, "_say_paths", lambda self: None)


def test_one_slot_binds_the_session_decoder_before_the_report():
    eng, made = _engine(1)
    eng._say_paths()
    assert made == [0]


@pytest.mark.parametrize("kw", [dict(nslots=4), dict(nslots=1, spec_head=(lambda: None, ["t"])), dict(nslots=1, gspec=object())])
def test_nothing_to_bind(kw):
    eng, made = _engine(**kw)
    eng._say_paths()
    assert made == []


def test_a_head_that_does_not_bind_never_stops_the_server():
    eng, _ = _engine(1)

    def boom(sid):
        raise RuntimeError("no memory")
    eng.pool.decoder = boom
    said = []
    eng.log = said.append
    eng._say_paths()
    assert "no memory" in said[0]
