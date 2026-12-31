"""BatchGraphEngine._init_slot_dr: when batched spec cannot run at all (no head bound, backend not capture-safe, flags), the slot decodes plain as
before but the cause is named (/v1/stats batch_spec_off, status()['batch_spec_off'], one log line per reason) so a 4u run with drafts=0
is diagnosed from its log; SessionPool._batch_spec_why mirrors _batch_spec_ok."""
import collections
from types import SimpleNamespace

from kyojin_core.engine.state_iface import DecoderDiskState

from kyojin_core.graph.sessions import SessionPool
import pytest

pytest.importorskip("torch")
from kyojin_core.server.batch_engine import BatchGraphEngine as BatchEngine, _Slot


def engine(pool):
    eng = object.__new__(BatchEngine)
    eng.stats = collections.Counter()
    eng.pool = pool
    eng.batch_spec_off_why = None
    return eng


def slot():
    sl = object.__new__(_Slot)
    sl.sid, sl.pick = 7, None
    return sl


def test_no_head_is_named(capsys):
    pool = SimpleNamespace(sess={7: {}}, spec_head=None, _batch_spec_ok=lambda: True, decoder=lambda sid: DecoderDiskState())
    eng = engine(pool)
    eng._init_slot_dr(slot())
    eng._init_slot_dr(slot())
    assert eng.stats["batch_spec_off"] == 2 and eng.stats["batch_spec_no_drafter"] == 0
    assert "no draft head bound" in eng.batch_spec_off_why
    assert capsys.readouterr().out.count("batched spec off") == 1          # once per reason


def test_backend_reason_comes_from_the_pool(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    sp = object.__new__(SessionPool)
    sp.be = SimpleNamespace(capture_safe=lambda: False)
    sp.dev = "cpu"
    why = sp._batch_spec_why()
    assert "not capture-safe" in why and sp._batch_spec_ok() is False
    eng = engine(SimpleNamespace(sess={7: {}}, spec_head=(lambda: None, ["t"]), _batch_spec_ok=sp._batch_spec_ok, _batch_spec_why=sp._batch_spec_why, decoder=lambda sid: DecoderDiskState()))
    eng._init_slot_dr(slot())
    assert eng.batch_spec_off_why == why and eng.stats["batch_spec_off"] == 1
