"""A host copy of a live recurrent state rides a side stream; the stream that keeps prefilling (writing that state in place) must wait for the
copy's event, else the snapshot is torn (Strix fn exact-repeat 32K: degraded answer / hipErrorIllegalAddress). Stream-order check with fakes (no GPU)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import state_iface as si  # noqa: E402


class _Stream:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def wait_stream(self, o):
        self.log.append((self.name, "wait_stream", o.name))

    def wait_event(self, ev):
        self.log.append((self.name, "wait_event", ev.stream))

    def __enter__(self):
        self.log.append((self.name, "enter"))
        return self

    def __exit__(self, *a):
        self.log.append((self.name, "exit"))


class _Event:
    def __init__(self, device=None):
        self.stream = None

    def record(self, s):
        self.stream = s.name
        s.log.append((s.name, "record"))

    def synchronize(self):
        pass


def _streams(monkeypatch):
    log = []
    main, side = _Stream(log, "main"), _Stream(log, "side")
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory=False, **k: real_empty(*a, **k))
    monkeypatch.setattr(torch, "Event", _Event)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda dev=None: main)
    monkeypatch.setattr(si, "_side_stream", lambda dev: side)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda v, s: log.append((s.name, "keeps")), raising=False)
    return log


def test_main_stream_waits_for_side_copy_event(monkeypatch):
    log = _streams(monkeypatch)
    pend = []
    v = torch.arange(6, dtype=torch.float32)
    h = si._to_host(v, pend)
    assert torch.equal(h, v) and len(pend) == 1
    names = [e[:2] for e in log]
    assert ("main", "wait_event") in names, log
    assert names.index(("side", "record")) < names.index(("main", "wait_event"))      # the wait is on the copy's event, after it is recorded


def test_a_tapped_mark_is_copied_without_holding_the_main_stream(monkeypatch):
    """the entries a tap hands over are private copies: their memory is kept for the side stream and the card goes on; a live entry of the same slot still holds it"""
    log = _streams(monkeypatch)
    monkeypatch.setattr("kyojin_core.backends.caps.on_accel", lambda v: True)
    live, tap = torch.zeros(4), torch.arange(4.0)
    st = {"S": live, "hist": torch.ones(2), "_tap_ok": 1, "_at": {7: {"S": tap}}}
    snap = si.snapshot_prefix({"x": st}, at=7)
    kind, vals = snap["x"]
    assert kind == "inplace" and torch.equal(vals["S"], tap) and torch.equal(vals["hist"], torch.ones(2))
    names = [e[:2] for e in log]
    assert names.count(("side", "keeps")) == 1 and names.count(("main", "wait_event")) == 1 and names.count(("side", "record")) == 2
