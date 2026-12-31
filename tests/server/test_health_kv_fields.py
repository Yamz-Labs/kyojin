"""/health carries kv_format / kv_reason on every backend (Strix lacked them: W-PARITY B2)."""
from kyojin_core.server.engine import Engine
from kyojin_core.engine import ctx_plan as CP


class _A(Engine):
    def __init__(self):
        self.q, self.cur, self.nslots, self.stats, self.disk = [], None, 1, {}, None
        self.ctx_plan = {"ctx": 1000, "limit": "fits"}

    def _lanes(self):
        return ()

    def _status_extra(self):
        return {}


def test_status_has_kv_format_and_reason(monkeypatch):
    monkeypatch.setattr(CP, "KV_PICK", {"kv_format": "tq4", "kv_reason": "tq4: fp16 does not fit the asked context x users"})
    st = _A().status()
    assert st["kv_format"] == "tq4" and "does not fit" in st["kv_reason"]
    assert st["ctx_plan"]["kv_format"] == "tq4" and st["ctx_plan"]["kv_reason"] == st["kv_reason"]


def test_status_explicit_and_engine_default(monkeypatch):
    monkeypatch.setattr(CP, "KV_PICK", {"kv_format": None, "kv_reason": CP.REASONS["explicit"]})
    assert _A().status()["kv_format"] == "explicit"
    monkeypatch.setattr(CP, "KV_PICK", {"kv_format": None, "kv_reason": CP.REASONS["engine-default"]})
    assert _A().status()["kv_format"] == "engine-default"
