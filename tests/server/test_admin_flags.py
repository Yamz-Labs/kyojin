import json
import threading
import urllib.error
import urllib.request

import pytest

from kyojin_core import settings
from kyojin_core.server import admin_flags as AF
from kyojin_core.server.engine_hooks import EngineHooks


class _Eng(EngineHooks):
    def __init__(self, **kw):
        self.__dict__.update(kw)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("KYOJIN_ADMIN_FLAGS", raising=False)
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)


def test_allowlist_is_the_declared_table():
    assert AF.allowed("KYOJIN_ATTN_IMPL")
    assert not AF.allowed("KYOJIN_NO_SUCH_FLAG_EVER") and not AF.allowed("PATH") and not AF.allowed("KYOJIN_ADMIN_FLAGS")
    assert AF.allowed("KYOJIN_MOE_HOTK") and AF.IMPORT_TIME <= set(settings.SETTINGS)
    assert not AF.allowed("KYOJIN_TOKENIZER_DIR") and not AF.allowed("KYOJIN_FULL_CHECK; rm")


def test_apply_sets_unsets_and_is_atomic(monkeypatch):
    r = AF.apply({"set": {"KYOJIN_ATTN_IMPL": 0}})
    assert r["changed"]["KYOJIN_ATTN_IMPL"] == {"from": None, "to": "0"}
    import os
    assert os.environ["KYOJIN_ATTN_IMPL"] == "0"
    with pytest.raises(ValueError):                                         # one bad name: nothing is changed
        AF.apply({"set": {"KYOJIN_ATTN_IMPL": "1", "KYOJIN_EVIL_X": "1"}})
    assert os.environ["KYOJIN_ATTN_IMPL"] == "0"
    with pytest.raises(ValueError):
        AF.apply({"set": {"KYOJIN_ATTN_IMPL": "x" * 40}})
    AF.apply({"unset": ["KYOJIN_ATTN_IMPL"]})
    assert "KYOJIN_ATTN_IMPL" not in os.environ


def test_import_time_flags_are_refused(monkeypatch):
    """a module-level constant cannot change in a running server: 409, nothing changed (it used to be set and only reported)"""
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    with pytest.raises(AF.NeedsRestart) as e:
        AF.apply({"set": {"KYOJIN_TQ": "1", "KYOJIN_ATTN_IMPL": "0"}})
    assert e.value.why == {"KYOJIN_TQ": "read at import time"} and str(e.value).startswith("needs restart: KYOJIN_TQ")
    import os
    assert "KYOJIN_TQ" not in os.environ and "KYOJIN_ATTN_IMPL" not in os.environ
    assert AF.apply({"unset": ["KYOJIN_TQ"]})["live"] == []           # unsetting an unset flag is not a change


def test_load_time_flags_need_the_engine(monkeypatch):
    from types import SimpleNamespace
    import os
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    with pytest.raises(AF.NeedsRestart) as e:                               # an engine that builds its decoder once
        AF.apply({"set": {"KYOJIN_SPEC": "0"}}, _Eng())
    assert set(e.value.why) == {"KYOJIN_SPEC"} and os.environ["KYOJIN_SPEC"] == "1"
    assert AF.apply({"set": {"KYOJIN_SPEC": "1"}}, _Eng())["live"] == []       # the value it has: not a change, accepted
    live = _Eng(live_flags={"KYOJIN_SPEC"})
    assert AF.apply({"set": {"KYOJIN_SPEC": "0"}}, live)["live"] == ["KYOJIN_SPEC"] and os.environ["KYOJIN_SPEC"] == "0"
    own = _Eng(live_flags={"KYOJIN_SPEC"}, flag_refusals=lambda ch: {"KYOJIN_SPEC": "no head"} if ch.get("KYOJIN_SPEC") == "1" else {})
    with pytest.raises(AF.NeedsRestart, match="no head"):
        AF.check({"set": {"KYOJIN_SPEC": "1"}}, own)
    assert os.environ["KYOJIN_SPEC"] == "0"
    for k in ("KYOJIN_MAC_SPEC", "KYOJIN_KV_BITS"):
        monkeypatch.delenv(k, raising=False)
        with pytest.raises(AF.NeedsRestart):
            AF.check({"set": {k: "0"}}, _Eng())


QUEUED = []


def _serve():
    from kyojin_core.server.http import make_server
    from types import SimpleNamespace
    eng = _Eng(run_exclusive=lambda fn, timeout=600.0: (QUEUED.append(1), fn())[1])    # what waits behind the request in flight
    srv = make_server(SimpleNamespace(log=lambda *a, **k: None, engine=eng, draining=False), "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_route_is_404_unless_enabled_then_flips(monkeypatch):
    QUEUED.clear()
    srv, url = _serve()
    try:
        assert _post(url + "/admin/flags", {"set": {"KYOJIN_ATTN_IMPL": "0"}})[0] == 404          # OFF by default
        monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
        code, out = _post(url + "/admin/flags", {"set": {"KYOJIN_ATTN_IMPL": "0"}})
        assert code == 200 and out["changed"]["KYOJIN_ATTN_IMPL"]["to"] == "0"
        assert _post(url + "/admin/flags", {"set": {"KYOJIN_EVIL": "1"}})[0] == 400
        monkeypatch.delenv("KYOJIN_MAC_SPEC", raising=False)
        code, out = _post(url + "/admin/flags", {"set": {"KYOJIN_MAC_SPEC": "0", "KYOJIN_ATTN_IMPL": "1"}})   # read at load: refused
        assert code == 409 and out["error"]["type"] == "needs_restart" and list(out["error"]["needs_restart"]) == ["KYOJIN_MAC_SPEC"]
        assert out["error"]["message"].startswith("needs restart: KYOJIN_MAC_SPEC")
        import os
        assert "KYOJIN_MAC_SPEC" not in os.environ and os.environ["KYOJIN_ATTN_IMPL"] == "0"           # nothing changed
        assert len(QUEUED) == 1                                     # the refusal never queued behind a running request: only the 200 flip did
        with urllib.request.urlopen(url + "/admin/flags", timeout=5) as r:
            assert json.loads(r.read())["flags"]["KYOJIN_ATTN_IMPL"] == "0"
    finally:
        srv.shutdown()
        monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)


def test_mlx_engine_declares_spec_live():
    from kyojin_core.server.mlx_engine import MlxEngine
    assert MlxEngine.live_flags == frozenset({"KYOJIN_SPEC"})        # KYOJIN_SPEC is read per request; MAC_SPEC stays load-time


# ---------------------------------------------------------------- W-HOTFLAGS: the flags of the opt-in features flip without a restart

@pytest.mark.parametrize("flag", [
    "KYOJIN_PC_MIN", "KYOJIN_SPEC_DEPTH"])
def test_hot_flags_are_accepted_by_apply(flag, monkeypatch):
    """none of them is an import-time read (409): the header / route changes the environment and the engine rebuilds (heavy) or not (LIGHT)"""
    import os
    monkeypatch.delenv(flag, raising=False)
    h = AF.parse_header(f"{flag}=1")
    r = AF.apply(h)
    assert r["live"] == [flag] and os.environ[flag] == "1"
    AF.apply({"unset": [flag]})
    assert flag not in os.environ


def test_light_and_heavy_split():
    for f in ("KYOJIN_PC_MIN", "KYOJIN_PF_SDPA_LR"):
        assert f in AF.LIGHT_FLAGS and not AF.needs_rebuild([f])
    for f in ("KYOJIN_SPEC_DEPTH",):               # baked into compiled steppers / captured graphs: the engine rebuilds
        assert f not in AF.LIGHT_FLAGS and AF.needs_rebuild([f])


def test_mlx_engine_spec_depth_goes_down_only(monkeypatch):
    """KYOJIN_SPEC_DEPTH: live between 1 and the load depth (applied by the rebuild), deeper / < 1 refused with 409, unset = the load depth"""
    from kyojin_core.server.mlx_engine import MlxEngine
    e = object.__new__(MlxEngine)
    e.spec_depth, e.spec_depth_fixed, e.spec_depth_load = 4, 4, (4, 4)
    monkeypatch.delenv("KYOJIN_SPEC_DEPTH", raising=False)
    assert AF.check({"set": {"KYOJIN_SPEC_DEPTH": "2"}}, e) == {"KYOJIN_SPEC_DEPTH": "2"}
    for bad in ("5", "0", "x"):
        with pytest.raises(AF.NeedsRestart):
            AF.check({"set": {"KYOJIN_SPEC_DEPTH": bad}}, e)
    AF.apply({"set": {"KYOJIN_SPEC_DEPTH": "2"}}, e)
    e._apply_spec_depth()
    assert (e.spec_depth, e.spec_depth_fixed) == (2, 2)
    AF.apply({"unset": ["KYOJIN_SPEC_DEPTH"]}, e)
    e._apply_spec_depth()
    assert (e.spec_depth, e.spec_depth_fixed) == (4, 4)
    e.spec_depth_load = (0, 0)                                       # no spec at load: nothing to refuse, nothing to apply
    e.spec_depth = 0
    e._apply_spec_depth()
    assert e.spec_depth == 0


def test_graph_engine_refuses_spec_depth_with_a_pool_head():
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    e = object.__new__(BatchGraphEngine)
    e.pool = type("P", (), {"spec_head": object()})()
    e.spec_at_load = True
    assert "KYOJIN_SPEC_DEPTH" in e.flag_refusals({"KYOJIN_SPEC_DEPTH": "2"})
    e.pool = type("P", (), {})()
    assert e.flag_refusals({"KYOJIN_SPEC_DEPTH": "2"}) == {}


def test_request_flags_header_is_refused_unless_bench_and_echoed(monkeypatch):
    import os
    srv, url = _serve()
    try:
        monkeypatch.delenv("KYOJIN_BENCH_ADMIN", raising=False)
        monkeypatch.delenv("KYOJIN_PC_MIN", raising=False)             # another file of the same worker may have left it
        monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")                # admin flags alone do not enable the per-request header
        def post(hdr):
            req = urllib.request.Request(url + "/v1/completions", json.dumps({"prompt": "x"}).encode(),
                                         {"Content-Type": "application/json", "X-Kyojin-Flags": hdr})
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status, dict(r.headers)
            except urllib.error.HTTPError as e:
                return e.code, dict(e.headers)
        code, _ = post("KYOJIN_PC_MIN=64")
        assert code == 400
        monkeypatch.setenv("KYOJIN_BENCH_ADMIN", "1")
        assert post("KYOJIN_EVIL=1")[0] == 400                       # unknown flag still refused
        _, hd = post("KYOJIN_PC_MIN=64")                             # the stub engine fails the run itself; the echo still rides the reply
        assert hd.get("X-Kyojin-Flags-Applied") == "KYOJIN_PC_MIN=64"
        import time
        for _ in range(100):                                         # the restore runs just after the reply is sent
            if "KYOJIN_PC_MIN" not in os.environ:
                break
            time.sleep(0.02)
        assert "KYOJIN_PC_MIN" not in os.environ                     # restored after the request
    finally:
        srv.shutdown()
