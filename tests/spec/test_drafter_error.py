# SPDX-License-Identifier: MIT
"""A drafter that fails to bind is never silent: full traceback on stderr, `drafter_error` on /health, and a bench leg with spec ON is INVALID
(the KeyError("e_norm") that turned a sweep of spec cells into plain decode)."""
import importlib.util
import json
import os
import subprocess
import sys
import types

import pytest

from kyojin_core.spec import drafter_error as DE

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _clean():
    DE.clear()
    yield
    DE.clear()


def test_kinds_missing_weights_vs_bug():
    assert DE.kind_of(KeyError("MTP head: missing weights ['mtp.fc.weight']")) == "missing_weights"
    assert DE.kind_of(KeyError("e_norm")) == "bug"
    assert DE.kind_of(AttributeError("x")) == "bug"


def test_record_logs_traceback_and_keeps_error(capsys):
    try:
        {}["e_norm"]
    except KeyError as e:
        d = DE.record("unit", e)
    err = capsys.readouterr().err
    assert "DRAFTER ERROR (bug) in unit" in err and "Traceback" in err and "e_norm" in err
    assert d["kind"] == "bug" and DE.get()["message"] == "e_norm" and DE.get()["where"] == "unit"


def test_auto_drafter_keyerror_e_norm_sets_drafter_error(monkeypatch, capsys):
    from kyojin_core.spec.heads import mtp_gqa as M

    def boom(*a, **k):
        raise KeyError("e_norm")
    monkeypatch.setattr(M, "pack_mtp_kind", lambda g, w: ("qwen", 1))
    monkeypatch.setattr(M, "mtp_tap", lambda kind: "tap")
    monkeypatch.setattr(M, "pack_mtp_drafter", boom)
    ex = types.SimpleNamespace(g=types.SimpleNamespace(outputs=("tap",)), w={}, be=None)
    assert M.auto_drafter(ex) is None                       # still plain decode, but no longer silent
    assert DE.get() and DE.get()["kind"] == "bug" and DE.get()["message"] == "e_norm"
    assert "Traceback" in capsys.readouterr().err


def test_bind_spec_head_missing_weights_is_distinct(monkeypatch):
    from kyojin_core.spec.heads import mtp_gqa as M

    def miss(*a, **k):
        raise KeyError("MTP head: missing weights ['mtp.fc.weight']")
    monkeypatch.setattr(M, "pack_mtp_kind", lambda g, w: ("qwen", 1))
    monkeypatch.setattr(M, "mtp_tap", lambda kind: "tap")
    monkeypatch.setattr(M, "PackMTPHead", miss)
    pool = types.SimpleNamespace(g=types.SimpleNamespace(outputs=("tap",), config={}), w={}, be=None)
    assert M.bind_spec_head(pool) is False
    assert DE.get()["kind"] == "missing_weights"


def test_binder_records_failed_bind(monkeypatch):
    from kyojin_core.spec import binder as B
    monkeypatch.setattr(B, "enabled", lambda: True)
    monkeypatch.setattr(B, "forced_kind", lambda: "mtp")
    monkeypatch.setitem(B._BINDERS, "mtp", lambda c: (_ for _ in ()).throw(KeyError("e_norm")))
    logs = []
    assert B.bind_head({}, kinds=("mtp",), log=logs.append) is None
    assert DE.get()["where"] == "binder.mtp" and DE.get()["kind"] == "bug"


def _scoreboard():
    spec = importlib.util.spec_from_file_location("v2_scoreboard", os.path.join(ROOT, "tools", "v2_scoreboard.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["v2_scoreboard"] = m
    spec.loader.exec_module(m)
    return m


def _leg(tmp_path, health):
    ldir = tmp_path / "rocm-apu" / "glm"
    (ldir / "b1").mkdir(parents=True)
    (ldir / "srv.log").write_text("ok\n")
    (ldir / "health.json").write_text(json.dumps(health))
    rep = ldir / "b1" / "matrix_bench.json"
    rep.write_text(json.dumps({"spec_cell": {"prose": {"4K": {"spec": {"draft_n": 100}}}}}))
    return str(rep)


def test_scoreboard_marks_leg_invalid_on_drafter_error(tmp_path, monkeypatch):
    sb = _scoreboard()
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    rep = _leg(tmp_path, {"decoder": "GraphSpec", "drafter_error": {"where": "mtp_gqa.auto_drafter", "kind": "bug", "message": "e_norm"}})
    why = sb.spec_invalid(rep, "prose")
    assert why and "drafter_error" in why and "e_norm" in why
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    assert sb.spec_invalid(rep, "prose") is None            # spec explicitly off: not a spec cell's problem


def test_scoreboard_clean_health_is_valid(tmp_path, monkeypatch):
    sb = _scoreboard()
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    assert sb.spec_invalid(_leg(tmp_path, {"decoder": "GraphSpec", "drafter_error": None}), "prose") is None


def test_release_sweep_fails_leg_on_drafter_error():
    s = open(os.path.join(ROOT, "tools", "release_sweep.sh")).read()
    assert "drafter_error" in s and 'KYOJIN_SPEC:-}" != "0"' in s
    snip = 'import json,sys; d=json.load(open(sys.argv[1])).get("drafter_error"); print(json.dumps(d) if d else "")'
    assert snip in s
    for h, expect in (({"drafter_error": {"message": "e_norm"}}, True), ({"drafter_error": None}, False), ({}, False)):
        p = os.path.join(os.environ.get("TMPDIR", "/tmp"), "dh.json")
        open(p, "w").write(json.dumps(h))
        out = subprocess.run([sys.executable, "-c", snip, p], capture_output=True, text=True).stdout.strip()
        assert bool(out) is expect
