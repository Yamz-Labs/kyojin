import importlib.util
import os
import shutil
import subprocess
import sys

from kyojin_core import backends, identity


def test_identity_banner_and_dict(monkeypatch):
    identity.clear_external()
    monkeypatch.setattr(identity, "build_sha", lambda: "abc12345")
    monkeypatch.setitem(sys.modules, "torch", None)                 # no ck_libs key, whatever torch this machine has
    assert identity.identity("TorchRocmBackend") == {
        "engine": "kyojin_core",
        "engine_sha": "abc12345",
        "engine_backend": "TorchRocmBackend",
        "native": True,
        "external_deps": [],
    }
    assert identity.banner("mlx") == "engine=kyojin_core abc12345 backend=mlx native=true"


def test_sha_from_git_when_unset(monkeypatch):
    s = identity.build_sha()
    assert s and (len(s.split("+")[0]) == 8 or s.startswith("v") or s == "unknown")


def _identity_at(root):
    """identity.py as installed under `root`/kyojin_core, loaded from there"""
    pkg = root / "kyojin_core"
    pkg.mkdir(parents=True)
    shutil.copy(identity.__file__, pkg / "identity.py")
    spec = importlib.util.spec_from_file_location("identity_under_test", pkg / "identity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(cwd, *args) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    cmd = ["git", "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "commit.gpgsign=false", "-C", str(cwd), *args]
    return subprocess.check_output(cmd, env=env).decode().strip()


def test_sha_never_comes_from_a_parent_project(tmp_path, monkeypatch):
    """an install under another project's checkout names its package version (the disk KV tier keys on it); a checkout or a worktree names its commit"""
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k)
    monkeypatch.setattr("importlib.metadata.version", lambda name: "2.0.0")
    parent = tmp_path / "their_project"
    parent.mkdir()
    _git(parent, "init", "-q")
    _git(parent, "commit", "-q", "--allow-empty", "-m", "theirs")
    assert _identity_at(parent / "venv" / "lib" / "site-packages").build_sha() == "v2.0.0"

    ours = tmp_path / "kyojin"
    ours.mkdir()
    _git(ours, "init", "-q")
    mod = _identity_at(ours)
    _git(ours, "add", "kyojin_core/identity.py")
    _git(ours, "commit", "-q", "-m", "ours")
    head = _git(ours, "rev-parse", "--short=8", "HEAD")
    assert mod.build_sha() == head
    _git(ours, "worktree", "add", "-q", "--detach", str(tmp_path / "wt"))
    mod.__dict__["_SHA_CACHE"].clear()
    mod.__file__ = str(tmp_path / "wt" / "kyojin_core" / "identity.py")
    assert mod.build_sha() == head


def test_health_and_stats_carry_the_identity(monkeypatch):
    import json
    import threading
    import urllib.request

    from kyojin_core.server import App, make_server
    from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
    identity.clear_external()
    try:
        monkeypatch.setattr(identity, "build_sha", lambda: "feedbeef")
        app = App(FakeEngine(), ByteTok(), FakeFamily(), "fake-model", defaults={"temperature": 0.0}, stop_ids={0})
        app.identity = lambda: identity.identity("fake")
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            for path in ("/health", "/v1/stats"):
                d = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{s.server_address[1]}{path}", timeout=10).read())
                assert d["engine"] == "kyojin_core" and d["engine_sha"] == "feedbeef" and d["engine_backend"] == "fake", path
                assert d["native"] is True and d["external_deps"] == [], path
            h = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{s.server_address[1]}/health", timeout=10).read())
            assert h["vision"] is None                                  # a text-only pack says so
            from kyojin_core.vision.base import Vision

            class _Tower:
                image_token_id = 42
            v = Vision(_Tower())
            v.kind, v.backend = "toy_vision", "mlx"
            app.family.vision = v
            for path in ("/health", "/v1/stats"):                       # the served tower in both, not only /v1/stats
                d = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{s.server_address[1]}{path}", timeout=10).read())
                assert d["vision"]["tower"] == "toy_vision" and d["vision"]["image_token_id"] == 42 and d["vision"]["encodes"] == 0, path
        finally:
            s.shutdown()
            s.server_close()
    finally:
        identity.clear_external()


def test_a_loaded_ck_library_is_named_in_the_start_line(monkeypatch):
    from types import SimpleNamespace
    fake = SimpleNamespace(LOADED={"libckmla.so": "0123456789ab"}, available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.ck_mla", fake)
    monkeypatch.setattr(backends, "ck_mla", fake, raising=False)
    assert identity.banner("rocm").endswith(" ck=[libckmla.so@0123456789ab]")
    assert identity.identity("rocm")["ck_libs"] == fake.LOADED
    fake.LOADED = {}
    assert "ck=" not in identity.banner("rocm") and "ck_libs" not in identity.identity("rocm")
    fake.LOADED = {"libckmla.so": "0123456789ab"}
    monkeypatch.setitem(sys.modules, "torch", None)
    assert "ck=" not in identity.banner("mlx")
