"""Graceful stop (server/graceful.py), every engine: SIGTERM / SIGINT -> no new request, the replies in flight finish (GRACE_S cap),
engine.stop(), the disk tier writes its queued checkpoint, exit 0. The production gap it closes: launchd / systemd / docker stop with SIGTERM, and
the checkpoint written after the last reply was lost (the default SIGTERM killed the process with it still queued).
Real CLI subprocesses on the CPU toy pack of test_serve_generic (BatchGraphEngine --slots 1 and --slots 4): one request, SIGTERM right
after the reply, the file is on disk (one 'kv-disk: wrote' line) and a NEW server restores it (cached tokens, same text). Units: drain order, grace
cap, second signal, 503 while draining."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors.torch")

from kyojin_core.server import graceful as SD  # noqa: E402
from tests.server import test_serve_generic as TG  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORDS = "the sea is wide and the ship is small so the crew sings a song of salt and wind ".split()


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    TG.register_toy()
    root = TG.write_pack(str(tmp_path_factory.mktemp("stop") / "pack"), TG.FAMILY)
    yield root
    TG.unregister_toy()


class Cli:
    """the real `python -m kyojin_core.server` on the toy pack (the child registers the toy family first)"""

    def __init__(self, pack, log_path, slots, disk, env=None):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        self.port = s.getsockname()[1]
        s.close()
        code = ("import sys; sys.path.insert(0, %r); from tests.server.test_serve_generic import register_toy; register_toy();"
                "from kyojin_core.server.__main__ import main; main(sys.argv[1:])") % REPO
        self.log_path = log_path
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen([sys.executable, "-c", code, "--model", pack, "--device", "cpu", "--port", str(self.port), "--slots", str(slots),
                                      "-c", "512", "--reserve-ahead", "0", "--kv-disk", str(disk)],
                                     stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}, cwd=REPO)
        self.url = f"http://127.0.0.1:{self.port}"
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited:\n" + self.text()[-3000:])
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1).read()
                return
            except Exception:                                           # noqa: BLE001
                time.sleep(0.3)
        raise RuntimeError("server did not start:\n" + self.text()[-3000:])

    def text(self):
        if not self.log.closed:
            self.log.flush()
        return open(self.log_path).read()

    def post(self, body, path="/v1/completions"):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def signal_and_wait(self, sig=signal.SIGTERM, timeout=60):
        self.proc.send_signal(sig)
        rc = self.proc.wait(timeout)
        self.log.close()
        return rc


def _prompt(n_words=70, seed=0):
    import random
    r = random.Random(seed)
    return " ".join(r.choice(WORDS) for _ in range(n_words))


@pytest.mark.parametrize("slots", [1, 4])
def test_sigterm_right_after_the_reply_keeps_the_checkpoint(pack, tmp_path, slots, monkeypatch):
    monkeypatch.delenv("KYOJIN_KV_DISK_OFF", raising=False)              # the suite runs with the tier off; this test is about the tier
    disk = tmp_path / "kv"
    body = {"prompt": _prompt(), "max_tokens": 8, "temperature": 0}
    env = {"KYOJIN_KV_DISK_MIN": "16", "KYOJIN_KV_DISK_FLOOR_GIB": "0"}
    a = Cli(pack, str(tmp_path / "a.log"), slots, disk, env)
    code, r = a.post(body)
    assert code == 200 and r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, r
    assert a.signal_and_wait(signal.SIGTERM) == 0                       # right after the reply: the checkpoint is still queued / being written
    log = a.text()
    files = list(disk.rglob("*.kv.safetensors"))
    assert len(files) == 1 and "stopped cleanly" in log, log[-2000:]
    wrote = [line for line in log.splitlines() if "kv-disk: wrote" in line]
    assert len(wrote) == 1 and " bytes " in wrote[0] and " ms" in wrote[0], wrote
    b = Cli(pack, str(tmp_path / "b.log"), slots, disk, env)            # a new server on the same directory restores it
    try:
        code2, r2 = b.post(body)
    finally:
        assert b.signal_and_wait(signal.SIGINT) == 0
    assert code2 == 200 and r2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    assert r2["choices"][0]["text"] == r["choices"][0]["text"]


# ------------------------------------------------------------------------------------------------ units
class FakeMetrics:
    def __init__(self, n):
        self.running = {i: {} for i in range(n)}


class FakeApp:
    def __init__(self, n):
        self.metrics = FakeMetrics(n)
        self.draining = False


class Rec:
    def __init__(self, calls, name):
        self.calls, self.name = calls, name

    def stop(self):
        self.calls.append(self.name + ".stop")

    def server_close(self):
        self.calls.append(self.name + ".close")


def test_drain_waits_for_the_replies_then_stops_the_engine(monkeypatch):
    calls, logs = [], []
    app = FakeApp(2)

    def finish():
        time.sleep(0.3)
        calls.append("replies done")
        app.metrics.running.clear()
    threading.Thread(target=finish).start()
    SD.graceful_stop(Rec(calls, "srv"), app, Rec(calls, "eng"), log=logs.append)
    assert app.draining and calls == ["replies done", "eng.stop", "srv.close"]
    assert any("2 reply(ies) in flight" in m for m in logs) and any("stopped cleanly" in m for m in logs)


def test_grace_is_capped(monkeypatch):
    monkeypatch.setattr(SD, "GRACE_S", 0.3)
    calls, logs = [], []
    t0 = time.time()
    SD.graceful_stop(Rec(calls, "srv"), FakeApp(1), Rec(calls, "eng"), log=logs.append)
    assert time.time() - t0 < 2 and calls == ["eng.stop", "srv.close"] and any("still running after the grace" in m for m in logs)


def test_draining_server_answers_503(monkeypatch):
    from kyojin_core.server import App, make_server
    from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
    eng = FakeEngine()
    app = App(eng, ByteTok(), FakeFamily(), "fake", defaults={"temperature": 0.0}, stop_ids={0})
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}"
    try:
        app.draining = True
        for path, body in (("/v1/completions", {"prompt": "hi", "max_tokens": 2}), ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
                           ("/completion", {"prompt": "hi"})):
            req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=10)
            assert e.value.code == 503 and "stopping" in json.loads(e.value.read())["error"]["message"]
        assert not eng.submitted
        assert urllib.request.urlopen(url + "/health", timeout=5).status == 200     # health still answers while draining
    finally:
        s.shutdown()
        s.server_close()
