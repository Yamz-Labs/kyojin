"""Mac disk gate, T=32768 cold arm (the owner, DS4.1): the CED plan reads the prompt in pieces of 8192 (Stepper.engine_chunk); a 32760-token prompt
must leave ONE checkpoint at the deepest aligned piece (24576) on disk when the server stops, and a restarted engine must serve it (same tokens).
The checkpoint is written by the tier's background writer: a stop (engine.stop -> KvDisk.close) waits for it, and SIGTERM stops the server the
same clean way as Ctrl-C (it used to kill the process with the queued checkpoint still in memory: no file, the gate's cold arm wrote nothing).
Fake Stepper (numpy state arrays, no mlx arithmetic): runs in the torch CPU venv and the MLX venv."""
from kyojin_core.engine.stepper import StepperDefaults
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from kyojin_core.engine import kv_disk as K
from kyojin_core.server.mlx_engine import MlxEngine

V, PIECE, T = 97, 8192, 32760
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def model(h):
    return 3 + int(h % (V - 3))


class CedStepper(StepperDefaults):
    """a Stepper whose prompt piece is the CED piece (engine_chunk 8192); its state is a running hash + the token count, as numpy arrays in the
    Stepper snapshot layout ((state_snap {name: (kind, value)}, n)) that kv_disk.mlx_dump writes"""
    engine_chunk = PIECE

    def __init__(self):
        self.h, self.n = 0, 0

    def _feed(self, ids):
        for t in ids:
            self.h = (self.h * 131 + int(t) + 7) % 1000003
        self.n += len(ids)
        return model(self.h)

    def snapshot(self):
        return {"hash": ("arrays", np.array([self.h], np.int64)), "rows": ("arrays", np.zeros((4, 3), np.float16))}, self.n

    def restore(self, snap):
        st, n = snap
        self.h, self.n = int(np.asarray(st["hash"][1])[0]), int(n)

    def prefill(self, ids):
        assert 0 < len(ids) <= PIECE and (self.n % PIECE) + len(ids) <= PIECE, "piece crosses a CED piece boundary"
        return self._feed(ids)

    def step(self, ids):
        return self._feed(ids)


def ref(ids, n):
    h, out = 0, []
    for t in ids:
        h = (h * 131 + int(t) + 7) % 1000003
    for _ in range(n):
        t = model(h)
        out.append(t)
        h = (h * 131 + t + 7) % 1000003
    return out


@pytest.fixture
def gate_env(tmp_path, monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO", "KYOJIN_KV_BITS", "KYOJIN_KV_DISK_BLOCK", "KYOJIN_KV_DISK_MIN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_CED", "1")                               # the gate's plan (levers ON)
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path))
    monkeypatch.setenv("KYOJIN_KV_DISK_FLOOR_GIB", "0")      # a few KiB of toy checkpoints: a nearly full volume must not refuse them
    return tmp_path


def serve(ids, n=4, slow_write=0.0):
    eng = MlxEngine(CedStepper, ctx=T + 512, log=lambda *a: None, pick=lambda lg: int(lg))
    eng.open_disk(None, "ds41-toy")
    if slow_write and eng.disk is not None:                            # an external SSD: the file lands well after the reply
        real = eng.disk._write
        eng.disk._write = lambda job: (time.sleep(slow_write), real(job))[1]
    eng.start()
    assert eng.ready.wait(30) and eng.load_error is None
    try:
        h = eng.submit(ids, max_new=n)
        toks = []
        while True:
            ev = h.events.get(timeout=60)
            if ev[0] == "tok":
                toks.append(ev[1])
            else:
                break
        assert ev[1] == "length", ev
    finally:
        eng.stop()
    return toks, ev[2]["cached_tokens"], eng


def _ids(n, seed=0):
    return [int(t) for t in np.random.default_rng(seed).integers(3, V, size=n)]


def test_cold_32k_under_ced_writes_the_prompt_end_checkpoint_and_warm_serves_it(gate_env):
    pytest.importorskip("mlx.core")                                     # the CED plan (engine/ced.py) is MLX code
    ids = _ids(T)
    want = ref(ids, 4)
    cold, c0, eng = serve(ids, slow_write=0.5)
    files = sorted(p.name for p in gate_env.rglob("*" + K.SUFFIX))
    assert c0 == 0 and cold == want
    assert [f[:9] for f in files] == [f"{T - 1:09d}"], files                # one checkpoint, the prompt end minus one row, on disk at stop
    assert eng.disk.stats["skipped_busy"] == 0
    warm, c1, eng2 = serve(ids)
    assert c1 == T - 1 and warm == want and eng2.status()["kv_disk_hit"] == 1


def test_close_waits_for_a_slow_writer(tmp_path):
    d = K.KvDisk(str(tmp_path), {"backend": "np"}, min_tokens=1, block=1)
    real = d._write
    d._write = lambda job: (time.sleep(1.0), real(job))[1]
    assert d.save(_ids(40), 32, {"a": np.zeros(8)})
    d.close()
    assert len(list(tmp_path.rglob("*" + K.SUFFIX))) == 1 and not d._thread.is_alive()
    d.close()                                                           # twice: harmless


CHILD = r"""
import os, sys, time
sys.path.insert(0, {root!r})
from kyojin_core.server.graceful import install_signals
install_signals()
try:
    print("ready", flush=True)  # inside try: the signal can arrive as soon as the parent reads this line
    time.sleep(30)
except KeyboardInterrupt:
    print("clean stop", flush=True)
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_sigterm_stops_the_server_like_ctrl_c(sig):
    """SIGINT case: started the way `cmd &` starts without job control (SIGINT ignored), kill -INT must still stop it cleanly"""
    p = subprocess.Popen([sys.executable, "-c", CHILD.format(root=ROOT)], stdout=subprocess.PIPE, text=True, cwd=ROOT,
                         preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
    assert p.stdout.readline().strip() == "ready"
    p.send_signal(sig)
    out, _ = p.communicate(timeout=30)
    assert p.returncode == 0 and "clean stop" in out, (p.returncode, out)


def test_main_installs_the_sigterm_handler_first(monkeypatch):
    from kyojin_core.server import __main__ as M

    class Installed(Exception):
        pass

    def boom():
        raise Installed
    from kyojin_core.server import graceful
    monkeypatch.setattr(graceful, "install_signals", boom)
    with pytest.raises(Installed):
        M.main(["--model", "/nonexistent", "--device", "mlx"])
