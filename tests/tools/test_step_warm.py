# SPDX-License-Identifier: MIT
"""tools/step_warm: two versions timed by turns in resident processes, without a second load. The processes here are real, the model is a stub."""
import importlib.util
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STUB = '''
import os, time
class MlxSteps:
    def __init__(self, a, rows, room):
        self.ms = float(open(os.environ["BD_SRC"] + "/kyojin_core/ms").read())
        open(os.environ["BD_SRC"] + "/loads", "a").write("x")
    def read(self, R, n):
        if self.ms < 0: raise ValueError("no such step")
        return [self.ms * R] * n
    def why(self, R): return ""
'''


def module(path):
    spec = importlib.util.spec_from_file_location("step_warm", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


W = module(os.path.join(ROOT, "tools", "step_warm.py"))


def test_the_interval_holds_the_true_gap_and_shrinks_with_the_pairs():
    r = random.Random(1)
    def gap(n, g):
        x = [10 * r.gauss(1, 0.01) for _ in range(n)]
        return W.verdict(x, [10 * (1 + g) * r.gauss(1, 0.01) for _ in range(n)])[2:]
    for g in (0.0, 0.05):
        assert sum(abs(p - 100 * g) <= s for p, s in (gap(20, g) for _ in range(200))) >= 190
    assert gap(200, 0)[1] < gap(10, 0)[1]
    assert W.verdict([1, 1], [2, 2])[2:] == (pytest.approx(100), float("inf"))


def test_a_message_keeps_its_files_apart_from_the_next_one():
    a, b = socket.socketpair()
    f = [os.open(os.devnull, os.O_RDONLY) for _ in range(230)]
    try:
        W.send(a, {"op": "pages"}, f)
        W.send(a, {"op": "in", "x": "y" * 5000})
        q, got = W.receive(b)
        assert q["op"] == "pages" and len(got) == 230 and all(os.fstat(x).st_rdev == os.fstat(f[0]).st_rdev for x in got)
        f += got
        assert W.receive(b)[0]["x"] == "y" * 5000
        a.close()
        assert W.receive(b) == (None, [])
    finally:
        for x in f:
            os.close(x)
        b.close()


@pytest.fixture
def lab(monkeypatch):
    """two trees and the tool beside a stub of step_time; a short path: a socket name holds 104 bytes"""
    d = tempfile.mkdtemp(prefix="kw", dir="/tmp")
    for t, ms in (("a", 2.0), ("b", 2.2)):
        os.makedirs(f"{d}/{t}/kyojin_core")
        open(f"{d}/{t}/kyojin_core/ms", "w").write(str(ms))
    os.makedirs(d + "/tools")
    for f in ("step_warm.py", "step_warm_mem.c"):
        shutil.copy(os.path.join(ROOT, "tools", f), d + "/tools")
    open(d + "/tools/step_time.py", "w").write(STUB)
    open(d + "/pack.gguf", "w").write("x")
    monkeypatch.setenv("KYOJIN_WARM_DIR", d + "/w")
    m = module(d + "/tools/step_warm.py")
    monkeypatch.setattr(m, "low", lambda need=0: False)
    yield m, d
    monkeypatch.setattr(m, "KEEP", 0)
    m.room("card", 0)
    shutil.rmtree(d)


mac = pytest.mark.skipif(sys.platform != "darwin", reason="the stub stands for the MLX engine")


@mac
def test_a_version_is_loaded_once_and_a_changed_one_again(lab):
    m, d = lab
    loads = lambda t: len(open(f"{d}/{t}/loads").read())
    ask = lambda rows=(1, 8): m.compare(*(m.Version(t, f"{d}/{t}", d + "/pack.gguf", rows) for t in "ab"), rows, 0.1, say=lambda *_: None)
    for _ in range(2):
        r = ask()
        assert (r[8]["old"], r[8]["new"]) == (16.0, 17.6) and r[1]["pct"] == pytest.approx(10, abs=0.01) and r[1]["sure"] < 0.01
    assert (loads("a"), loads("b")) == (1, 1)
    open(d + "/b/kyojin_core/ms", "w").write("3.0")
    assert ask()[1]["new"] == 3.0
    assert (loads("a"), loads("b")) == (1, 2)


@mac
def test_a_version_against_itself_is_two_processes(lab):
    m, d = lab
    r = m.compare(*(m.Version(n, d + "/a", d + "/pack.gguf", [1]) for n in ("old", "new")), [1], 0.1, say=lambda *_: None)
    assert r[1]["pct"] == 0 and open(d + "/a/loads").read() == "xx"


@mac
def test_a_failed_step_is_said_and_its_process_ends(lab):
    m, d = lab
    open(d + "/b/kyojin_core/ms", "w").write("-1")
    v = m.Version("new", d + "/b", d + "/pack.gguf", [1])
    with pytest.raises(RuntimeError, match="no such step"):
        m.alone(v, [1], say=lambda *_: None)
    with pytest.raises((RuntimeError, OSError)):
        v.ask("hello")
    assert not os.path.exists(v.path)


@mac
def test_two_versions_the_machine_cannot_hold_are_never_there_together(lab, monkeypatch):
    m, d = lab
    monkeypatch.setattr(m, "low", lambda need=0: need > 0.9 * 2.2)
    r = m.compare(*(m.Version(t, f"{d}/{t}", d + "/pack.gguf", [1]) for t in "ab"), [1], 0.1, say=lambda *_: None)
    assert (r[1]["old"], r[1]["new"], r[1]["sure"]) == (2.0, 2.2, None) and not [f for f in os.listdir(d + "/w") if f.endswith(".sock")]


@mac
def test_a_resident_nobody_asks_ends_alone(lab, monkeypatch):
    m, d = lab
    monkeypatch.setenv("KYOJIN_WARM_IDLE_S", "0.5")
    v = m.Version("new", d + "/b", d + "/pack.gguf", [1])
    m.alone(v, [1], say=lambda *_: None)
    v.c.close()
    end = time.time() + 10
    while os.path.exists(v.path) and time.time() < end:
        time.sleep(0.1)
    assert not os.path.exists(v.path) and not v.dial()


@mac
def test_without_idle_time_nothing_outlives_the_question(lab, monkeypatch):
    m, d = lab
    monkeypatch.setenv("KYOJIN_WARM_IDLE_S", "0")
    v = [m.Version(t, f"{d}/{t}", d + "/pack.gguf", [1]) for t in "ab"]
    assert m.compare(*v, [1], 0.1, say=lambda *_: None)[1]["old"] == 2.0
    assert not [f for f in os.listdir(d + "/w") if f.endswith(".sock")]
    v[0].start()                                                                 # a client that goes away without a word
    v[0].c.close()
    end = time.time() + 5
    while os.path.exists(v[0].path) and time.time() < end:
        time.sleep(0.05)
    assert not os.path.exists(v[0].path)


CARD = """
import ctypes, torch
L = ctypes.CDLL(None)
x = torch.arange(3 << 20, device="cuda")                                         # 24 MiB of int64, and 2 MiB blocks for the scalars
P, N = (ctypes.c_size_t * 64)(), (ctypes.c_size_t * 64)()
assert x.data_ptr() in P[:L.warm_list(P, N, 64)]                                 # the blocks are ours
def scalars(k):
    assert bool((x == torch.arange(3 << 20, device="cuda") + k).all()) and x[12345].item() == 12345 + k and int(x.max()) == (3 << 20) - 1 + k
scalars(0)
x += 1                                                                           # a value the card wrote after the first read
scalars(1)
p, n = x.data_ptr(), N[P[:].index(x.data_ptr())]
h = (ctypes.c_char * n)()
torch.cuda.synchronize()
for f, a in (("save", (h,)), ("sync", None), ("drop", ()), ("make", ()), ("fill", (h,)), ("sync", None)):
    assert getattr(L, "warm_" + f)(*(() if a is None else (ctypes.c_size_t(p), *a))) == 0, f
scalars(1)                                                                       # other pages under the same address
print("read back")
"""


def test_the_host_reads_scalars_from_the_blocks_of_the_card(lab):
    """torch on ROCm reads a scalar through the device pointer itself: a block without CPU access is a segmentation fault in the first bool(tensor)"""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA or ROCm card")
    m, d = lab
    os.makedirs(m.DIR, exist_ok=True)
    so = m.shim()
    assert so
    r = subprocess.run([sys.executable, "-c", CARD], env={**os.environ, "LD_PRELOAD": so}, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "read back" in r.stdout, (r.returncode, r.stderr[-1500:])
