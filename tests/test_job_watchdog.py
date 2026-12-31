import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import job_watchdog as W  # noqa: E402

TOOL = os.path.join(os.path.dirname(__file__), "..", "tools", "job_watchdog.py")


def test_swap_must_be_sustained():
    w = W.Watch(1000, 10, 0, 0.0)
    assert w.step(0, 0, 0) is None
    assert w.step(5, 10000, 0) is None                 # hot (2000/s) for 0 s
    assert w.step(10, 20000, 0) is None                # hot for 5 s
    assert "swap-in" in w.step(16, 32000, 0)           # hot for 11 s
    w2 = W.Watch(1000, 10, 0, 0.0)
    w2.step(0, 0, 0); w2.step(5, 10000, 0)
    assert w2.step(10, 10000, 0) is None               # cooled: the clock restarts
    assert w2.step(15, 20000, 0) is None


def test_stall_and_progress():
    w = W.Watch(1e9, 1, 60, 0.0)
    assert w.step(30, None, 1) is None
    assert w.step(80, None, 1) is None                 # 50 s since the last growth
    assert w.step(95, None, 2) is None                 # growth resets
    assert "no output" in w.step(160, None, 2)


def test_cli_kills_a_silent_job_and_passes_a_good_one(tmp_path):
    note = tmp_path / "n.txt"
    r = subprocess.run([sys.executable, TOOL, "--stall-min", "0.03", "--poll", "0.2", "--swap-rate", "1e12", "--note", str(note), "--tag", "T", "--",
                        sys.executable, "-c", "import time; time.sleep(30)"], capture_output=True, text=True, timeout=25)
    assert r.returncode == 124 and "WATCHDOG killed: no output" in note.read_text()
    r = subprocess.run([sys.executable, TOOL, "--swap-rate", "1e12", "--", sys.executable, "-c", "print('ok')"], capture_output=True, text=True, timeout=25)
    assert r.returncode == 0 and "ok" in r.stdout
