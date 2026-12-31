import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import d3_guard as G


def run(g, samples):
    for i, (sw, av, h) in enumerate(samples):
        r = g.step(sw, av, h)
        if r:
            return i, r
    return None


def test_load_phase_low_ram_is_ignored():
    assert run(G.Guard(100), [(100, 2000, False)] * 5) is None


def test_load_phase_hard_swap_aborts():
    i, r = run(G.Guard(100), [(100, 50000, False), (100 + 8193, 50000, False)])
    assert i == 1 and "8192" in r


def test_swap_and_low_avail_after_health():
    assert run(G.Guard(0), [(2500, 20000, True)]) is None                     # swap up but RAM fine
    assert run(G.Guard(0), [(1000, 10000, True)]) is None                     # RAM low but no swap growth
    i, r = run(G.Guard(0), [(2500, 10000, True)])
    assert i == 0 and "MemAvailable" in r


def test_hard_floor_needs_two_consecutive_samples():
    g = G.Guard(0)
    assert run(g, [(0, 3000, True), (0, 9000, True), (0, 3000, True)]) is None
    assert run(G.Guard(0), [(0, 3000, True), (0, 3500, True)])[0] == 1


def test_read_mem_parses_meminfo(tmp_path):
    f = tmp_path / "m"
    f.write_text("MemAvailable:   16777216 kB\nSwapTotal: 4194304 kB\nSwapFree: 3145728 kB\n")
    assert G.read_mem(str(f)) == (1024, 16384)


def test_runner_kills_group_and_logs(tmp_path, monkeypatch):
    seq = iter([(0, 50000)] + [(9000, 50000)] * 20)
    monkeypatch.setattr(G, "read_mem", lambda path="/proc/meminfo": next(seq))
    note = tmp_path / "LOG"
    rc = G.main(["--interval", "0.05", "--out", str(tmp_path), "--note", str(note), "--", sys.executable, "-c", "import time; time.sleep(30)"])
    assert rc == 98 and (tmp_path / "GUARD_ABORT").exists() and "GUARD ABORT" in note.read_text()
