# SPDX-License-Identifier: MIT
"""tools/quick_bench.py on the CPU toy server (the real HTTP stack over a fake engine): one start, every step, the cap, the verdicts, the driver."""
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import matrix_bench as mb  # noqa: E402
import quick_bench as qb  # noqa: E402

TOY = os.path.join(ROOT, "tests", "tools", "fixtures", "toy_server.py")
QB = os.path.join(ROOT, "tools", "quick_bench.py")
KEY = mb.Haystack(seed=0).key
STEPS = ["load", "warm", "prefill_1K", "decode_1K", "prefill_4K", "decode_4K", "users_4", "users_16", "users_100", "passkey"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def machine(**kw):
    return {"python": sys.executable, "port": free_port(), "expect": {"engine": "toy"}, "env": {"TOY_REPLY": f"the pass key is {KEY}. " * 8},
            "server": ["{python}", TOY, "--port", "{port}"], **kw}


def spec(tmp_path, targets=None, cap=60, args=("--ctx", "20000", "--delay", "0.001"), **kw):
    m = machine(**kw)
    cfg = {"machines": {"m0": m}, "models": {"toy": {"m0": {"args": list(args), "best": targets or {}}}}}
    return qb.build_spec(cfg, "m0", "toy", targets_v2=[], flat=0.15, cap=cap, tag="t", sha="abc", out=str(tmp_path), ctx_steps=(1024, 4096))


def run(s, **kw):
    return subprocess.run([sys.executable, QB, "run", "--spec", json.dumps(s)], capture_output=True, text=True, timeout=120, **kw)


def rows_of(tmp_path):
    return [json.loads(x) for f in sorted(tmp_path.glob("*.jsonl")) for x in f.read_text().splitlines()]


def is_closed(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def test_one_start_measures_every_step(tmp_path):
    s = spec(tmp_path)
    p = run(s)
    rows = rows_of(tmp_path)
    last = qb.latest(rows)
    assert [c for _, _, c in last] == STEPS + ["end"], p.stdout + p.stderr
    assert (tmp_path / "t-m0-toy.log").read_text().count("toy server on") == 1             # one server start for all of it
    for r in rows:
        assert len(r["load"]) == 2 and r["ncpu"] and r["sha"] == "abc" and r["verdict"]
    by = {c: r for (_, _, c), r in last.items()}
    assert by["prefill_4K"]["prompt_tokens"] > 3000 and by["decode_4K"]["value"] > 0
    assert by["users_100"]["users_ok"] == 100 and by["passkey"]["verdict"] == "OK" and by["passkey"]["prompt_tokens"] > 4096
    assert by["end"]["verdict"] == "DONE" and is_closed(s["port"])


def test_a_miss_is_repeated_once_and_a_hit_never(tmp_path):
    p = run(spec(tmp_path, {"decode_1K": [1e9, "impossible"], "decode_4K": [1, "easy"], "prefill_4K": [1, "easy"]}))
    rows = rows_of(tmp_path)
    n = lambda cell: sum(r["cell"] == cell for r in rows)                                    # noqa: E731
    miss = [r for r in rows if r["cell"] == "decode_1K"]
    assert len(miss) == 2 and len(miss[1]["samples"]) == 2 and miss[1]["verdict"].startswith("MISS"), p.stdout
    assert miss[1]["value"] == max(miss[1]["samples"])
    assert n("passkey") == 1 and n("load") == 1


@pytest.mark.parametrize("value,target,want", [(97.1, 100, "OK"), (96.9, 100, "MISS"), (5, None, "NO TARGET"), (None, 100, "INVALID")])
def test_verdict_boundary_is_three_percent(value, target, want):
    assert qb.judge(value, target) == want


def test_flat_and_rising_rules_set_the_target():
    s = {"targets": {"prefill_32K": [500, "ref"]}, "flat": 0.15}
    assert qb.target_of(s, "prefill_32K", {"prefill_8K": 1000.0})[0] == 850.0                # the flat curve asks more than the reference
    assert qb.target_of(s, "prefill_32K", {"prefill_8K": 100.0}) == (500, "ref")
    assert qb.target_of(s, "users_16", {"users_4": 80.0, "decode_8K": 30.0})[0] == 80.0      # the aggregate keeps rising
    assert qb.target_of(s, "prefill_8K", {}) == (None, "")


def test_the_cap_cuts_the_run_keeps_the_rows_and_stops_the_server(tmp_path):
    s = spec(tmp_path, cap=qb.STOP_S + 8, args=("--ctx", "20000", "--delay", "0.2"))
    t0 = time.time()
    run(s)
    assert time.time() - t0 < s["cap"] + 5
    rows = rows_of(tmp_path)
    assert rows[0]["cell"] == "load" and rows[-1]["cell"] == "end" and rows[-1]["verdict"] == "CUT"
    assert is_closed(s["port"])


def test_sigterm_keeps_the_rows_and_stops_the_server(tmp_path):
    s = spec(tmp_path, args=("--ctx", "20000", "--delay", "0.2"))
    p = subprocess.Popen([sys.executable, QB, "run", "--spec", json.dumps(s)], stdout=subprocess.PIPE, text=True)
    p.stdout.readline()                                                                      # the load row is out: the server is up
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=30)
    assert rows_of(tmp_path)[-1]["verdict"] == "CUT" and is_closed(s["port"])


def test_a_cut_swallowed_on_the_way_comes_back(tmp_path):
    """open() and other C code clear the exception of a signal handler that runs inside them: the run went on, deaf to its cap and to SIGTERM"""
    code = ("import json, os, signal, sys, time\nsys.path.insert(0, sys.argv[1])\nimport quick_bench as qb\n"
            "def warm(self):\n    try:\n        os.kill(os.getpid(), signal.SIGTERM); time.sleep(5)\n    except qb.Cut:\n        pass\n    time.sleep(20)\n"
            "cls = next(c for c in vars(qb).values() if isinstance(c, type) and hasattr(c, 'go'))\ncls.warm = warm\n"
            "sys.exit(cls(json.loads(sys.argv[2])).go())\n")
    s, t0 = spec(tmp_path), time.time()
    p = subprocess.run([sys.executable, "-c", code, os.path.join(ROOT, "tools"), json.dumps(s)], capture_output=True, text=True, timeout=60)
    end = rows_of(tmp_path)[-1]
    assert end["verdict"] == "CUT" and "SIGTERM" in end["note"] and time.time() - t0 < 18 and is_closed(s["port"]), p.stderr


def test_a_context_that_does_not_fit_is_skipped_by_name(tmp_path):
    run(spec(tmp_path, args=("--ctx", "3000", "--delay", "0.001")))
    by = {r["cell"]: r for r in rows_of(tmp_path)}
    assert by["prefill_4K"]["verdict"] == "SKIP" and "3000" in by["prefill_4K"]["note"]
    assert by["users_100"]["users_ok"] == 100


def test_a_server_that_dies_is_a_fail_with_its_log(tmp_path):
    run(spec(tmp_path, args=("--no-such-flag",)))
    rows = rows_of(tmp_path)
    assert rows[0]["verdict"] == "FAIL" and "no-such-flag" in rows[0]["note"] and rows[-1]["cell"] == "end"


def test_a_foreign_engine_or_a_taken_port_is_never_measured(tmp_path):
    run(spec(tmp_path, expect={"engine": "kyojin_core", "native": True}))
    r = rows_of(tmp_path)
    assert [x["cell"] for x in r] == ["load", "end"] and r[0]["verdict"] == "FAIL" and "engine" in r[0]["note"]
    s = spec(tmp_path / "b")
    with socket.socket() as k:
        k.bind(("127.0.0.1", s["port"]))
        k.listen()
        run(s)
    assert "port" in rows_of(tmp_path / "b")[0]["note"]


def test_the_driver_runs_the_machines_in_parallel_each_under_its_lock(tmp_path):
    lock = tmp_path / "lock.py"
    lock.write_text("import os, subprocess, sys, time\nlane, cmd = sys.argv[1], sys.argv[2:]\nt0 = time.time()\nrc = subprocess.call(cmd)\n"
                    f"open({str(tmp_path)!r} + '/held.' + lane, 'a').write(f'{{t0}} {{time.time()}} ' + os.environ['GPULOCK_PRIO'] + '\\n')\nsys.exit(rc)\n")
    arg = ["--ctx", "3000", "--delay", "0.001"]
    cfg = {"machines": {n: machine(lock=[sys.executable, str(lock), n]) for n in ("a", "b")},
           "models": {"m1": {"a": {"args": arg}, "b": {"args": arg}}, "m2": {"a": {"args": ["--bad"]}}}}
    f = tmp_path / "cfg.json"
    f.write_text(json.dumps(cfg))
    out = tmp_path / "out"
    p = subprocess.run([sys.executable, QB, "drive", "--config", str(f), "--out", str(out), "--cap", "60"], capture_output=True, text=True, timeout=120)
    held = {n: [x.split() for x in (tmp_path / f"held.{n}").read_text().splitlines()] for n in ("a", "b")}
    assert len(held["a"]) == 2 and len(held["b"]) == 1                                       # one hold per model
    assert float(held["a"][0][0]) < float(held["b"][0][1]) and float(held["b"][0][0]) < float(held["a"][0][1])   # at the same time
    rows = [json.loads(x) for x in (out / "results.jsonl").read_text().splitlines()]
    ends = {(r["machine"], r["model"]) for r in rows if r["cell"] == "end"}
    assert ends == {("a", "m1"), ("b", "m1"), ("a", "m2")}, p.stdout + p.stderr
    table = (out / "summary.md").read_text()
    assert "users_100" in table and "FAIL" in table and p.returncode == 1                    # a failed model turns the exit code red


def test_the_driver_reads_the_flat_rule_and_the_targets():
    assert qb.flat_rule("- FLAT curves (within 12 %) from 8K to max context") == pytest.approx(0.12)
    with pytest.raises(SystemExit):
        qb.flat_rule("no such rule")
    t2 = [{"machine": "m0", "model": "x", "metric": "prefill", "ctx": "8K", "target": 300, "rule": "V1 parity"}]
    cfg = {"machines": {"m0": machine()}, "models": {"x": {"m0": {"best": {"prefill_8K": [9, "best"], "decode_8K": [7, "best"]}}}}}
    s = qb.build_spec(cfg, "m0", "x", targets_v2=t2, flat=0.15, cap=9, tag="t", sha="s", out="o")
    assert s["targets"] == {"prefill_8K": [300, "V1 parity"], "decode_8K": [7, "best"]}


def test_a_hold_longer_than_the_normal_class_asks_for_the_long_one():
    assert qb.prio_for(300) == "normal" and qb.prio_for(600) == "low"


def test_two_cards_of_one_host_mark_each_other(tmp_path):
    cfg = {"machines": {n: machine(ssh=h, tree="/t") for n, h in (("a", "h1"), ("b", "h1"), ("c", "h2"))}, "models": {"x": {n: {} for n in "abc"}}}
    f = tmp_path / "cfg.json"
    f.write_text(json.dumps(cfg))

    def peers(*extra):
        p = subprocess.run([sys.executable, QB, "drive", "--config", str(f), "--out", str(tmp_path / "o"), "--dry-run", *extra], capture_output=True, text=True)
        return [json.loads(shlex.split(shlex.split(x)[-1])[-1])["peers"] for x in p.stdout.splitlines() if x.startswith("ssh ")]
    assert peers() == [["b"], ["a"], []] and peers("--machines", "a") == [[]]
    assert not (tmp_path / "o").exists()                                                     # a dry run writes nothing


def test_a_miss_names_the_shared_host(tmp_path, capsys):
    r = qb.Run({**spec(tmp_path), "peers": ["b"]})
    r.row("decode_1K", "MISS", target=9)
    r.row("decode_1K", "OK", target=9)
    r.row("passkey", "MISS")
    got = [x["verdict"] for x in rows_of(tmp_path)]
    assert got[0] in ("MISS (shared host)", "MISS (busy host)") and got[1:] == ["OK", "MISS"]     # a wrong pass key is never the load's fault
