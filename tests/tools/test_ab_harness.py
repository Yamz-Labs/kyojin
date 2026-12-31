"""CPU tests of tools/ab_harness.py (fake probes, fake servers, python -c commands)."""
import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import ab_harness as ab


# ---------------------------------------------------------------- schedule
def test_schedule_two_arms_abba_baab():
    flat = ["".join(b) for b in ab.schedule(["A", "B"], 4)]
    assert flat == ["ABBA", "BAAB"]
    assert "".join(ab.flatten(ab.schedule(["A", "B"], 6))) == "ABBABAABABBA"


@pytest.mark.parametrize("arms,reps,style", [
    (["A", "B"], 4, "abba"), (["A", "B"], 5, "abba"), (["A", "B", "C"], 6, "abba"),
    (["A", "B", "C"], 6, "latin"), (["A", "B", "C", "D"], 8, "abba")])
def test_schedule_balanced(arms, reps, style):
    flat = ab.flatten(ab.schedule(arms, reps, style))
    for a in arms:
        assert flat.count(a) == reps
    # never all-of-one-arm in a row
    assert max(len(list(g)) for _, g in __import__("itertools").groupby(flat)) <= 2
    # each arm appears in different positions (counterbalanced first slot)
    blocks = ab.schedule(arms, reps, style)
    if len(blocks) >= len(arms):
        assert len({b[0] for b in blocks}) == len(arms)


def test_schedule_three_arms_position_balance():
    blocks = ab.schedule(["A", "B", "C"], 6, "abba")  # 3 blocks of 6
    pos = {a: 0 for a in "ABC"}
    for b in blocks:
        for i, a in enumerate(b):
            pos[a] += i
    assert len(set(pos.values())) == 1  # same mean position for every arm


# ------------------------------------------------------------------- stats
def test_arm_stats_known():
    s = ab.arm_stats([10.0, 12.0, 14.0, 16.0])
    assert s["mean"] == 13.0 and s["min"] == 10 and s["max"] == 16
    assert s["std"] == pytest.approx(2.581989, abs=1e-5)
    assert s["rel_spread_pct"] == pytest.approx(100 * 6 / 13)
    assert s["ci95_half"] == pytest.approx(3.182 * 2.581989 / 2, abs=1e-3)


def test_paired_delta_known():
    samples = []
    for blk, (a, b) in enumerate([(100, 110), (100, 112), (100, 108)]):
        samples += [{"arm": "A", "block": blk, "value": a}, {"arm": "B", "block": blk, "value": b}]
    d = ab.paired_delta(samples)
    assert d["mean_pct"] == pytest.approx(10.0)
    assert d["std_pct"] == pytest.approx(2.0)
    assert d["ci95_half_pct"] == pytest.approx(4.303 * 2 / 3 ** 0.5, abs=1e-3)


def _delta(mean, half):
    return {"mean_pct": mean, "ci95_half_pct": half, "ci95_pct": [mean - half, mean + half]}


@pytest.mark.parametrize("delta,hib,expected", [
    (_delta(5.0, 0.5), True, "SHIP-WIN"),
    (_delta(-5.0, 0.5), True, "KILL-LOSS"),
    (_delta(0.5, 0.4), True, "KILLED-NO-GAIN"),
    (_delta(5.0, 1.5), True, "INCONCLUSIVE"),
    (_delta(-5.0, 0.5), False, "SHIP-WIN"),      # latency went down
    (_delta(5.0, 0.5), False, "KILL-LOSS"),
    (_delta(2.5, 0.3), True, "SHIP-WIN"),
    (_delta(1.0, 0.2), True, "KILLED-NO-GAIN"),   # below threshold
])
def test_verdict_table(delta, hib, expected):
    assert ab.verdict(delta, 2.0, hib, reps=4)[0] == expected


def test_verdict_inconclusive_reps_hint():
    v, _, noise, extra = ab.verdict(_delta(5.0, 2.0), 2.0, True, reps=4)
    assert v == "INCONCLUSIVE" and noise == 2.0 and extra == 12  # 4*4 - 4


def test_verdict_single_block_inconclusive():
    d = ab.paired_delta([{"arm": "A", "block": 0, "value": 1.0}, {"arm": "B", "block": 0, "value": 2.0}])
    assert ab.verdict(d)[0] == "INCONCLUSIVE"


# ----------------------------------------------------------------- parsing
def test_parse_number():
    assert ab.parse_number("12.5\n") == 12.5
    assert ab.parse_number("noise\n7\n") == 7.0
    assert ab.parse_number("x tok/s: 33.5 and tok/s: 41.25", r"tok/s: ([\d.]+)") == 41.25
    assert ab.parse_number("took 9 ms", r"\d+") == 9.0
    with pytest.raises(ValueError):
        ab.parse_number("nothing", r"tok/s: ([\d.]+)")


# ------------------------------------------------------------ temperature
class FakeClock:
    def __init__(self):
        self.t = 0.0
    def now(self):
        return self.t
    def sleep(self, s):
        self.t += s


def test_gate_passes_immediately():
    c = FakeClock()
    g = ab.temp_gate(lambda: 60.0, 70, 2, clock=c.now, sleep=c.sleep)
    assert g == {"temp": 60.0, "hot": False, "waited": 0.0}


def test_gate_waits_for_cooldown_and_band():
    c = FakeClock()
    temps = iter([85, 80, 75, 71, 69] + [68.5] * 100)
    g = ab.temp_gate(lambda: next(temps), 70, 2, poll=5, clock=c.now, sleep=c.sleep)
    assert not g["hot"] and g["temp"] == 68.5 and g["waited"] > 0
    # temp is <= target from the 5th reading, but the 60 s window still holds 85: spread gates
    assert g["waited"] > 60


def test_gate_times_out_and_flags_hot():
    c = FakeClock()
    g = ab.temp_gate(lambda: 90.0, 70, 2, timeout=30, poll=5, clock=c.now, sleep=c.sleep)
    assert g["hot"] and g["temp"] == 90.0 and g["waited"] >= 30


def test_gate_no_sensor_passes():
    assert ab.temp_gate(lambda: None)["temp"] is None


def test_sysfs_probe(tmp_path):
    (tmp_path / "temp1_input").write_text("64500\n")
    (tmp_path / "temp2_input").write_text("58000\n")
    assert ab.make_probe(sysfs_glob=str(tmp_path / "temp*_input"))() == 64.5
    assert ab.make_probe(cmd="echo 55")() == 55.0


# ---------------------------------------------------------------- lifecycle
def _arms(log, fail_at=None, ready=None):
    vals = {"A": iter(range(1000, 2000)), "B": iter(range(1100, 2100))}

    def mk(name):
        def measure():
            log.append("measure " + name)
            if fail_at is not None and log.count("measure " + name) >= fail_at:
                raise RuntimeError("boom")
            return float(next(vals[name]))
        return ab.Arm(name, measure, lambda: log.append("start " + name),
                      lambda: log.append("stop " + name), ready)
    return {"A": mk("A"), "B": mk("B")}


def test_fresh_server_per_arm_run():
    log = []
    samples = ab.run_experiment(_arms(log), reps=4, warm=2)
    assert len(samples) == 8
    assert log.count("start A") == log.count("stop A") == 4
    assert log.count("start B") == log.count("stop B") == 4
    assert log.count("measure A") == 4 * 3  # warm 2 + 1 timed, per run
    # every start is followed by its stop before the next start
    ev = [e for e in log if e.startswith(("start", "stop"))]
    for i in range(0, len(ev), 2):
        assert ev[i].startswith("start") and ev[i + 1].startswith("stop")
    assert [s["order"] for s in samples] == list(range(8))
    assert all({"arm", "temp_before", "temp_after", "hot", "t_start", "t_end"} <= set(s) for s in samples)


def test_stop_called_on_exception():
    log = []
    with pytest.raises(RuntimeError):
        ab.run_experiment(_arms(log, fail_at=1), reps=2, warm=1)
    assert log[-1].startswith("stop") and log.count("start A") == log.count("stop A") == 1


def test_stop_called_when_ready_times_out():
    log = []
    c = FakeClock()
    arms = _arms(log, ready=lambda: False)
    with pytest.raises(TimeoutError):
        ab.run_experiment(arms, reps=2, warm=0, ready_timeout=3, clock=c.now, sleep=c.sleep)
    assert log == ["start A", "stop A"]


def test_hot_flag_recorded():
    log = []
    c = FakeClock()
    s = ab.run_experiment(_arms(log), reps=2, warm=0, probe=lambda: 95.0, temp_target=70,
                          temp_timeout=10, temp_poll=5, clock=c.now, sleep=c.sleep)
    assert all(x["hot"] and x["temp_before"] == 95.0 and x["temp_after"] == 95.0 for x in s)
    assert ab.analyse(s)["hot_samples"] == len(s) == 4


def test_ready_url_poll():
    hits = {"n": 0}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            hits["n"] += 1
            self.send_response(503 if hits["n"] < 3 else 200)
            self.end_headers()
        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        ab.wait_ready("http://127.0.0.1:%d/health" % srv.server_port, timeout=10, poll=0.01)
    finally:
        srv.shutdown()
    assert hits["n"] == 3


# --------------------------------------------------------------------- CLI
def _script(tmp_path, name, base, step):
    """A python -c style command: prints base + small deterministic jitter from a counter file."""
    cnt = tmp_path / (name + ".cnt")
    cnt.write_text("0")
    code = ("import sys;p=sys.argv[1];n=int(open(p).read());open(p,'w').write(str(n+1));"
            "print('result tok/s: %%.3f'%%(%s+%s*((n*7)%%5-2)*0.05))" % (base, step))
    return '"%s" -c "%s" %s' % (sys.executable, code, cnt)


def test_cli_run_end_to_end(tmp_path, capsys):
    out = tmp_path / "r.json"
    logf = tmp_path / "srv.log"
    srv = '"%s" -c "import sys;open(sys.argv[1],\'a\').write(sys.argv[2]+\'\\n\')" %s ' % (sys.executable, logf)
    rc = ab.main(["run", "--a", _script(tmp_path, "a", 100, 1), "--b", _script(tmp_path, "b", 110, 1),
                  "--start-a", srv + "startA", "--start-b", srv + "startB", "--stop", srv + "stop",
                  "--regex", r"tok/s: ([\d.]+)", "--reps", "6", "--warm", "1", "--temp-cmd", "echo 50",
                  "--temp-poll", "0.01", "--unit", "tok/s", "--out", str(out)])
    assert rc == 0
    res = json.loads(out.read_text())
    assert res["verdict"] == "SHIP-WIN"
    assert len(res["samples"]) == 12 and res["hot_samples"] == 0
    assert res["samples"][0]["temp_before"] == 50.0
    assert res["improvement_pct"] == pytest.approx(10.0, abs=1.0)
    lines = logf.read_text().split()
    assert lines.count("startA") == 6 and lines.count("startB") == 6 and lines.count("stop") == 12
    line = capsys.readouterr().out
    assert "(tok/s)" in line and "->" in line and "SHIP-WIN" in line and "n=6" in line
    # report subcommand
    assert ab.main(["report", str(out)]) == 0
    assert "paired delta" in capsys.readouterr().out


def test_cli_null_and_lower_is_better(tmp_path, capsys):
    out = tmp_path / "n.json"
    cmd = _script(tmp_path, "a", 100, 0.2)
    assert ab.main(["null", "--a", cmd, "--regex", r"tok/s: ([\d.]+)", "--reps", "8", "--warm", "0",
                    "--temp-cmd", "echo 50", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["null"] and res["verdict"] in ("NULL-OK", "NULL-NOISY")
    assert res["noise_pct"] is not None

    out2 = tmp_path / "l.json"
    ab.main(["run", "--a", _script(tmp_path, "a2", 100, 0.1), "--b", _script(tmp_path, "b2", 80, 0.1),
             "--regex", r"tok/s: ([\d.]+)", "--reps", "6", "--warm", "0", "--lower-is-better",
             "--temp-cmd", "echo 50", "--out", str(out2)])
    assert json.loads(out2.read_text())["verdict"] == "SHIP-WIN"
