#!/usr/bin/env python3
"""Interleaved A/B pair job: one runner DRV that wraps a single-arm speed driver.

Started by a job runner like any other driver:
  python <tree>/tools/ab_pair_job.py --cell decode --tree-a T1 --tree-b T2 \
      --cell-args '--gguf M.gguf --depths 1024' --reps 12 --out DIR --port 8417
  python <tree>/tools/ab_pair_job.py --cell serve_bench --env-a '' --env-b 'KYOJIN_X=0' ...

Every arm-run starts a FRESH cell process (the cell driver loads the model / starts
its own server), in its own process group; the harness schedule is ABBA/BAAB,
with an optional untimed pre-warm run and a GPU temperature gate before each
timed run. Output: DIR/ab_pair.json (ab_harness JSON + meta), a text block with the
old drivers' MEASURE_RULE line schema, and one GAINS_LOG v2 tail line.
Stdlib only; the measurement logic lives in tools/ab_harness.py.
"""
import argparse
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ab_harness as ab  # noqa: E402

REFUSED_PORTS = (8200, 8172, 8175, 8176, 8391, 8392)
MIN_DECISION_REPS = 12
VOID_SPREAD_PCT = 5.0
_NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


# ----------------------------------------------------------- cell adapters
def _floats(s):
    return [float(x) for x in re.findall(_NUM, s)]


def _last_by_key(pairs):
    out = {}
    for k, v in pairs:
        out[k] = v          # later try of the same key replaces the earlier one
    return out


def ex_decode(text, key=None, metric=None):
    """decode_job: `MEASURE_RULE depth D try K: reps [ms/token ...] spread S %`."""
    rows = re.findall(r"^MEASURE_RULE depth (\d+) try \d+: reps \[([^\]]*)\]", text, re.M)
    by = _last_by_key((d, _floats(r)) for d, r in rows)
    return _pick(by, key, "depth")


def ex_prefill(text, key=None, metric=None):
    """prefill_job: `MEASURE_RULE L=L try K: tok/s [..] spread S %`."""
    rows = re.findall(r"^MEASURE_RULE L=(\d+) try \d+: tok/s \[([^\]]*)\]", text, re.M)
    by = _last_by_key((d, _floats(r)) for d, r in rows)
    return _pick(by, key, "L")


def ex_serve_bench(text, key=None, metric=None):
    """serve_bench_job: `RESULT <label>__point_<L>.json {... "decode_tps": x, ... "prefill_tps": y ...}`."""
    metric = metric or "decode_tps"
    rows = []
    for m in re.finditer(r"^RESULT \S*?__point_(\d+)\.json (\{.*)$", text, re.M):
        mm = re.search(r'"%s": (%s)' % (re.escape(metric), _NUM), m.group(2))
        if mm:
            rows.append((m.group(1), [float(mm.group(1))]))
    return _pick(_last_by_key(rows), key, "L")


def ex_mu(text, key=None, metric=None):
    """mu_driver: `MU <tag> N=<n> rep=<r> agg=<tok/s> per_user_med=.. wall=..` (key = N)."""
    metric = metric or "agg"
    by = {}
    for m in re.finditer(r"^MU \S+ N=(\d+) rep=\d+ .*?\b%s=(%s)" % (re.escape(metric), _NUM), text, re.M):
        by.setdefault(m.group(1), []).append(float(m.group(2)))
    return _pick(by, key, "N")


def ex_cmd(text, key=None, metric=None):
    """generic cell: `metric` is the regex (group 1 if present); last match wins."""
    if not metric:
        raise ValueError("cell cmd needs --regex")
    return "cmd", [ab.parse_number(text, metric)]


def _pick(by, key, name):
    if not by:
        raise ValueError("cell output has no %s line" % name)
    k = str(key) if key is not None else sorted(by, key=int)[0]
    if k not in by:
        raise ValueError("cell output has no %s=%s (have %s)" % (name, k, sorted(by)))
    if not by[k]:
        raise ValueError("empty reps for %s=%s" % (name, k))
    return k, by[k]


# cell -> how to build the command, how to read the metric
CELLS = {
    "decode": dict(script="tools/inkling2/decode_job.py", extract=ex_decode, higher_is_better=False,
                   unit="ms/token", key_name="depth", rule_fmt="depth %s", port=False),
    "prefill": dict(script="tools/inkling2/prefill_job.py", extract=ex_prefill, higher_is_better=True,
                    unit="tok/s", key_name="L", rule_fmt="L=%s", port=False),
    "serve_bench": dict(script="tools/inkling2/serve_bench_job.py", extract=ex_serve_bench,
                        higher_is_better=True, unit="tok/s", key_name="L", rule_fmt="L=%s", port=True),
    # model-agnostic cell: --cell-args is the whole command, --regex reads the number
    "cmd": dict(script=None, extract=ex_cmd, higher_is_better=True, unit="", key_name="cell",
                rule_fmt="cell %s", port=False),
    # mu_driver is not inside a tree: pass --cell-script (or MU_DRIVER env)
    "mu": dict(script=None, extract=ex_mu, higher_is_better=True, unit="tok/s",
               key_name="N", rule_fmt="N=%s", port=True),
}


def has_flag(argv, flag):
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def build_cell_cmd(cell, script, cell_args, out_dir, port, python=None):
    """argv list for one arm-run. {OUT}/{PORT} placeholders are expanded in cell_args;
    --out and (for server cells) --port are appended when the user did not give them."""
    spec = CELLS[cell]
    args = shlex.split(cell_args.replace("{OUT}", out_dir).replace("{PORT}", str(port or "")))
    if cell == "cmd":
        return args
    if not has_flag(args, "--out"):
        args += ["--out", out_dir]
    if spec["port"] and port and not has_flag(args, "--port"):
        args += ["--port", str(port)]
    return [python or sys.executable, "-u", script] + args


def check_port(port):
    if port in REFUSED_PORTS:
        raise SystemExit("ab_pair_job: refusing protected port %d" % port)


def parse_env(s):
    env = {}
    for tok in shlex.split(s or ""):
        if "=" not in tok:
            raise SystemExit("ab_pair_job: bad env token %r (want K=V)" % tok)
        k, v = tok.split("=", 1)
        env[k] = v
    return env


# --------------------------------------------------------- process control
class GroupProc:
    """One cell run in its own session; stop() kills only that process group."""

    def __init__(self, argv, cwd, env, log_path, timeout):
        self.argv, self.cwd, self.env, self.log_path, self.timeout = argv, cwd, env, log_path, timeout
        self.p = None

    def run(self):
        with open(self.log_path, "wb") as log:
            self.p = subprocess.Popen(self.argv, cwd=self.cwd, env=self.env, stdout=log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = self.p.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                self.stop()
                raise RuntimeError("cell timed out after %ss (group killed)" % self.timeout)
        return rc

    def stop(self):
        p = self.p
        if p is None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)       # pgid == pid (start_new_session)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
        self.p = None


class CellArm:
    """ab_harness Arm whose measure() = one fresh cell process -> mean of its reps."""

    def __init__(self, name, cfg, extras):
        self.name, self.cfg, self.extras, self.run_no, self.cur = name, cfg, extras, 0, None
        self.arm = ab.Arm(name, self.measure, None, self.stop, None)

    def measure(self):
        c = self.cfg
        self.run_no += 1
        tag = "%s_run%02d" % (self.name, self.run_no)
        out_dir = os.path.join(c["out"], tag)
        os.makedirs(out_dir, exist_ok=True)
        argv = build_cell_cmd(c["cell"], None if c["cell"] == "cmd" else c["script_for"](self.name), c["cell_args"], out_dir, c["port"])
        env = dict(os.environ)
        env.update(c["env_for"](self.name))
        env["AB_PAIR_ARM"] = self.name
        if c["port"]:
            env["PORT"] = str(c["port"])
        self.cur = GroupProc(argv, c["cwd_for"](self.name), env, os.path.join(out_dir, "cell.log"), c["cmd_timeout"])
        rc = self.cur.run()
        self.cur = None
        text = open(os.path.join(out_dir, "cell.log"), errors="replace").read()
        if rc != 0:
            raise RuntimeError("cell rc=%d, see %s" % (rc, os.path.join(out_dir, "cell.log")))
        key, reps = CELLS[c["cell"]]["extract"](text, c["key"], c["metric"])
        self.extras.append({"arm": self.name, "run": self.run_no, "key": key, "reps": reps, "log": out_dir})
        return statistics.fmean(reps)

    def stop(self):
        if self.cur is not None:
            self.cur.stop()
            self.cur = None


# ------------------------------------------------------------------ output
def rule_lines(res, cell, key, spec):
    """One MEASURE_RULE line per arm, same shape as the single-arm drivers
    (`MEASURE_RULE depth 1024 try 1: reps [..] spread S %[ VOID]`), plus the arm name."""
    lines = []
    for arm in sorted(res["arms"]):
        vals = [round(s["value"], 1) for s in sorted(res["samples"], key=lambda s: s["order"]) if s["arm"] == arm]
        st = res["arms"][arm]
        sp = st["rel_spread_pct"]
        unit = "" if cell == "decode" else spec["unit"] + " "
        lines.append("MEASURE_RULE %s arm %s try 1: %sreps %s spread %.1f %%%s" % (
            spec["rule_fmt"] % key if key is not None else spec["key_name"], arm, unit, vals,
            sp if sp is not None else 0.0, " VOID" if sp is not None and sp > VOID_SPREAD_PCT else ""))
    return lines


def gains_tail(res, scan):
    """`before -> after (unit, ctx) +x.x % +- y.y % (n=k, noise z.z %) VERDICT`."""
    line = res["summary"]
    if scan:
        v = res["verdict"]
        assert line.count(v) >= 1
        line = line.replace(v, "SCAN(%s) SCAN, not a ship/kill decision" % v, 1)
    return line


def pair_output(res, cell, key, scan, spec, null, reps):
    out = rule_lines(res, cell, key, spec)
    out.append("AB_PAIR cell %s %s reps %d order %s" % (
        cell, "null(A/A)" if null else "A/B", reps,
        "".join(s["arm"] for s in sorted(res["samples"], key=lambda s: s["order"]))))
    if scan:
        out.append("VERDICT SCAN, not a ship/kill decision (n=%d < %d reps): %s" % (
            reps, MIN_DECISION_REPS, res["verdict"]))
    else:
        out.append("VERDICT %s" % res["verdict"])
    out.append("GAINS_LOG " + gains_tail(res, scan))
    return "\n".join(out)


# -------------------------------------------------------------------- main
def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cell", choices=sorted(CELLS))
    p.add_argument("--tree-a"), p.add_argument("--tree-b")
    p.add_argument("--tree", help="tree for env mode (default: the tree holding this script)")
    p.add_argument("--env-a", default=""), p.add_argument("--env-b", default="")
    p.add_argument("--cell-args", default="", help="passed to the cell driver unchanged ({OUT}, {PORT} expanded)")
    p.add_argument("--cell-script", help="override the cell driver path (mu: required; relative to each tree if not absolute and in tree mode)")
    p.add_argument("--key", help="depth / L / N to measure (default: smallest present)")
    p.add_argument("--metric", help="serve_bench: decode_tps (default) or prefill_tps; mu: agg or per_user_med")
    p.add_argument("--regex", help="cell cmd: number regex (group 1 if present; last match)")
    p.add_argument("--higher-is-better", action="store_true", help="cell cmd: default is lower-is-better (latency)")
    p.add_argument("--unit", default="", help="cell cmd: unit label")
    p.add_argument("--reps", type=int, default=MIN_DECISION_REPS)
    p.add_argument("--warm", type=int, default=0, help="untimed full cell runs before each timed run (cells also settle+warm internally)")
    p.add_argument("--temp-target", type=float, default=70)
    p.add_argument("--band", type=float, default=2.0)
    p.add_argument("--temp-timeout", type=float, default=900)
    p.add_argument("--temp-cmd"), p.add_argument("--sysfs-glob")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "0") or 0))
    p.add_argument("--cmd-timeout", type=float, default=None, help="per cell run, seconds")
    p.add_argument("--threshold-pct", type=float, default=2.0)
    p.add_argument("--null", action="store_true", help="A vs A: calibrate the cell's noise")
    p.add_argument("--label", default="")
    p.add_argument("--out", default="ab_pair_out")
    p.add_argument("--self-test", action="store_true")
    return p


def resolve(args):
    """-> cfg for CellArm. Tree mode if --tree-a/--tree-b, else env mode."""
    spec = CELLS[args.cell]
    tree_mode = bool(args.tree_a or args.tree_b)
    if tree_mode and not (args.tree_a and args.tree_b):
        raise SystemExit("ab_pair_job: --tree-a and --tree-b go together")
    if tree_mode and (args.env_a or args.env_b):
        raise SystemExit("ab_pair_job: use either trees or envs, not both")
    own_tree = os.path.abspath(args.tree or os.path.join(HERE, ".."))
    trees = {"A": args.tree_a or own_tree, "B": args.tree_b or own_tree}
    envs = {"A": parse_env(args.env_a), "B": parse_env(args.env_b)}
    if args.null:
        trees["B"], envs["B"] = trees["A"], envs["A"]

    def script_for(arm):
        s = args.cell_script or spec["script"] or os.environ.get("MU_DRIVER")
        if not s:
            raise SystemExit("ab_pair_job: cell %s needs --cell-script (or MU_DRIVER)" % args.cell)
        return s if os.path.isabs(s) else os.path.join(trees[arm], s)

    def env_for(arm):
        e = dict(envs[arm])
        e["PYTHONPATH"] = os.pathsep.join(x for x in (trees[arm], os.environ.get("PYTHONPATH", "")) if x)
        return e

    return dict(cell=args.cell, cell_args=args.cell_args, key=args.key, metric=args.metric,
                port=args.port or None, out=os.path.abspath(args.out), cmd_timeout=args.cmd_timeout,
                script_for=script_for, env_for=env_for, cwd_for=lambda arm: trees[arm],
                trees=trees, envs=envs)


def run(args, probe=None):
    if args.port:
        check_port(args.port)
    if args.reps < 2:
        raise SystemExit("ab_pair_job: --reps must be >= 2")
    cfg = resolve(args)
    os.makedirs(cfg["out"], exist_ok=True)
    spec = dict(CELLS[args.cell])
    if args.cell == "cmd":
        spec.update(higher_is_better=args.higher_is_better, unit=args.unit or "-")
        if not args.regex:
            raise SystemExit("ab_pair_job: cell cmd needs --regex")
        cfg["metric"] = args.regex
    extras = []
    arms = {n: CellArm(n, cfg, extras).arm for n in ("A", "B")}
    probe = probe or ab.make_probe(args.temp_cmd, args.sysfs_glob)
    t0 = time.time()
    samples = ab.run_experiment(arms, args.reps, args.warm, probe, args.temp_target, args.band,
                                args.temp_timeout, 5.0, 120.0)
    scan = args.reps < MIN_DECISION_REPS
    key = extras[-1]["key"] if extras else args.key
    ctx = "%s %s" % (spec["key_name"], key)
    res = ab.analyse(samples, threshold_pct=args.threshold_pct, higher_is_better=spec["higher_is_better"],
                     reps=args.reps, unit="%s, %s" % (spec["unit"], ctx), null=args.null,
                     label=args.label or ("%s %s" % (args.cell, "null" if args.null else "A/B")))
    res["meta"] = {"cell": args.cell, "scan": scan, "reps": args.reps, "warm": args.warm, "key": key,
                   "trees": cfg["trees"], "envs": cfg["envs"], "cell_args": args.cell_args,
                   "port": args.port or None, "secs": round(time.time() - t0, 1), "runs": extras}
    text = pair_output(res, args.cell, key, scan, spec, args.null, args.reps)
    res["text"] = text
    with open(os.path.join(cfg["out"], "ab_pair.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    with open(os.path.join(cfg["out"], "ab_pair.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text, flush=True)
    return res


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.cell:
        raise SystemExit("ab_pair_job: --cell is required")
    try:
        run(args)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print("DRIVER_FAIL ab_pair_job: %r" % (e,), flush=True)
        return 1
    return 0


# --------------------------------------------------------------- self-test
FAKE_CELL = r'''
import os, sys
arm = os.environ.get("AB_PAIR_ARM", "?")
base = float(os.environ.get("FAKE_BASE", "100"))
val = base * (1.0 + float(os.environ.get("FAKE_GAIN", "0")))
out = sys.argv[sys.argv.index("--out") + 1]
open(os.path.join(out, "touched"), "w").write(arm)
print("MEASURE_RULE depth 1024 try 1: reps [%.1f, %.1f, %.1f] spread 0.0 %%" % (val, val, val))
'''


def self_test():
    import tempfile
    # adapters against real log lines
    assert ex_decode("MEASURE_RULE depth 1024 try 1: reps [12.9, 12.9, 11.9] spread 8.2 % VOID\n"
                     "MEASURE_RULE depth 1024 try 2: reps [11.9, 11.8, 11.8] spread 1.0 %\n")[1] == [11.9, 11.8, 11.8]
    assert ex_prefill("MEASURE_RULE settle 20 s then one warm decode prefill L=8192\n"
                      "MEASURE_RULE L=8192 try 1: tok/s [2843.4, 2846.6] spread 0.1 %\n") == ("8192", [2843.4, 2846.6])
    assert ex_serve_bench('RESULT x__point_32768.json {"L": 32768, "decode_tps": 34.8, "prefill_tps": 1178.0, "reps": []}\n',
                          metric="prefill_tps")[1] == [1178.0]
    assert ex_mu("MU cq2 N=2 rep=0 agg=179.8 per_user_med=90.2 wall=2.85\nMU cq2 N=2 rep=1 agg=180.1 per_user_med=90.4 wall=2.84\n",
                 key=2)[1] == [179.8, 180.1]
    for port in REFUSED_PORTS:
        try:
            check_port(port)
        except SystemExit:
            continue
        raise AssertionError("port %d not refused" % port)
    with tempfile.TemporaryDirectory() as d:
        fake = os.path.join(d, "fake_cell.py")
        open(fake, "w").write(FAKE_CELL)
        base = ["--cell", "decode", "--cell-script", fake, "--cell-args", "--depths 1024", "--temp-cmd", "echo 40",
                "--temp-timeout", "1"]
        # 1) env mode, B 5 % lower ms/token (lower is better) -> improvement ~ +5 %, 12 reps decision
        r = run(build_parser().parse_args(base + ["--env-a", "FAKE_GAIN=0", "--env-b", "FAKE_GAIN=-0.05",
                                                  "--reps", "12", "--out", os.path.join(d, "o1")]))
        assert r["meta"]["scan"] is False and r["verdict"] == "INCONCLUSIVE" or r["verdict"] == "SHIP-WIN", r["verdict"]
        order = "".join(s["arm"] for s in sorted(r["samples"], key=lambda s: s["order"]))
        assert order.startswith("ABBABAAB") and order.count("A") == 12, order
        assert abs(r["improvement_pct"] - 5.0) < 0.01, r["improvement_pct"]
        assert r["verdict"] == "INCONCLUSIVE" or r["verdict"] == "SHIP-WIN"
        assert "MEASURE_RULE depth 1024 arm A try 1: reps [" in r["text"] and "GAINS_LOG 100 -> 95" in r["text"]
        # zero noise -> CI half 0 -> must decide
        assert r["verdict"] == "SHIP-WIN", r["verdict"]
        assert os.path.exists(os.path.join(d, "o1", "ab_pair.json"))
        # 2) SCAN label with 4 reps, null mode
        r = run(build_parser().parse_args(base + ["--env-a", "FAKE_GAIN=0", "--env-b", "FAKE_GAIN=0.5", "--reps", "4",
                                                  "--null", "--out", os.path.join(d, "o2")]))
        assert "SCAN, not a ship/kill decision" in r["text"] and r["verdict"] == "NULL-OK", r["text"]
        assert abs(r["arms"]["B"]["mean"] - 100) < 1e-9          # null: B really ran arm A's env
        # 2b) generic cmd cell: arbitrary command + regex, lower-is-better default
        r = run(build_parser().parse_args([
            "--cell", "cmd", "--regex", r"LAT=([\d.]+)", "--unit", "ms", "--temp-cmd", "echo 40", "--reps", "4",
            "--cell-args", "%s -c \"import os;print('LAT=%%s' %% (50 if os.environ['AB_PAIR_ARM']=='A' else 40))\"" % sys.executable,
            "--out", os.path.join(d, "o2b")]))
        assert abs(r["improvement_pct"] - 20.0) < 0.01 and "SCAN" in r["text"], r["text"]
        assert "MEASURE_RULE cell cmd" in r["text"]
        # 3) failing cell -> sample error propagates; no stray process group left
        bad = os.path.join(d, "bad.py")
        open(bad, "w").write("import sys; sys.exit(3)")
        a = build_parser().parse_args(["--cell", "decode", "--cell-script", bad, "--temp-cmd", "echo 40",
                                       "--reps", "2", "--out", os.path.join(d, "o3")])
        try:
            run(a)
        except RuntimeError as e:
            assert "rc=3" in str(e)
        else:
            raise AssertionError("failing cell must raise")
        # 4) timeout kills the group (child sleeper too)
        slow = os.path.join(d, "slow.py")
        open(slow, "w").write("import subprocess,sys,time\nsubprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'])\ntime.sleep(60)")
        gp = GroupProc([sys.executable, slow], d, dict(os.environ), os.path.join(d, "slow.log"), 1)
        try:
            gp.run()
        except RuntimeError as e:
            assert "timed out" in str(e)
        else:
            raise AssertionError("timeout expected")
    print("ab_pair_job self-test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
