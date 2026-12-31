#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Where the wall of a SERVED run goes, any pack, any card: the engine thread's time by phase (exclusive), the decode rounds by row count and route
(replay / capture / eager), and what the clients saw. The step alone is tools/step_time.py; served tok/s = its number less what this table shows.
  wave    N chat users, 2 turns (tools/agent_bench.run_wave = the 4u / 8u cells): prompts, joins and leaves included. Repeated (wave,wave,wave,wave) it shows
          what the first bursts of a server pay; every wave has its own texts, or the later ones would find their prompts in the prefix cache
  steady  N streams that never stop (tools/host_gap.run): the window where all N decode
  gate    the frozen acceptance run (agentic_sessions_bench --real-gate: 4 agents, ~17-19K context, the pack's sampling, vision on), its wall cut by what the
          clients were waiting for: a first prompt, a later turn, 4 lanes decoding, fewer. Run it alone: --runs gate
usage: serve_timeline.py PACK [--device cuda] [--users 8] [--slots N] [--runs wave,steady | gate] [--max-tokens 128] [--ctx 10240]
       [--serve-arg=--k-bits --serve-arg=8] [--log server.log] [--json out.json]"""
import argparse
import collections
import json
import os
import signal
import socket
import statistics as st
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# (module, class or None, function, phase); a missing one is skipped: the table then shows its time in the caller
HOOKS = [
    ("server.engine", "Engine", "_wait_work", "idle"),
    ("server.engine", "Engine", "_admit", "admit"),
    ("engine.scheduler", "UnifiedRoundMixin", "_tick", "tick"),
    ("engine.scheduler", "UnifiedRoundMixin", "_leave", "leave"),
    ("engine.scheduler", "UnifiedRoundMixin", "_spec_round", "spec"),
    ("engine.scheduler", "UnifiedRoundMixin", "_forward_mixed", "mixed"),
    ("engine.scheduler", "UnifiedRoundMixin", "_forward_prefill", "prefill"),
    ("engine.scheduler", "UnifiedRoundMixin", "_slice_marks", "marks"),
    ("engine.scheduler", "UnifiedRoundMixin", "_forward_decode", "decode"),
    ("engine.scheduler", "UnifiedRoundMixin", "_push", "push"),
    ("engine.tick", "Tick", "_tok", "first token"),
    ("server.batch_engine", "BatchGraphEngine", "_vram_admits", "admit vram"),
    ("server.engine", "Engine", "_finish", "finish"),
    ("graph.sessions", "SessionPool", "_decode_batch_eager", "eager"),
    ("engine.pick", None, "pick_rows", "pick+wait"),
    ("engine.graph_decode_ops", None, "capture_into", "capture"),
    ("engine.graph_decode_ops", "Round", "_eager", "warm eager"),
    ("engine.lane_ops", None, "admit_lane", "admit lane"),
    ("graph.sessions", "SessionPool", "open", "open session"),
    ("graph.sessions", "SessionPool", "close", "close session"),
    ("graph.sessions", "SessionPool", "arena_get", "arena"),
    ("graph.sessions", "SessionPool", "arena_adopt", "arena adopt"),
    ("graph.arena", "SlotArena", "sync", "arena sync"),
    ("engine.lane_ops", None, "reuse_prefix", "prefix reuse"),
    ("engine.lane_ops", None, "request_pick", "sampler"),
    # inside an admission: what the lane's prefix costs (a conversation parked in host RAM and copied back)
    ("engine.host_park", "HostPark", "save", "park save"),
    ("engine.host_park", "HostPark", "load", "park load"),
    ("engine.host_park", "HostPark", "restored", "park marks"),
    ("engine.kv_disk_adapters", None, "torch_restore", "park restore"),
    ("server.batch_slots", "BatchSlotsMixin", "_clone_or_close", "clone prefix"),
    ("server.batch_slots", "BatchSlotsMixin", "prefix_deeper", "prefix deeper"),
    ("server.batch_slots", "BatchSlotsMixin", "_park_drafter", "park drafter"),
    ("graph.sessions", "SessionPool", "reuse_prefix", "rewind"),
    # a wave of stepper lanes (server/mlx_batch.Wave): "decode" holds the launch and the wait below, "mixed" / "prefill" their forward
    ("server.mlx_batch", None, "start", "wave start"),
    ("server.mlx_batch", "Wave", "close", "wave close"),
    ("server.mlx_batch", "Wave", "_batch_prefill", "pack prompts"),
    ("server.mlx_batch", "Wave", "_watch_queue", "watch queue"),
    ("backends.lane_store_mlx", "MlxLaneStore", "_decode", "token wait"),
    ("backends.lane_store_mlx", "MlxLaneStore", "keep", "keep"),
    ("backends.lane_store_mlx", "MlxLaneStore", "mark", "marks"),
    ("backends.lane_store_mlx", "MlxLaneStore", "spec_plan", "spec"),
    ("engine.graph_decode_ops", "CompiledRounds", "batch_launch", "launch"),
    ("engine.graph_decode_ops", "CompiledRounds", "batch_step", "sync step"),
    ("engine.graph_decode_ops", "Rounds", "batch_prefill", "prompt forward"),
    ("engine.graph_decode_ops", "CompiledRounds", "_adopt", "program move"),
    ("engine.graph_decode_ops", "CompiledRounds", "_pooled", "new program"),
    ("engine.scheduler", "SnapshotPrefix", "_save_snap", "save snapshot"),
    ("engine.scheduler", "SnapshotPrefix", "_lane_catch_up", "prefix reuse"),
    ("engine.stepper_prefix", "StepperPrefixMixin", "_disk_flush", "disk flush"),
    ("engine.stepper_lanes", "WaveHolderMixin", "_lanes_end", "lanes end"),
    # inside a speculative round: what "spec" holds
    ("backends.lane_store_mlx", "MlxLaneStore", "resync", "spec resync"),
    ("spec.lane_rounds", None, "lane_drafts", "spec draft"),
    ("backends.mlx_batch_decode", None, "batch_verify", "spec verify"),
    ("server.mlx_batch", "Wave", "_on_taps", "spec feed"),
    ("server.mlx_batch", "Wave", "_flush_pipe", "flush pipe"),     # the decode step in flight, waited for inside "prefill" / "mixed"
]


def install():
    import importlib
    ev, stack, clock = [], [], time.perf_counter

    def size(name, a):
        if name == "decode":
            return len(a[1]), 0
        if name == "mixed":
            return len(a[1]), sum(len(p) for _, p, _ in a[2])
        if name == "prefill":
            return 0, len(a[2])
        if name == "prompt forward":                      # lanes and rows of the pass: decode rows are one-row parts
            return len(a[1]), sum(len(p) for p in a[2])
        return 0, 0

    def wrap(fn, name):
        def run(*a, **k):
            t = clock()
            stack.append(0.0)
            try:
                return fn(*a, **k)
            finally:
                d, inner = clock() - t, stack.pop()
                if stack:
                    stack[-1] += d
                ev.append((name, t, d, d - inner, *size(name, a), *((f"{a[0]._owner} {a[0].N}x{a[0].rows} rows, {getattr(a[0], 'ctx_b', None)} keys" if hasattr(a[0], "seg") else a[0]._owner,)
                                                                   if name == "warm eager" else ())))
        run.__name__ = fn.__name__
        return run
    import gc
    gc.collect = wrap(gc.collect, "gc.collect")
    try:
        import torch
        torch.cuda.empty_cache = wrap(torch.cuda.empty_cache, "empty_cache")
    except ImportError:
        pass
    for mod, cls, fn, name in HOOKS:
        try:
            m = importlib.import_module("kyojin_core." + mod)
        except ImportError:
            continue
        o = getattr(m, cls) if cls else m
        if fn in vars(o):
            setattr(o, fn, wrap(vars(o)[fn], name))

    # what the gate of the joint speculative rounds was told: lanes, tokens, drafts, seconds, steady (False = not a price: a capture in it), and what it holds after
    from kyojin_core.spec import policy

    def spy(cls):
        fn = cls.observe

        def observe(self, N, use_spec, got, drafted, dt, steady, *a, **k):
            r = fn(self, N, use_spec, got, drafted, dt, steady, *a, **k)
            if hasattr(self, "snapshot"):                             # BreakEvenGate holds ms per token, no AdaptGate records
                key = str(N) if k.get("greedy", True) else f"{N} sampled"
                g = self.snapshot().get(key, {})
                pms, sms, rnd = g.get("pms"), g.get("sms"), g.get("spec_round_ms")
                rec = {"t_plain": pms * N / 1e3 if pms else None, "t_spec": rnd / 1e3 if rnd else None,
                       "rate": rnd / sms / N if rnd and sms else None}
            else:
                rec = self.ad.get(N) or {}
            ev.append(("gate", clock() - dt, dt, 0.0, N, got, bool(use_spec), drafted // max(1, N), bool(steady), rec.get("t_spec"), rec.get("t_plain"), rec.get("rate"), bool(r)))
            return r
        cls.observe = observe
    for cls in (policy.AdaptGate, policy.BreakEvenGate):
        spy(cls)

    def dump(*_):
        out, ev[:] = list(ev), []
        with open(os.environ["TIMELINE_OUT"] + ".tmp", "w") as f:
            json.dump(out, f)
        os.replace(os.environ["TIMELINE_OUT"] + ".tmp", os.environ["TIMELINE_OUT"])
    signal.signal(signal.SIGUSR2, dump)


def decode_route(t, d, eager, captures, builds):
    """how a plain round of d seconds from t ran, by what started inside it; "slow" = over 150 ms with none of these (cause not seen here)"""
    for name, at in (("eager", eager), ("capture", captures), ("new program", builds)):
        if any(t <= q <= t + d for q in at):
            return name
    return "graph" if d < 0.15 else "slow"


def spec_table(gate):
    """the joint rounds of a drafting engine by lanes and draft length: tokens per ms is what the choice between them should follow"""
    by, out = collections.defaultdict(list), {}
    for _, _, dt, _, N, got, spec, k, steady, *_ in gate:
        by[(N, k if spec else 0, steady)].append((got, dt * 1e3))
    print("   lanes  drafts  steady  rounds  tokens  median ms  tok/s")
    for (N, k, steady), v in sorted(by.items(), key=lambda q: -sum(d for _, d in q[1])):
        got, ms = sum(g for g, _ in v), sum(d for _, d in v)
        out[f"{N} {k} {int(steady)}"] = [len(v), got, round(ms, 1)]
        print(f"   {N:5d}  {k:6d}  {'yes' if steady else 'no':6s}  {len(v):6d}  {got:6d}  {st.median(d for _, d in v):9.2f}  {1e3 * got / ms:5.0f}")
    r3 = lambda x: None if x is None else round(x, 4)
    last = {e[4]: f"{e[4]}: spec {r3(e[9])} s, plain {r3(e[10])} s, {r3(e[11])} tokens a lane" for e in gate}
    print(f"   the gate holds, by lanes: {'; '.join(last.values())}; widths given up {sum(e[12] for e in gate)} times")
    return out


def table(ev, t0, t1, toks):
    """perf_counter is one clock for every process of a machine: events of [t0, t1] only"""
    ev = [e for e in ev if e[1] >= t0 - 0.05 and e[1] <= t1]
    gate, ev = [e for e in ev if e[0] == "gate"], [e for e in ev if e[0] != "gate"]
    wall = t1 - t0
    ex, n = collections.Counter(), collections.Counter()
    for name, _, _, x, *_ in ev:
        ex[name] += x
        n[name] += 1
    out = {"wall_s": round(wall, 3), "tokens": toks, "tok_s": round(toks / wall, 1), "phases": {}, "rounds": {}}
    print(f"\n   {wall:.2f} s, {toks} tokens = {toks / wall:.1f} tok/s")
    for k, v in ex.most_common():
        out["phases"][k] = [n[k], round(v, 4)]
        print(f"   {k:10s} {v * 1e3:9.1f} ms {100 * v / wall:5.1f} %  {n[k]:6d} x {v * 1e3 / n[k]:8.3f}")
    eager, captures, builds = ([e[1] for e in ev if e[0] == name] for name in ("eager", "capture", "new program"))
    by = collections.defaultdict(list)
    for name, t, d, _, rows, pr, *_ in ev:
        if name == "decode":
            by[(rows, decode_route(t, d, eager, captures, builds))].append(d)
        elif name == "mixed":
            by[(rows, "mixed")].append(d)
        elif name == "prefill":
            by[(0, "prefill")].append(d)
    print("   rows  route     rounds   total ms  median ms   max ms")
    for (r, how), v in sorted(by.items(), key=lambda q: -sum(q[1])):
        out["rounds"][f"{r} {how}"] = [len(v), round(sum(v), 4), round(st.median(v), 5)]
        print(f"   {r:4d}  {how:8s} {len(v):6d}  {sum(v) * 1e3:9.1f}  {st.median(v) * 1e3:9.2f} {max(v) * 1e3:8.1f}")
    if gate:
        out["gate"] = spec_table(gate)
    # every decode round in order, for a planner's cost table: ms from the start of the run, lanes, drafts per lane (0 = plain), tokens, ms, a price (no capture in it)
    out["each"] = sorted([[round(1e3 * (e[1] - t0), 2), e[4], e[7] if e[6] else 0, e[5], round(1e3 * e[2], 3), e[8]] for e in gate]
                         + [[round(1e3 * (e[1] - t0), 2), e[4], 0, e[4], round(1e3 * e[2], 3), e[2] < 0.15] for e in ev if e[0] == "decode"])
    warm = collections.defaultdict(list)
    for e in ev:
        if e[0] == "warm eager":
            warm[e[6]].append(e[2])
    if warm:                                                          # an eager run and a capture each: a graph the start-up did not make
        print("   graphs made in it: " + "; ".join(f"{k}: {len(v)} runs, {1e3 * sum(v):.0f} ms" for k, v in sorted(warm.items(), key=lambda q: -sum(q[1]))))
    big = sorted((e for e in ev if e[0] not in ("tick", "admit", "idle", "decode", "pick+wait") and e[3] > 0.04), key=lambda e: e[1])
    if big:
        print("   over 40 ms alone: " + ", ".join(f"{e[0]} {e[3] * 1e3:.0f} @{(e[1] - t0) * 1e3:.0f} ({e[4]}+{e[5]})" for e in big))
    full = max((r for r, _ in by), default=0)
    ref = [d for (r, how), v in by.items() if r == full and how not in ("mixed", "prefill") for d in v]
    if full > 1 and ref:
        # the wall against the same tokens in full rounds only: what is lost to prompts, to rounds with few rows, to everything between the rounds
        d8 = st.median(ref)
        few = {r: sum(sum(v) - len(v) * d8 * r / full for (q, how), v in by.items() if q == r and how not in ("mixed", "prefill")) for r in range(1, full)}
        slow = sum(d - d8 for d in ref)
        pre = sum(sum(v) for (_, how), v in by.items() if how in ("mixed", "prefill"))
        dec = sum(sum(v) for (_, how), v in by.items() if how not in ("mixed", "prefill"))
        idle = ex["idle"]
        spec = sum(v for k, v in ex.items() if k == "spec" or k.startswith("spec "))     # its own rounds (drafts tried by the gate included), outside "decode"
        spec += sum(e[2] - e[3] for e in ev if e[0] == "spec resync")      # the forwards that replay the drafters' rows are its children
        loss = {"ideal": toks * d8 / full, "prompt forwards": pre, "few rows": sum(few.values()), "slow full rounds": slow, "spec rounds": spec, "idle": idle, "rest": wall - pre - dec - idle - spec}
        out["loss"] = {k: round(v, 4) for k, v in loss.items()}
        print(f"   {full} rows = {d8 * 1e3:.2f} ms = {full / d8:.0f} tok/s; wall = " + ", ".join(f"{k} {v * 1e3:.0f} ms ({100 * v / wall:.0f} %)" for k, v in loss.items()))
        print("   few rows, ms lost by row count: " + ", ".join(f"{r}: {v * 1e3:.0f}" for r, v in few.items() if abs(v) >= 0.001))
    ts = sorted((e[1], e[2]) for e in ev if e[0] == "tick")
    gap = [(b[0] - a[0] - a[1]) * 1e3 for a, b in zip(ts, ts[1:])]
    if gap:
        print(f"   between ticks: median {st.median(gap):.3f} ms, sum {sum(gap):.1f} ms")
        big = sorted(((b[0] - a[0] - a[1], a[0] + a[1], b[0]) for a, b in zip(ts, ts[1:])), reverse=True)[:5]
        for d, lo, hi in sorted((g for g in big if g[0] > 0.004), key=lambda g: g[1]):
            ins = collections.Counter()
            for name, t, _, x, *_ in ev:
                if lo - 1e-6 <= t < hi and name != "tick":
                    ins[name] += x
            print(f"      {d * 1e3:6.1f} ms @{(lo - t0) * 1e3:.0f}: " + ", ".join(f"{k} {v * 1e3:.1f}" for k, v in ins.most_common(6)) + f", not hooked {(d - sum(ins.values())) * 1e3:.1f}")
    return out


def client_windows(reqs):
    """[(start, end, what the clients saw)] of a --real-gate run. A request reads its prompt from t0 to its first token, then decodes to its last one"""
    ev = []
    for r in reqs:
        if r["error"] is None and r["first"] is not None:
            pre = "cold" if r["turn"] == 1 else "turn"
            ev += [(r["t0"], pre, 1), (r["first"], pre, -1), (r["first"], "dec", 1), (r["last"], "dec", -1)]
    n, out, prev = {"cold": 0, "turn": 0, "dec": 0}, [], None
    for t, kind, d in sorted(ev):
        if prev is not None and t > prev:
            pre, dec = "first prompt" if n["cold"] else "later turn" if n["turn"] else "", n["dec"]
            what = (f"{pre}, {'others decode' if dec else 'nobody decodes'}" if pre else "4 lanes decode" if dec == 4 else "1-3 lanes decode" if dec else "no request")
            if out and out[-1][2] == what:
                out[-1] = (out[-1][0], t, what)
            else:
                out.append((prev, t, what))
        n[kind] += d
        prev = t
    return out


def window_table(ev, reqs):
    """per client window: its wall, the tokens it gave, and the engine's own time by phase (an event belongs to the window its middle falls in)"""
    import bisect

    import agentic_sessions_bench as ASB
    wins = client_windows(reqs)
    starts = [w[0] for w in wins]
    wall, toks, phase, passes = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter), collections.defaultdict(list)
    for a, b, what in wins:
        wall[what] += b - a
        toks[what] += sum(ASB.tokens_in(r, [(a, b, 0)]) for r in reqs if r["error"] is None and r["first"] is not None)
    for e in ev:
        if e[0] == "gate":
            continue
        i = bisect.bisect_right(starts, e[1] + e[2] / 2) - 1
        if i < 0 or e[1] > wins[-1][1]:
            continue
        what = wins[i][2]
        phase[what][e[0]] += e[3]
        if e[0] in ("prefill", "mixed", "prompt forward") and e[5]:
            passes[(what, e[0], e[4])].append((e[5], e[2]))
    total, out = sum(wall.values()), {}
    print(f"\n   what the clients waited for, {total:.1f} s:")
    for what, s in wall.most_common():
        top = phase[what].most_common(9)
        out[what] = {"wall_s": round(s, 3), "tokens": round(toks[what]), "phases": {k: round(v, 3) for k, v in phase[what].most_common()}}
        print(f"   {what:32s} {s:7.1f} s {100 * s / total:4.0f} %  {toks[what]:6.0f} tokens | " + ", ".join(f"{k} {100 * v / s:.0f} %" for k, v in top if v >= 0.01 * s))
    print("   prompt passes: window, kind, lanes that decode in it: passes, rows a pass (median, max), ms (median), rows/s")
    for (what, kind, lanes), v in sorted(passes.items(), key=lambda q: -sum(d for _, d in q[1])):
        rows, sec = sum(r for r, _ in v), sum(d for _, d in v)
        out.setdefault("passes", []).append([what, kind, lanes, len(v), rows, round(sec, 3)])
        print(f"   {what:32s} {kind:14s} {lanes:2d}: {len(v):4d}  {st.median(r for r, _ in v):6.0f} {max(r for r, _ in v):6d}  {1e3 * st.median(d for _, d in v):8.1f}  {rows / sec:7.0f}")
    return out


def run_gate(url, a, name):
    """the acceptance run in this process, unchanged; its requests keep their clock times here (the report drops them)"""
    import agentic_sessions_bench as ASB
    reqs, windows = [], ASB.windows
    ASB.windows = lambda q, n: (reqs.extend(q), windows(q, n))[1]
    rep = os.path.abspath(a.json or a.log) + ".gate.json"
    try:
        ASB.main(["--real-gate", "--base-url", url, "--model", "m", "--tag", f"timeline-{name}-{os.getpid()}", "--json-out", rep, "--dump"])   # the text of every reply stays in the report
    finally:
        ASB.windows = windows
    r = json.load(open(rep))
    return reqs, {k: r[k] for k in ("verdict", "void_reasons", "fail_reasons", "ctx_mean", "windows", "counters")}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(p, url, log, timeout=300.0):
    """the /health of the server `p` serves at `url`, once it is up (with up_s)"""
    t = time.time()
    while True:
        if p.poll() is not None or time.time() - t > timeout:
            raise SystemExit(f"serve_timeline: the server did not start, see {log}")
        try:
            h = json.load(urllib.request.urlopen(url + "/health", timeout=2))
            if h.get("status") in ("ok", "ready"):
                return {**h, "up_s": round(time.time() - t, 1)}
        except OSError:
            pass
        time.sleep(0.3)


def stop(p):
    p.terminate()
    try:
        p.wait(15)
    except subprocess.TimeoutExpired:
        p.kill()


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("pack"); A("--device", default="cuda"); A("--users", type=int, default=8); A("--slots", type=int, help="server slots (default: --users)"); A("--runs", default="wave,steady"); A("--max-tokens", type=int, default=128)
    A("--ctx", type=int, default=10240); A("--log", default="serve_timeline.log"); A("--json"); A("--temperature", type=float, default=0.0)
    A("--serve-arg", action="append", default=[], help="one more argument of the server (repeat it: --serve-arg=--k-bits --serve-arg=8)")
    a = ap.parse_args()
    gate = "gate" in a.runs.split(",")
    if gate and a.runs != "gate":
        ap.error("--runs gate is a run of its own: the others serve without the vision tower")
    sys.path.insert(0, HERE)
    import agent_bench as AB
    import host_gap as HG
    port = free_port()
    ev_f = os.path.abspath(a.log) + ".events"
    env = {**os.environ, "SERVE_TIMELINE_CHILD": "1", "TIMELINE_OUT": ev_f, "PYTHONPATH": os.path.dirname(HERE)}
    p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--device", a.device, "--model", a.pack, "--model-id", "m", "--port", str(port), "--native-only", *([] if gate else ["--no-vision"]),
                          "-c", str(a.ctx), "--slots", str(a.slots or a.users), *a.serve_arg], env=env, stdout=open(a.log, "w"), stderr=subprocess.STDOUT)
    url, res = f"http://127.0.0.1:{port}", {}

    def events():
        if os.path.exists(ev_f):
            os.unlink(ev_f)
        p.send_signal(signal.SIGUSR2)
        for _ in range(200):
            if os.path.exists(ev_f):
                return json.load(open(ev_f))
            time.sleep(0.05)
        raise SystemExit("serve_timeline: the server gave no events")
    try:
        h = wait_ready(p, url, a.log)
        print({k: h.get(k) for k in ("engine", "sha", "native") if k in h}, f"up {h['up_s']:.0f} s")
        for i, kind in enumerate(a.runs.split(",")):
            events()
            t0 = time.perf_counter()
            if kind == "wave":
                r, turns = AB.run_wave(a.users, base_url=url, model="m", max_tokens=a.max_tokens, temperature=a.temperature, turns=2, seed=42 + a.users + 1000 * i, timeout=300.0)
                t1, toks = time.perf_counter(), r["total_completion_tokens"]
                print(f"\n== wave: {r['agg_tok_s']} tok/s, prompt tokens {sorted((x.turn, x.prompt_tokens, x.cached_tokens, x.completion_tokens) for x in turns)}")
                print(f"   ttft t1 p50 {r['ttft_t1_p50_ms']} ms p95 {r['ttft_t1_p95_ms']} ms, t2 p50 {r['ttft_t2_p50_ms']} ms, errors {r['errors']}")
            elif kind == "gate":
                reqs, r = run_gate(url, a, i)
                t0, t1 = min(q["t0"] for q in reqs), max(q["end"] for q in reqs)
                toks = sum(int((q["usage"] or {}).get("completion_tokens") or 0) for q in reqs)
            else:
                r = HG.run(url, "m", a.users, 2 * a.max_tokens, a.temperature)
                t1, toks = time.perf_counter(), a.users * 2 * a.max_tokens
                print(f"\n== steady: {r}")
            ev = events()
            out = res[kind if kind not in res else f"{kind}{i + 1}"] = {"client": r, **table(ev, t0, t1, toks)}
            if kind == "gate":
                out["windows"] = window_table(ev, reqs)
                json.dump({"events": ev, "requests": [{k: q[k] for k in ("sid", "turn", "t0", "first", "last", "end")} for q in reqs]}, open(os.path.abspath(a.json or a.log) + ".events.json", "w"))
            gates = json.load(urllib.request.urlopen(url + "/v1/stats", timeout=10)).get("spec_gate")
            if gates:                                                 # counters since the server started
                out["spec_gate"] = gates
                print("   break-even gate by lanes:\n" + "\n".join(f"      {n}: {json.dumps(g)}" for n, g in gates.items()))
    finally:
        stop(p)
        if os.path.exists(ev_f):
            os.unlink(ev_f)
    waves = [v for k, v in res.items() if k.startswith("wave")]
    if len(waves) > 1:
        last = waves[-1]
        print("\n== first bursts: tok/s " + ", ".join(f"{w['tok_s']}" for w in waves) + f" = {waves[0]['tok_s'] / last['tok_s']:.2f} of the last; first less last, ms by phase:")
        d = {k: (waves[0]["phases"].get(k, [0, 0])[1] - last["phases"].get(k, [0, 0])[1]) * 1e3 for k in {*waves[0]["phases"], *last["phases"]}}
        print("   " + ", ".join(f"{k} {v:+.0f}" for k, v in sorted(d.items(), key=lambda q: -abs(q[1])) if abs(v) >= 3))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    if os.environ.pop("SERVE_TIMELINE_CHILD", None):
        import runpy
        sys.path.insert(0, os.path.dirname(HERE))
        install()
        sys.argv[0] = "kyojin_core.server"
        runpy.run_module("kyojin_core.server", run_name="__main__")
    else:
        main()
