#!/usr/bin/env python
"""Engine parity harness: a scripted scenario set run through an engine on a toy model (CPU, seconds, no GPU lock), recorded as a golden trace and compared on any branch.

  torch engine (BatchGraphEngine over the toy pool of tests/server):  ~/work/venv-torch314/bin/python tools/engine_parity.py record torch
  MLX engine   (MlxEngine over the fake lanes of tests/server):       <mlx venv>/bin/python tools/engine_parity.py record mlx
  any branch:  python tools/engine_parity.py check torch|mlx [--declared tests/engine/golden/declared.json]   -> exit 0 identical, 1 diff list

Recorded per request: tokens (greedy, deterministic), cached tokens, finish reason, admission rank (order the engine started it).
Recorded per scenario: the ticks (rows decoded / prefilled per engine step, device side) and their derived totals.
Token streams must always be identical. Scheduling fields (everything but tokens) are timing-sensitive on a threaded engine, so the golden is
recorded REPS times and a path that differs between recordings is `volatile` (not compared; tokens never are). A check passes the scheduling fields
if any of ATTEMPTS runs matches the golden on every stable path; tokens must match on every run.
Declared diffs (W-UNIFY3): JSON {"[<engine>:]<scenario>/<path>": "reason", ...} with fnmatch globs; a declared path may differ, the reason is printed.
Paths: <scenario>/<req>/{tokens,cached,reason,rank}, <scenario>/ticks, <scenario>/ticks.{n,rows,max_rows}, <scenario>/extra.<k>.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
GOLDEN = ROOT / "tests" / "engine" / "golden"
REPS, ATTEMPTS = 4, 3

BASE = [5 + (i * 37) % 80 for i in range(400)]          # a 400 token prefix (prefix reuse needs >= KYOJIN_PC_MIN = 128 common tokens) (ids < 90: valid for both toy vocabularies)


def drain(h, timeout=30):
    toks, t0 = [], time.time()
    while time.time() - t0 < timeout:
        ev = h.events.get(timeout=timeout)
        if ev[0] == "tok":
            toks.append(int(ev[1]))
        else:
            return toks, ev[1], ev[2]
    raise TimeoutError


# ----------------------------------------------------------------------------------------------------------------------------------- adapters
class Adapter:
    name = ""
    ctx = 512

    def __init__(self):
        self.ticks, self._lk = [], threading.Lock()
        self._step_hold = None                                      # (event, k): the k-th one-token step waits for the event

    def tick(self, *t):
        with self._lk:
            self.ticks.append(t)
            hold = self._step_hold
            hold = hold if hold and t[1] == 1 and sum(x[1] == 1 for x in self.ticks) == hold[1] else None
        if hold and not hold[0].wait(30):
            raise RuntimeError("the held step was never released")

    def build(self, slots=4):
        raise NotImplementedError

    def close(self):
        raise NotImplementedError

    def fail(self, on):
        raise NotImplementedError

    def hold(self):
        """arrivals of a wave are made to overlap on engines whose first prefill piece can be held (MLX fake lane); a no-op where the step delay already does it"""

    def arrived(self):
        """the first arrival of a held wave is in its first prefill piece"""

    def release(self):
        pass

    def spec(self, on):
        raise NotImplementedError

    def submit(self, ids, n=8, stop=()):
        from kyojin_core.server.api import Sampling
        return self.eng.submit(list(ids), max_new=n, sampling=Sampling(temperature=0.0), stop_ids=set(stop))


class TorchAdapter(Adapter):
    name = "torch"
    spec_ok = True

    def build(self, slots=4, delay=0.003, spec=False):
        import torch  # noqa: F401
        from kyojin_core.server.batch_engine import BatchGraphEngine
        from tests.server.test_batch_engine import BPool
        me = self

        class Pool(BPool):
            def open(self):
                sid = super().open()
                ex = self.sess[sid]["ex"]
                inner = ex.run

                def run(tokens, pos, *a, **k):
                    me.tick("run", int(tokens.numel()))
                    return inner(tokens, pos, *a, **k)
                ex.run = run
                ex.fail = me.failing                                  # a session opened while the device is failing fails too (a lone lane may open its own)
                return sid

            def step_mixed(self, items):
                me.tick("mix", sorted(len(ids) for _, ids, _ in items))
                return super().step_mixed(items)

            def decode_batch(self, nxt):
                me.tick("dec", len(nxt))
                return super().decode_batch(nxt)

        self.pool = Pool(slots, delay)
        self.eng = BatchGraphEngine(self.pool, ctx=self.ctx, slots=slots, log=lambda *a: None)
        self.eng.start()
        return self.eng

    def close(self):
        self.eng.stop()

    failing = False

    def fail(self, on):
        self.failing = bool(on)
        for s in self.pool.sess.values():
            s["ex"].fail = bool(on)

    def spec(self, on):
        os.environ["KYOJIN_SPEC"] = "1" if on else "0"


class MlxAdapter(Adapter):
    name = "mlx"
    ctx = 4096

    def __init__(self):
        super().__init__()
        from _pytest.monkeypatch import MonkeyPatch
        self.mp, self._spec_env = MonkeyPatch(), None

    def build(self, slots=4, spec=False):
        import numpy as np
        from kyojin_core.backends import mlx_batch_decode as BD
        from kyojin_core.server import mlx_batch as MB
        from kyojin_core.server import mlx_engine as ME
        from kyojin_core.backends import mlx_memory
        from kyojin_core.spec import state_iface as SI
        from tests.server import test_mlx_batch_4u as T4
        from tests.server import test_mlx_batch_spec as TS
        me, mp = self, self.mp
        self._flag = threading.local()
        t = [0.0]                                                   # the clock of the prefill / decode share: a decode step costs 2 ms, a read costs next to nothing,
                                                                    # whatever the host really took (on the wall clock a busy host moved the pieces between the steps)

        def clock():
            t[0] += 1e-5
            return t[0]
        mp.setattr(MB, "_clock", clock)

        def step(lanes, toks, prof=None):
            time.sleep(0.002)                                       # a step takes time: requests really overlap
            t[0] += 0.002
            me.tick("dec", len(lanes))
            return T4.fake_batch_step(lanes, toks, prof)

        def prefill(lanes, parts, head="none"):
            me.tick("pf", sorted(len(p) for p in parts))
            me._flag.inb = True
            try:
                return T4.fake_batch_prefill(lanes, parts, head)
            finally:
                me._flag.inb = False

        def verify(lanes, rows, prof=None):
            me.tick("ver", len(lanes), len(rows[0]))
            return TS.fake_batch_verify(lanes, rows, prof)

        class Caps:                                          # the stepper capabilities the lone lane reads (no pipelining, no taps, argmax over the logits)
            aux = ()
            pipeline_ok = pipeline_rows_ok = lambda self: False

            def step_argmax(self, ids, taps=True):
                lg = self.step(ids)
                return int(TS.pick(lg[0] if isinstance(lg, tuple) else lg))

        class Lane(Caps, TS.SpecLane):
            def rebuild(self):
                return Lane()

            def prefill(self, ids):
                if not getattr(me._flag, "inb", False):
                    me.tick("run", len(ids))
                if me.failing:
                    raise RuntimeError("Insufficient Memory (fake)")
                return super().prefill(ids)

            def step(self, ids, *a, **k):
                time.sleep(0.002)
                me.tick("run", len(ids))
                return super().step(ids)
        class Plain(Caps, T4.Lane):
            def rebuild(self):
                return Plain()

            def prefill(self, ids):
                if not getattr(me._flag, "inb", False):
                    me.tick("run", len(ids))
                if me.failing:
                    raise RuntimeError("Insufficient Memory (fake)")
                return super().prefill(ids)

            def step(self, ids, *a, **k):
                time.sleep(0.002)
                me.tick("run", len(ids))
                return super().step(ids)
        self.failing = False
        mp.setattr(BD, "batch_step", step)
        mp.setattr(BD, "batch_prefill", prefill, raising=False)
        mp.setattr(BD, "batch_verify", verify)
        mp.setattr("kyojin_core.server.mlx_batch.BATCH_PREFILL", "1")
        mp.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", T4.G)
        mp.setattr(ME, "mx_argmax", TS.pick)
        mp.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
        mp.setattr(mlx_memory, "CACHE_LIMIT", None)
        mp.setattr(SI, "snapshot_states", lambda st, light=False: len(st["h"]))
        mp.setattr(SI, "restore_states", lambda st, snap: st.__setitem__("h", st["h"][:snap]))
        mp.setattr(SI, "rewind_states", lambda st, snap, keep, rows=None: (st.__setitem__("h", st["h"][:snap + keep]), True)[1])
        mp.delenv("KYOJIN_SPEC", raising=False)
        if self._spec_env is not None:
            mp.setenv("KYOJIN_SPEC", self._spec_env)
        st = Lane() if spec else Plain()
        st.ex.g.nodes = [SimpleNamespace(params={"vocab": 97})]     # the toy model's vocabulary (ids mod 97): the load-time probe draws its ids from it
        eng = ME.MlxEngine(lambda: st, ctx=self.ctx, log=lambda *a: None, pick=TS.pick, chunk=T4.C, slots=slots)
        eng.start()
        assert eng.ready.wait(10) and eng.load_error is None, eng.load_error
        eng.batch_slots, eng.n_snaps, eng._snap_budget_bytes, eng.batch_pf_full = slots, 8, None, True
        self.eng, self.st, self.MB = eng, st, MB
        return eng

    def close(self):
        self.eng.stop()
        self.mp.undo()

    def fail(self, on):
        self.failing = bool(on)

    def hold(self):
        from tests.server.fakes import Gate
        self._gate = Gate()
        self.st.gate = self._gate

    def arrived(self):
        self._gate.reached()

    def release(self):
        self._gate.set()

    def spec(self, on):
        self._spec_env = "1" if on else "0"


ADAPTERS = {"torch": TorchAdapter, "mlx": MlxAdapter}


# ----------------------------------------------------------------------------------------------------------------------------------- scenarios
class Out:
    """what one scenario run reports"""

    def __init__(self):
        self.reqs, self.extra, self.rank = {}, {}, 0

    def add(self, name, res, may_fail=False):
        toks, reason, st = res
        if reason == "error" and not may_fail:                      # a broken toy / harness must not be recorded as a golden
            raise RuntimeError(f"request {name} ended in error: {st.get('error')}")
        self.reqs[name] = {"tokens": toks, "cached": int(st.get("cached_tokens", 0)), "reason": reason}


def _par(A, out, jobs, gap=0.0, after=None):
    """submit every (name, ids, n) in order (gap seconds apart, or once `after()` holds: an event, not wall time), drain them in order"""
    hs = []
    A.hold()
    for name, ids, n in jobs:
        hs.append((name, A.submit(ids, n)))
        if len(hs) == 1:
            A.arrived()
        if after is not None:
            t0 = time.time()
            while not after() and time.time() - t0 < 10:
                time.sleep(0.001)
        elif gap:
            time.sleep(gap)
    A.release()
    for name, h in hs:
        out.add(name, drain(h))
    # which of the concurrent requests leads a shared prefix (and so reports a shorter cached part) is a thread race: keep the multiset
    out.extra[f"cached_sorted.{hs[0][0]}"] = sorted(out.reqs[n].pop("cached") for n, _ in hs)


def sc_solo(A, out):
    A.build(2)
    out.add("a", drain(A.submit(BASE[:30], 24)))


def sc_conc(n):
    def run(A, out):
        A.build(8)
        _par(A, out, [(f"u{i}", [7 + i, 9 + 2 * i, 11 + 3 * i, 13 + i] * (1 + i % 3), 10 + 3 * i) for i in range(n)], gap=0.01)
    return run


def sc_fork(A, out):
    A.build(4)
    out.add("warm", drain(A.submit(BASE[:300], 4)))
    _par(A, out, [(f"f{k}", BASE[:300] + [20 + k, 21 + k, 22 + k], 6) for k in range(4)], gap=0.01)


def sc_grow(A, out):
    A.build(2)
    for i, n in enumerate((150, 250, 350)):
        out.add(f"g{i}", drain(A.submit(BASE[:n], 5)))
    out.add("g_again", drain(A.submit(BASE[:350], 5)))


def sc_cancel(A, out):
    A.build(4)
    cancelled = threading.Event()
    A._step_hold = (cancelled, 3)                                   # the cancel lands inside the step that computes token 4, however late this thread runs
    h = A.submit(BASE[:20], 200)
    got = [h.events.get(timeout=20) for _ in range(3)]
    h.cancel()
    A._step_hold = None
    cancelled.set()
    rest = drain(h)
    out.reqs["cancelled"] = {"tokens": [e[1] for e in got] + rest[0], "cached": int(rest[2].get("cached_tokens", 0)), "reason": rest[1]}
    out.extra["cancelled_early"] = len(rest[0]) < 150
    out.add("after", drain(A.submit(BASE[:25], 6)))


def sc_evict(A, out):
    A.build(2)
    prompts = [[10 + k] + BASE[:200] for k in range(6)]
    for k, p in enumerate(prompts):
        out.add(f"p{k}", drain(A.submit(p, 4)))
    out.add("p0_again", drain(A.submit(prompts[0], 4)))
    out.add("p5_again", drain(A.submit(prompts[5], 4)))


def sc_overflow(A, out):
    A.build(2)
    try:
        A.submit(list(range(5, 5 + A.ctx + 50)), 4)
        out.extra["raised"] = None
    except Exception as e:                                          # noqa: BLE001
        out.extra["raised"] = "ValueError" if isinstance(e, ValueError) else type(e).__name__      # what a caller catches; the server raises its own subclass
    out.add("after", drain(A.submit(BASE[:30], 6)))
    near = A.submit([5 + (i % 50) for i in range(A.ctx - 3)], 20)
    out.add("near_full", drain(near))


def sc_spec(on):
    def run(A, out):
        A.spec(on)
        A.build(4, spec=True)
        if A.name == "mlx":                                          # the fake spec lanes serve spec through the 4-user batch (their solo spec path is not faked)
            from tests.server import test_mlx_batch_4u as T4
            res = T4.four_users(A.eng, A.st, n_new=12)
            for k, r in enumerate(res):
                out.add(f"s{k}", r)
            out.extra["cached_sorted.s0"] = sorted(out.reqs[f"s{k}"].pop("cached") for k in range(4))
            out.extra["batch_spec_rounds"] = A.eng.stats.get("batch_spec_rounds", 0) > 0
            return
        pat = [11, 12, 13, 14] * 12
        # golden = s0 runs lone to its end, then s1 runs lone. A request that queues while a lone lane decodes joins it in the batch (the
        # `_company` rule: legit policy), so s1 must arrive after s0 is done by an event, not 10 ms of wall time: under CPU load s0's lone
        # decode outlasts the 10 ms sleep and the pair batches (dec / mix)
        _par(A, out, [("s0", pat, 24), ("s1", pat[:30] + [40], 24)], gap=0.01, after=lambda: len(A.ticks) >= 2 and not A.eng.act)
        out.extra["solo_after"] = drain(A.submit(pat, 12))[0]
    return run


def sc_fail(A, out):
    A.build(2)
    out.add("ok1", drain(A.submit(BASE[:30], 6)))
    A.fail(True)
    try:
        r = drain(A.submit([90] + BASE[:30], 6))
        out.add("bad", r, may_fail=True)
        out.extra["failed"] = r[1]
    except Exception as e:                                          # noqa: BLE001
        out.extra["failed"] = type(e).__name__
    A.fail(False)
    out.add("ok2", drain(A.submit(BASE[:30], 6)))
    out.add("ok3", drain(A.submit([91] + BASE[:30], 6)))


SCENARIOS = {"solo": sc_solo, "conc4": sc_conc(4), "conc8": sc_conc(8), "fork4": sc_fork, "grow": sc_grow, "cancel": sc_cancel, "evict": sc_evict,
             "overflow": sc_overflow, "spec_on": sc_spec(True), "spec_off": sc_spec(False), "fail_recover": sc_fail}


def run_scenario(engine, name):
    """-> flat {path: value} of one run"""
    A = ADAPTERS[engine]()
    out = Out()
    old = os.environ.get("KYOJIN_SPEC")
    try:
        SCENARIOS[name](A, out)
        time.sleep(0.05)
    finally:
        try:
            A.close()
        except Exception:                                           # noqa: BLE001
            pass
        if old is None:
            os.environ.pop("KYOJIN_SPEC", None)
        else:
            os.environ["KYOJIN_SPEC"] = old
    flat = {}
    for i, (r, d) in enumerate(out.reqs.items()):
        for k, v in d.items():
            flat[f"{name}/{r}/{k}"] = v
        flat[f"{name}/{r}/rank"] = i                                 # submission order = the order the scenario drains (admission order is volatile in a race)
    for k, v in out.extra.items():
        flat[f"{name}/extra.{k}"] = v
    ticks = [list(t) for t in A.ticks]
    flat[f"{name}/ticks"] = ticks
    flat[f"{name}/ticks.n"] = len(ticks)
    flat[f"{name}/ticks.rows"] = sum((t[1] if isinstance(t[1], int) else sum(t[1])) for t in ticks)
    flat[f"{name}/ticks.kinds"] = sorted({t[0] for t in ticks})
    flat[f"{name}/ticks.max_dec"] = max([t[1] for t in ticks if t[0] in ("dec", "ver")] or [0])
    flat[f"{name}/ticks.max_rows"] = max([(t[1] if isinstance(t[1], int) else sum(t[1])) for t in ticks] or [0])
    return flat


def is_tokens(path):
    return path.endswith("/tokens") or path.endswith("extra.solo_after")


# ----------------------------------------------------------------------------------------------------------------------------------- record / check
def sha():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "--short=9", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except Exception:                                               # noqa: BLE001
        return "?"


def record(engine, only=None):
    gold = {"engine": engine, "sha": sha(), "reps": REPS, "scenarios": {}}
    for name in SCENARIOS:
        if only and name not in only:
            continue
        runs = [run_scenario(engine, name) for _ in range(REPS)]
        base, vol = runs[0], []
        for p in base:
            if any(r.get(p) != base[p] for r in runs[1:]):
                vol.append(p)
        bad = [p for p in vol if is_tokens(p)]
        if bad:
            raise SystemExit(f"{engine}/{name}: token streams differ between recordings of the SAME code: {bad}")
        gold["scenarios"][name] = {"values": {p: v for p, v in base.items() if p not in vol}, "volatile": vol}
        print(f"{engine}/{name}: {len(base) - len(vol)} stable paths, volatile {vol}")
    GOLDEN.mkdir(parents=True, exist_ok=True)
    f = GOLDEN / f"parity_{engine}.json"
    f.write_text(json.dumps(gold, indent=1, sort_keys=True) + "\n")
    print("wrote", f)


def load_declared(path):
    if not path or not Path(path).exists():
        return {}
    return json.loads(Path(path).read_text())


def compare(engine, only=None, declared=None, gold=None):
    """-> (diffs [(path, golden, got)], declared_hits [(path, reason)], skipped)"""
    gold = gold or json.loads((GOLDEN / f"parity_{engine}.json").read_text())
    declared = declared or {}
    diffs, hits = [], []

    def declared_reason(p):
        for pat, why in declared.items():
            if fnmatch.fnmatch(p, pat) or fnmatch.fnmatch(f"{engine}:{p}", pat):
                return why
        return None
    for name, g in gold["scenarios"].items():
        if only and name not in only:
            continue
        best = None
        for _ in range(ATTEMPTS):
            got = run_scenario(engine, name)
            tok = [(p, g["values"][p], got.get(p)) for p in g["values"] if is_tokens(p) and got.get(p) != g["values"][p]]
            tok += [(p, None, got[p]) for p in got if is_tokens(p) and p not in g["values"] and p not in g["volatile"]]
            sched = [(p, v, got.get(p)) for p, v in g["values"].items() if not is_tokens(p) and got.get(p) != v]
            cur = [d for d in tok + sched if not declared_reason(d[0])]
            if tok and not all(declared_reason(d[0]) for d in tok):
                best = cur
                break
            if best is None or len(cur) < len(best):
                best = cur
            if not cur:
                break
        diffs += best
        for p in g["values"]:
            if declared_reason(p):
                hits.append((p, declared_reason(p)))
    return diffs, hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["record", "check", "list"])
    ap.add_argument("engine", choices=sorted(ADAPTERS))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--declared", default=str(GOLDEN / "declared.json"))
    a = ap.parse_args()
    if a.cmd == "list":
        print("\n".join(SCENARIOS))
        return 0
    if a.cmd == "record":
        record(a.engine, a.only)
        return 0
    diffs, hits = compare(a.engine, a.only, load_declared(a.declared))
    for p, why in hits:
        print(f"declared  {p}: {why}")
    if not diffs:
        print(f"IDENTICAL ({a.engine}, golden {json.loads((GOLDEN / f'parity_{a.engine}.json').read_text())['sha']})")
        return 0
    for p, want, got in diffs:
        print(f"DIFF {p}\n   golden {json.dumps(want)[:300]}\n   got    {json.dumps(got)[:300]}")
    print(f"{len(diffs)} diffs")
    return 1


if __name__ == "__main__":
    sys.exit(main())
