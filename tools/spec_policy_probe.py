"""Greedy speculation controller probe, in process (no HTTP): one model load (BatchGraphEngine.from_pack, as the server), the same prompts with
KYOJIN_SPEC_POLICY=0 (fixed head depth + EMA cool-down) and =1 (the measured controller, spec/policy.py), then per request: decode tok/s, rounds,
the controller's stats (drafts per round histogram, plain / off rounds, probes, verify_ms per row count, fill / step ms, position acceptance).
Every arm starts from the decoder's warm-up seed table (a fresh CostModel), so arms in one process do not inherit each other's measurements.
Usage: python tools/spec_policy_probe.py PACK OUT.json [--n 192] [--arms "fixed:KYOJIN_SPEC_POLICY=0;policy:KYOJIN_SPEC_POLICY=1"] [--reps 1]"""
import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=192)
ap.add_argument("--arms", default="fixed:KYOJIN_SPEC_POLICY=0;policy:KYOJIN_SPEC_POLICY=1", help="name:ENV=V+ENV=V;...")
ap.add_argument("--reps", type=int, default=1)
ap.add_argument("--ctx", type=int, default=16384)
a = ap.parse_args()

from kyojin_core.chat import registry  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from kyojin_core.spec.policy import CostModel  # noqa: E402

PROMPTS = {
    "prose": "Write a short story (about 200 words) about a lighthouse keeper who finds a message in a bottle.",
    "code": "Write a Python function that parses an ISO-8601 date string and returns a datetime, with error handling, type hints and a docstring. Then show three example calls.",
    "tool": "Return ONLY a JSON object describing a call to a tool named search_flights with fields origin, destination, date, passengers, cabin for a trip from Paris to Tokyo on 2027-03-14 for 2 adults in economy, then list three alternative dates in a JSON array under the key alternatives.",
    "explain": "Explain step by step how a hash map handles collisions, with separate chaining and open addressing, and compare their complexity.",
}
t0 = time.time()
pk = load_pack(a.pack, "cuda", None)
fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=a.pack)


def ids_of(c):
    return pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": c}], "chat_template_kwargs": {"enable_thinking": False}}).prompt)


eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1, warm_ids=ids_of("Say hello."))
eng.start()
eng.ready.wait()
gs = eng.pool.sess[eng.sid]["gspec"]
print(f"loaded {time.time() - t0:.0f} s decoder {type(gs).__name__} drafter {type(gs.dr).__name__} conf={gs.conf} pcap={gs.pcap} depth={gs.depth} "
      f"vdepth={gs.vdepth} seed_verify={ {r: round(v, 2) for r, v in sorted(gs.cost.v.items())} }", flush=True)
ARMS = []
for spec in a.arms.split(";"):
    nm, envs = spec.split(":", 1)
    ARMS.append((nm, dict(kv.split("=", 1) for kv in envs.split("+") if kv)))
KEYS = sorted({k for _, e in ARMS for k in e})
SEEDS = dict(getattr(gs.cost, "s0", {}) or {r: v for r, v in gs.cost.v.items()})       # ms, the warm-up table
res = {"pack": a.pack, "n": a.n, "arms": {n: e for n, e in ARMS}, "seed_ms": SEEDS, "rows": []}


def run(c):
    h = eng.submit(ids_of(c), max_new=a.n, sampling=Sampling(temperature=0.0), stop_ids=())
    n, t1 = 0, None
    ts = time.time()
    while True:
        ev = h.events.get(timeout=900)
        if ev[0] == "tok":
            n += 1
            if n == 1:
                t1 = time.time()
        else:
            return n, (n - 1) / (time.time() - t1) if n > 1 and t1 else None, ev


for rep in range(a.reps):
    for mode, env in ARMS:
        for k in KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        gs.cost = CostModel()
        gs.cost.seed({r: v * 1e-3 for r, v in SEEDS.items()})
        for pn, p in PROMPTS.items():
            g0 = eng.pool.sess[eng.sid]["gspec"]
            a0, r0 = g0.acc, g0.vrounds
            n, tps, ev = run(p)
            g = eng.pool.sess[eng.sid]["gspec"]
            pol = getattr(g, "pol_last", None)
            st = pol.stats() if pol is not None else {}
            hist = dict(sorted(collections.Counter(pol.hist_d).items())) if pol is not None else {}
            row = {"mode": mode, "prompt": pn, "rep": rep, "tok": n, "tps": round(tps, 2) if tps else None, "ctl": st, "hist_d": hist,
                   "tau": round((g.acc - a0 + g.vrounds - r0) / max(1, g.vrounds - r0), 3)}
            res["rows"].append(row)
            print(f"arm={mode} {pn:8s} tok={n} tps={row['tps']} tau={row['tau']} hist_d={hist} "
                  f"rounds h/deep/plain/off/probe={st.get('head_rounds')}/{st.get('deep_rounds')}/{st.get('plain_rounds')}/{st.get('off_rounds')}/{st.get('probes')} "
                  f"verify_ms={st.get('verify_ms')} fill={st.get('fill_ms')} step={st.get('step_ms')} pos_acc={st.get('pos_acc')}", flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
eng.stop()
by = collections.defaultdict(list)
for r in res["rows"]:
    by[r["mode"]].append(r["tps"] or 0)
print("SUMMARY", json.dumps({m: round(sum(v) / len(v), 2) for m, v in by.items()}), flush=True)
