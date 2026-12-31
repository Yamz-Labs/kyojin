"""Cost of one batched step vs rows per slot: N sessions, BatchGraphDecode(rows=1..R) (rows > 1 = the verify graph of batched spec).
Usage: python tools/batch_rows_probe.py PACK [--users 8] [--rows 1,2,3,4] [--ctx 4096] [--reps 20]
Prints ms per step and ms per (slot x row): the rows at which a verify step stops being ~free (MoE: every extra row touches more experts)."""
import argparse, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("--users", type=int, default=8); ap.add_argument("--rows", default="1,2,3,4")
ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--plen", type=int, default=256); ap.add_argument("--reps", type=int, default=20)
a = ap.parse_args()
import torch  # noqa: E402
from kyojin_core.backends.cuda.graph_decode import BatchGraphDecode  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from kyojin_core.spec.state_iface import arm_states, verify_pass  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool; pool.close(eng.sid); pool.max_sessions = a.users
rng = random.Random(0)
W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
sids = []
for u in range(a.users):
    ids = pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(a.plen * 2)))[:a.plen]
    sid = pool.open(); pool.prefill(sid, ids); sids.append(sid)
execs = [pool.sess[s]["ex"] for s in sids]
p0 = [int(pool.sess[s]["pos"]) for s in sids]
for R in [int(x) for x in a.rows.split(",")]:
    if R > 1:
        for ex in execs:
            arm_states(ex.state, R)
    bg = BatchGraphDecode(execs, warmups=2, rows=R, wrap=verify_pass if R > 1 else None)
    toks = torch.randint(1000, 20000, (a.users * R,), dtype=torch.long)
    poss = [p for p in p0 for _ in range(1)]
    for _ in range(3):
        bg.run(toks, poss)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(a.reps):
        bg.run(toks, poss)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / a.reps
    print(f"N={a.users} rows/slot={R} step {dt*1e3:.2f} ms  per-row {dt*1e3/(a.users*R):.3f} ms  ({a.users/dt:.0f} slot-steps/s)", flush=True)

# the engine's plain round: pool.decode_batch + one host read of the N argmaxes (what _forward_decode does)
from kyojin_core.server.batch_engine import pick_rows  # noqa: E402
class _S:                                                  # greedy slot stub for pick_rows
    pick = None
    class s: pass
nxt = {s: 1000 for s in sids}
def rnd():
    out = pool.decode_batch(nxt)
    rows = [out[s].reshape(-1) for s in sids]
    return torch.stack(rows).argmax(-1).tolist()
for _ in range(3):
    rnd()
for s in sids:
    pool.sess[s]["pos"] = p0[sids.index(s)]
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(a.reps):
    rnd()
    for s in sids:
        pool.sess[s]["pos"] = p0[sids.index(s)]
torch.cuda.synchronize(); dt = (time.perf_counter() - t) / a.reps
print(f"N={a.users} pool.decode_batch+argmax round {dt*1e3:.2f} ms", flush=True)
