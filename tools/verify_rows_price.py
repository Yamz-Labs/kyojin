"""The price of a verify pass by the way its rows are shared out: N sessions, the same captured rounds the server runs (graph/flat_rows).
  python tools/verify_rows_price.py PACK [--users 8] [--cap 4] [--mixes 4,4,0,0,0,0,0,0/1,1,1,1,1,1,1,1] [--sec 0.6]
For each mix: `grid` = every session padded to the longest (N x (1 + max)), `flat` = N + m rows. Then plain, and N x (1 + cap). Read by turns, medians.
ms_row = what one more row costs over plain. The arena is used where the backend has it on by default."""
import argparse
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--users", type=int, default=8)
ap.add_argument("--cap", type=int, default=4)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--plen", type=int, default=256)
ap.add_argument("--sec", type=float, default=0.6)
ap.add_argument("--mixes", default="4,4,0,0,0,0,0,0/1,1,1,1,1,1,1,1/4,0,0,0,0,0,0,0")
ap.add_argument("--kinds", default="plain,grid,flat")
ap.add_argument("--check", action="store_true", help="flat and grid give the same argmax on the rows both have")
a = ap.parse_args()
import torch  # noqa: E402

from kyojin_core.backends.cuda.graph_decode import BatchGraphDecode  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from kyojin_core.spec.state_iface import arm_states, restore_states, snapshot_states, verify_pass  # noqa: E402

t0 = time.time()
pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool
pool.close(eng.sid)
pool.max_sessions = N = a.users
rng = random.Random(0)
W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
sids = []
for _ in range(N):
    sid = pool.open()
    pool.prefill(sid, pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(a.plen * 2)))[:a.plen])
    sids.append(sid)
execs, p0 = [pool.sess[s]["ex"] for s in sids], [int(pool.sess[s]["pos"]) for s in sids]
for ex in execs:
    arm_states(ex.state, a.cap + 1)
print(f"loaded {time.time() - t0:.1f}s", flush=True)
text = pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(400)))
mixes = [[int(x) for x in m.split(",")] for m in a.mixes.split("/")]
cells = {("plain", ""): (1, None, None), ("grid", f"8x{a.cap}"): (a.cap + 1, None, None)}
for ks in mixes:
    lab = ",".join(map(str, ks))
    cells["grid", lab] = (max(ks) + 1, None, ks)
    cells["flat", lab] = (a.cap + 1, N + sum(ks), ks)              # the graph the server captures: one for every sharing of these rows
cells = {k: c for k, c in cells.items() if k[0] in a.kinds.split(",")}
graphs, mem = {}, {}
for key, (M, S, _) in cells.items():
    if (M, S) not in graphs:
        m0 = torch.cuda.memory_reserved()
        graphs[M, S] = BatchGraphDecode(execs, warmups=1, rows=M, wrap=verify_pass if M > 1 else None, total=S)
        mem[M, S] = m0


def copy_of(ex):
    """(copies of every tensor and count of the state slots, the other slots' snapshots)"""
    own = {k: {n: v.clone() if torch.is_tensor(v) else v for n, v in st.items() if torch.is_tensor(v) or isinstance(v, (int, float))}
           for k, st in ex.state.items() if isinstance(st, dict)}
    return own, snapshot_states({k: st for k, st in ex.state.items() if k not in own}, light=True)


def put_back(ex, snap):
    """in place: a captured graph reads the buffers a slot holds now, so no slot gets another one (a grown store keeps its rows)"""
    own, rest = snap
    for k, vals in own.items():
        st = ex.state[k]
        for n, v in vals.items():
            if not torch.is_tensor(v):
                st[n] = v
            elif torch.is_tensor(st.get(n)) and st[n].shape == v.shape:
                st[n].copy_(v)
    restore_states({k: ex.state[k] for k in rest}, rest)


START = [copy_of(ex) for ex in execs]


def once(M, S, ks, r=0):
    toks = [text[(r * 7 + i * 31 + j) % len(text)] for i in range(N) for j in range(M)]
    t = time.perf_counter()
    lg = graphs[M, S].run(toks, p0, **({} if S is None else {"ks": ks}))
    ids = lg.argmax(-1).tolist()
    once.ms = 1e3 * (time.perf_counter() - t)
    for ex, sn in zip(execs, START):
        put_back(ex, sn)
    return ids


for (M, S, ks) in cells.values():
    for r in range(3):
        once(M, S, ks, r)
    if (M, S) in mem and mem[M, S] is not None and graphs[M, S].n_capture:
        print(f"graph rows/session {M} total {S}: {(torch.cuda.memory_reserved() - mem[M, S]) / 2 ** 20:.0f} MiB captures {graphs[M, S].n_capture}", flush=True)
        mem[M, S] = None
if a.check:
    def rows_of(M, S, ks, r=5):
        """argmax per session, its own rows only"""
        ids, at, out = once(M, S, ks, r), 0, []
        for i, k in enumerate(ks):
            at = i * M if S is None else at
            out.append(ids[at:at + k + 1])
            at += k + 1
        return out
    for ks in [[0] * N, *mixes]:
        S, ref = N + sum(ks), None
        for name, key in (("plain", (1, None)), ("equal 1 + max", (max(ks) + 1, None)), ("equal 1 + cap", (a.cap + 1, None)), ("flat", (a.cap + 1, S))):
            if key not in graphs:
                continue
            x, y = (rows_of(*key, ks if key[0] > 1 else [0] * N) for _ in range(2))
            ref = ref or x
            bad = [(i, j) for i in range(N) for j, (u, v) in enumerate(zip(ref[i], x[i])) if u != v]
            print(f"check {ks} {name:14s} twice the same {x == y}, {len(bad)} rows differ from the first line {bad}", flush=True)
            ref = x if len(ref[0]) < len(x[0]) else ref
ms = {k: [] for k in cells}
end, r = time.time() + a.sec * len(cells), 0
while time.time() < end or r < 5:
    for k, (M, S, ks) in cells.items():
        once(M, S, ks, r)
        ms[k].append(once.ms)
    r += 1
base = statistics.median(ms.get(("plain", ""), next(iter(ms.values()))))
for (kind, lab), v in ms.items():
    M, S, ks = cells[kind, lab]
    rows, med = S or N * M, statistics.median(v)
    print(f"{kind:5s} {lab:18s} rows {rows:3d}  {med:7.2f} ms  x{med / base:.2f} plain  {(med - base) / max(1, rows - N):.3f} ms a row more  (n {len(v)})", flush=True)
