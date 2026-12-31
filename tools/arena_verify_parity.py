"""Parity of the slot-arena verify graph (ArenaGraphDecode rows=M, wrap=verify_pass) against the per-set one (BatchGraphDecode rows=M) on identical sessions.
Usage: python tools/arena_verify_parity.py PACK [--users 4] [--rows 4] [--ctx 4096] [--plen 256]
Then --rounds verify + rewind rounds (equal and unequal draft counts): each session keeps a random number of rows, and its next one-row step over the arena is compared
with the same step of a session alone, so the state a rewind leaves (history, indexer, KV length) is read by the next logits.
Two copies of the same prompts are prefilled: set X runs the per-set graph, set Y the arena graph (adopted, bucket >= users), same tokens. Prints the max |logit diff|,
argmax agreement per row, the state diff after the step (rec history + conv window), then reruns the arena graph on a SUBSET / permutation of Y (must replay, no capture)."""
import argparse, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("--users", type=int, default=4); ap.add_argument("--rows", type=int, default=4)
ap.add_argument("--ctx", type=int, default=4096); ap.add_argument("--plen", type=int, default=256); ap.add_argument("--rounds", type=int, default=12)
a = ap.parse_args()
os.environ.setdefault("KYOJIN_SLOT_ARENA", "1")
import torch  # noqa: E402
from kyojin_core.backends.cuda.graph_decode import ArenaGraphDecode, BatchGraphDecode  # noqa: E402
from kyojin_core.graph.arena import SlotArena  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from kyojin_core.spec.state_iface import arm_states, rewind_states, snapshot_states, verify_pass  # noqa: E402

pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool; pool.close(eng.sid); pool.max_sessions = 4 * a.users + 1
rng = random.Random(0)
W = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
prompts = [pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(a.plen * 2)))[:a.plen - 7 * u] for u in range(a.users)]
X, Y, Z = [], [], []
for ids in prompts:
    for lst in (X, Y, Z):
        s = pool.open(); pool.prefill(s, ids); lst.append(s)
M, U = a.rows, a.users
exX, exY, exZ = [pool.sess[s]["ex"] for s in X], [pool.sess[s]["ex"] for s in Y], [pool.sess[s]["ex"] for s in Z]
for ex in exX + exY + exZ:
    arm_states(ex.state, M)
p0 = [int(pool.sess[s]["pos"]) for s in X]
toks = torch.randint(1000, 20000, (U * M,), dtype=torch.long)

lz = torch.cat([BatchGraphDecode([e], warmups=1, rows=M, wrap=verify_pass).run(toks.view(U, M)[i].cuda(), [p0[i]]).clone() for i, e in enumerate(exZ)])   # one session per graph: the reference
bg = BatchGraphDecode(exX, warmups=1, rows=M, wrap=verify_pass)
lx = bg.run(toks.cuda(), p0).clone()

ar = SlotArena(pool.g, a.users, a.ctx, pool.dev)
why = ar.why_not(pool.be, exY[0]); assert why is None, why
assert ar.plan(exY[0], M), ar.off_why
for s, ex in zip(Y, exY):
    if not ar.adopt(s, ex):
        print("adopt refused:", ar.off_why)
        for nm, st in ex.state.items():
            if isinstance(st, dict):
                print(" ", nm, {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in st.items() if k in ("conv", "rec", "kk", "sk", "_kvfmt", "_ring", "n")}, "arena:", {k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in ar.t.get(nm, {}).items()})
        raise SystemExit(2)
B = 1
while B < U:
    B *= 2
ag = ArenaGraphDecode(exY[0], ar, B, warmups=1, rows=M, wrap=verify_pass)
ag.rows_meta = (exY, [ar.slot[s] for s in Y], [0] * U)
ly = ag.run(toks.cuda(), p0).clone()
n = U * M
d = (lx[:n].float() - ly[:n].float()).abs()
print(f"verify logits [{U} x {M} rows]: max|diff| {d.max().item():.3e}  mean {d.mean().item():.3e}  argmax equal {(lx[:n].argmax(-1) == ly[:n].argmax(-1)).sum().item()}/{n}")
for nm_, o in (("per-set batch vs solo", lx), ("arena vs solo", ly)):
    dd = (o[:n].float() - lz[:n].float()).abs()
    print(f"  {nm_}: max|diff| {dd.max().item():.3e} mean {dd.mean().item():.3e} argmax equal {(o[:n].argmax(-1) == lz[:n].argmax(-1)).sum().item()}/{n}")
bad = 0
for nm, st in exX[0].state.items():
    if isinstance(st, dict) and "rec" in st:
        for i in range(U):
            sx, sy = exX[i].state[nm], exY[i].state[nm]
            for k in ("rec", "conv"):
                dd = (sx[k].float() - sy[k].float()).abs().max().item()
                if dd > 0:
                    bad += 1
                    if bad <= 6:
                        print(f"  state {nm}[{i}].{k} max|diff| {dd:.3e}")
print(f"gdn state tensors differing: {bad}")
c0 = (ag.n_capture, ag.n_replay)
# subset / permutation of the arena sessions, same bucket: must replay
order = list(range(U))[::-1][:max(1, U - 1)]
ag.rows_meta = ([exY[i] for i in order], [ar.slot[Y[i]] for i in order], [0] * len(order))
tk = torch.stack([toks.view(U, M)[i] for i in order]).reshape(-1).cuda()
ly2 = ag.run(tk, [p0[i] for i in order]).clone()
print(f"subset {order}: captures {c0[0]} -> {ag.n_capture}, replays {c0[1]} -> {ag.n_replay}; logits finite {bool(torch.isfinite(ly2[:len(order) * M]).all())}")

# ---- verify, rewind, next step. "off" = the per-set batch of the same sessions (what serving runs without the arena): the arena is held to its bits.
# "truth" = sessions that only ever decode the kept tokens one row at a time (the noise a T-row batched verify has with or without the arena)
def fresh():
    out = []
    for ids in prompts:
        sid = pool.open()
        pool.prefill(sid, ids)
        out.append(sid)
    return out


for sid in X + Y + Z:
    ar.release(sid)
    pool.close(sid)
Y, Z, T_ = fresh(), fresh(), fresh()                       # arena verify, a session's own verify, the truth
exY, exZ, exT = ([pool.sess[s]["ex"] for s in lst] for lst in (Y, Z, T_))
for ex in exY + exZ:
    arm_states(ex.state, M)
for sid, ex in zip(Y, exY):
    assert ar.adopt(sid, ex), ar.off_why
slots = [ar.slot[s] for s in Y]
B1, BM, BF = (ArenaGraphDecode(exY[0], ar, B, warmups=1, rows=r, wrap=w, total=t) for r, w, t in ((1, None, None), (M, verify_pass, None), (M, verify_pass, U * M)))
vz, vzf = (BatchGraphDecode(exZ, warmups=1, rows=M, wrap=verify_pass, total=t) for t in (None, U * M))
oz = BatchGraphDecode(exZ, warmups=1, rows=1)
ot = [BatchGraphDecode([e], warmups=1, rows=1) for e in exT]
pos = list(p0)
score = {k: [0, 0, []] for k in ("arena vs off", "arena vs truth", "off vs truth", "truth vs its twin")}
C_ = fresh()                                               # control: a second truth
exC = [pool.sess[s]["ex"] for s in C_]
oc = [BatchGraphDecode([e], warmups=1, rows=1) for e in exC]


def states_diff():
    """per (block state, key): the largest relative difference of the live values, arena vs off / off vs truth / arena vs truth"""
    out = {}
    for i in range(U):
        for nm, st in exT[i].state.items():
            if not isinstance(st, dict):
                continue
            for k in ("conv", "rec", "hist", "S", "tail_k", "blk_k"):
                if k not in st:
                    continue
                y, z, t = (ex[i].state[nm][k].float() for ex in (exY, exZ, exT))
                n = pos[i]
                if k == "tail_k":
                    live = [q % t.shape[0] for q in range(n - n % 4, n)]
                    y, z, t = y[live], z[live], t[live]
                elif k == "blk_k":
                    y, z, t = y[:n // 4], z[:n // 4], t[:n // 4]
                elif k == "conv" and t.ndim == 3:
                    y, z, t = y[..., :3], z[..., :3], t[..., :3]
                elif k == "rec" and t.ndim > 2:
                    y, z, t = y[:, 0], z[:, 0], t[:, 0]
                if not t.numel():
                    continue
                scale = t.abs().max().item() + 1e-9
                key = f"{nm}.{k}"
                was = out.get(key, (0.0, 0.0, 0.0))
                out[key] = tuple(max(w, (a_ - b_).abs().max().item() / scale) for w, (a_, b_) in zip(was, ((y, z), (z, t), (y, t))))
    return out


def note(name, got, want):
    sc = score[name]
    sc[0] += int(got.argmax() == want.argmax())
    sc[1] += 1
    sc[2].append((got.float() - want.float()).abs().max().item())


nxt = [int(rng.randrange(1000, 20000)) for _ in range(U)]
for r in range(a.rounds):
    flat = r % 2 == 1
    ks = [rng.randrange(0, M) for _ in range(U)] if flat else [M - 1] * U
    text = pk.tokenizer.encode(" ".join(rng.choice(W) for _ in range(U * M * 2)))
    rows = [[nxt[i]] + text[i * M:i * M + M - 1] for i in range(U)]
    sy, sz = [snapshot_states(e.state, light=True) for e in exY], [snapshot_states(e.state, light=True) for e in exZ]
    tk = torch.tensor([t for row in rows for t in row]).cuda()
    g = BF if flat else BM
    g.rows_meta = (exY, slots, [e.rope_delta for e in exY])
    ly = (g.run(tk, pos, ks=ks) if flat else g.run(tk, pos)).clone()
    at = [sum(k + 1 for k in ks[:i]) for i in range(U)] if flat else [i * M for i in range(U)]
    keeps = [rng.randrange(1, ks[i] + 2) for i in range(U)]
    lz_all = (vzf.run(tk, pos, ks=ks) if flat else vz.run(tk, pos)).clone()
    for i in range(U):
        lz = lz_all[at[i]:at[i] + M]
        assert rewind_states(exY[i].state, sy[i], keeps[i], rows=M) and rewind_states(exZ[i].state, sz[i], keeps[i], rows=M), "rewind refused"
        for j in range(keeps[i]):
            lt = ot[i].run(torch.tensor([rows[i][j]]).cuda(), [pos[i] + j]).reshape(-1).clone()
            note("arena vs truth", ly[at[i] + j], lt)
            note("off vs truth", lz[j], lt)
            note("arena vs off", ly[at[i] + j], lz[j])
            note("truth vs its twin", oc[i].run(torch.tensor([rows[i][j]]).cuda(), [pos[i] + j]).reshape(-1).clone(), lt)
        pos[i] += keeps[i]
    if r < 2:
        d = states_diff()
        bad = [(k, v) for k, v in d.items() if v[0]]
        print(f"  round {r} after rewind: {len(d) - len(bad)}/{len(d)} states bit-equal arena/off" + "".join(f"; {k} {v[0]:.2e} (off/truth {v[1]:.2e})" for k, v in bad[:5]))
    nxt = [int(rng.randrange(1000, 20000)) for _ in range(U)]
    B1.rows_meta = (exY, slots, [e.rope_delta for e in exY])
    l1 = B1.run(torch.tensor(nxt).cuda(), pos).clone()
    step = []
    lz_all = oz.run(torch.tensor(nxt).cuda(), pos).clone()
    for i in range(U):
        lz = lz_all[i]
        lt = ot[i].run(torch.tensor([nxt[i]]).cuda(), [pos[i]]).reshape(-1).clone()
        note("arena vs truth", l1[i], lt)
        note("off vs truth", lz, lt)
        note("arena vs off", l1[i], lz)
        note("truth vs its twin", oc[i].run(torch.tensor([nxt[i]]).cuda(), [pos[i]]).reshape(-1).clone(), lt)
        step.append(score["arena vs off"][2][-1])
    pos = [p + 1 for p in pos]
    nxt = [int(l1[i].argmax()) for i in range(U)]
    print(f"round {r} {'flat' if flat else 'full'} ks={ks} keep={keeps}: step after the rewind, arena vs off max|diff| {max(step):.3e}", flush=True)
for name, (same, n, d) in score.items():
    d = sorted(d)
    print(f"{name}: argmax equal {same}/{n}, |diff| median {d[len(d) // 2]:.3e} p90 {d[9 * len(d) // 10]:.3e} max {d[-1]:.3e}")
