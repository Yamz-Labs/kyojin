"""Qwen3.8 27B EXL3 CUDA: N concurrent users on ONE SessionPool (G5). Usage: PACK [OUT.json] [CTXS=short,8192] [USERS=1,2,4,8] [N_NEW=64]
Per (ctx, users): aggregate and per-user decode tok/s of
  seq    decode_round, one session after the other (the old pool behaviour)
  batch  decode_batch: one CUDA graph over N sessions (BatchGraphDecode)
and token identity of every user's greedy output against the same prompt decoded alone (first differing index or None).
Target: 8 users aggregate >= 4x the single-user graph decode."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.sessions import SessionPool
from kyojin_core.spec.state_iface import head_last_row
import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401
import adapters

a = sys.argv
pack = a[1]
OUT = a[2] if len(a) > 2 else None
CTXS = (a[3] if len(a) > 3 else "short,8192").split(",")
USERS = [int(x) for x in (a[4] if len(a) > 4 else "1,2,4,8").split(",")]
NN = int(a[5]) if len(a) > 5 else 64
WARM = 4
M = adapters.load("qwen38", pack, "cuda")
dev = torch.device("cuda")
QS = ["Write a Python class Stack with push, pop, peek and is_empty, with docstrings.", "Explain what a hash table is in two sentences.",
      "What is 17 times 23? Show the steps.", "Summarise the plot of Romeo and Juliet.", "List the days of the week in French.",
      "Give three tips to learn the guitar.", "Why is the sky blue?", "Write a haiku about autumn."]
SENT = "The quick brown fox jumps over the lazy dog while the river keeps flowing past the old stone bridge. "


def prompt(i, ctx):
    q = QS[i % len(QS)]
    if ctx == "short":
        return M.chat_ids([{"role": "user", "content": q}], False)
    per = (len(M.chat_ids([{"role": "user", "content": SENT * 200}], False)) - len(M.chat_ids([{"role": "user", "content": ""}], False))) / 200
    reps = max(1, int((int(ctx) - 80) / per))
    return M.chat_ids([{"role": "user", "content": SENT * reps + f"\n\nIgnore the text above (user {i}). " + q}], False)


def run(ex, ids, p0):
    t = torch.as_tensor(ids, dtype=torch.long, device=dev)
    with head_last_row():
        o = ex.run(tokens=t, pos=torch.arange(p0, p0 + t.numel(), device=dev), head_rows="last")
    return o["logits"].reshape(-1, o["logits"].shape[-1])[-1]


def pool(n, need):
    p = SessionPool(M.graph, M.backend, M.weights, M.new_state, max_ctx=need, max_sessions=8, run=run, chunk=2048)
    p.dev = dev
    return p


def decode(p, prompts, batched):
    """prefill every session, then NN - 1 rounds; returns ({sid: tokens}, decode seconds)"""
    sids = {p.open(): ids for ids in prompts}
    out = {}
    for s, ids in sids.items():
        out[s] = [int(p.prefill(s, ids).argmax())]
    step = p.decode_batch if batched else p.decode_round
    for r in range(NN - 1):
        if r == WARM:                                                # the first rounds (autotune, capture) are not timed
            torch.cuda.synchronize(); t0 = time.time()
        lg = step({s: o[-1] for s, o in out.items()})
        for s, l in lg.items():
            out[s].append(int(l.argmax()))
    torch.cuda.synchronize()
    return out, time.time() - t0


res = {}
for ctx in CTXS:
    prompts = [prompt(i, ctx) for i in range(max(USERS))]
    need = max(len(x) for x in prompts) + NN + 8
    p = pool(1, need)
    solo = []
    for ids in prompts:                                              # each prompt alone (the identity reference + single-user rate)
        p1 = pool(1, need)
        o, dt = decode(p1, [ids], False)
        solo.append(list(o.values())[0]); del p1
    for n in USERS:
        r = {}
        for mode, batched in (("seq", False), ("batch", True)):
            pl = pool(n, need)
            o, dt = decode(pl, prompts[:n], batched)
            toks = list(o.values())
            diffs = [next((i for i, (x, y) in enumerate(zip(toks[k], solo[k])) if x != y), None) for k in range(n)]
            r[mode] = {"agg_tok_s": round(n * (NN - 1 - WARM) / dt, 2), "per_user_tok_s": round((NN - 1 - WARM) / dt, 2), "first_diff": diffs}
            print(ctx, n, mode, r[mode], flush=True)
            del pl
        res[f"{ctx}/{n}"] = r
        if OUT:
            json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
