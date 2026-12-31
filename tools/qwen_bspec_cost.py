"""Qwen3.8 27B EXL3 CUDA (G5 batch spec): cost of ONE batched verify CUDA graph over N sessions x M rows (M = 1 + draft depth), before building the batch spec.
Usage: PACK [OUT.json] [CTXS=short,8192] [NS=1,2,4,8] [MS=1,2,3,4] [REPS=10] 
Per (ctx, N, M): ms per replay of BatchGraphDecode(rows=M, wrap=verify_pass) with the per-session rewind (keep 1 row, as a full reject) and the host sync of a real
round (argmax of all rows to host). M = 1 is the plain batch step. Also: the single-session MTP draft graph (R = 1 .. 4 committed rows), ms per call.
Break-even: a round of N x M rows pays when ms(N, M) + draft < ms(N, 1) * tokens/round (tokens/round ~ 1 + accepted, 2.6-2.8 at depth 3 on normal prompts)."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.spec.state_iface import arm_states, head_last_row, rewind_states, snapshot_states, verify_pass
from kyojin_core.spec.heads.mtp_gqa import with_taps, pack_mtp_drafter
from kyojin_core.backends.cuda.graph_decode import BatchGraphDecode, reserve
import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401
import adapters

a = sys.argv
pack = a[1]
OUT = a[2] if len(a) > 2 else None
CTXS = (a[3] if len(a) > 3 else "short,8192").split(",")
NS = [int(x) for x in (a[4] if len(a) > 4 else "1,2,4,8").split(",")]
MS = [int(x) for x in (a[5] if len(a) > 5 else "1,2,3,4").split(",")]
REPS = int(a[6]) if len(a) > 6 else 10
GDNS = ["1"]                                                  # gdn_batch (projections once)
M = adapters.load("qwen38", pack, "cuda")
G = with_taps(M.graph)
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


def new_state(slot, spec):
    st = M.new_state(slot, spec)
    if isinstance(st, dict):
        st["max_ctx"] = NEED
    return st


def session(ids):
    ex = Executor(G, M.backend, M.weights, new_state)
    arm_states(ex.state, max(MS))                                   # per-row GDN history (in-place rewind), before any capture
    for s in range(0, len(ids), 1024):
        t = torch.as_tensor(ids[s:s + 1024], dtype=torch.long, device=dev)
        with head_last_row():
            ex.run(tokens=t, pos=torch.arange(s, s + t.numel(), device=dev), head_rows="last")
    reserve(ex, NEED)
    return ex


def sync():
    torch.cuda.synchronize()


res = {}
for ctx in CTXS:
    prompts = [prompt(i, ctx) for i in range(max(NS))]
    NEED = max(len(x) for x in prompts) + 4 * (REPS + 8) * max(MS) + 64
    execs = [session(ids) for ids in prompts]
    pos = [len(ids) for ids in prompts]
    for gd, n, m in [(gd, n, m) for gd in GDNS for n in NS for m in MS]:
        if True:
            bg = BatchGraphDecode(execs[:n], rows=m, wrap=verify_pass if m > 1 else None)
            toks = [int(prompts[i][-1]) for i in range(n) for _ in range(m)]

            def one():
                s0 = [snapshot_states(ex.state) for ex in execs[:n]]
                lg = bg.run(toks, pos[:n])
                am = lg.argmax(-1).tolist()                       # the one host sync of a round
                for i, ex in enumerate(execs[:n]):
                    if m > 1:
                        rewind_states(ex.state, s0[i], 1, rows=m)
                    pos[i] += 1
                return am
            for _ in range(bg.warm + 2):
                one()
            sync(); t0 = time.time()
            for _ in range(REPS):
                one()
            sync()
            ms = (time.time() - t0) / REPS * 1e3
            res[f"{ctx}/gdn{gd}/N{n}/M{m}"] = round(ms, 2)
            print(f"{ctx} gdn_batch={gd} N={n} M={m} rows={n * m} {ms:.2f} ms/round (captures {bg.n_capture})", flush=True)
            del bg
            torch.cuda.empty_cache()
    # single-session MTP draft graph (the per-session draft chain the batched version replaces)
    dr = pack_mtp_drafter(G, M.backend, M.weights, depth=max(MS) - 1)
    if dr is not None:
        dr.reset(prompts[0]); dr.reserve(NEED)
        H = torch.zeros(max(MS), dr.m.D, dtype=torch.float16, device=dev)
        for R in range(1, max(MS) + 1):
            for _ in range(4):
                dr._draft(prompts[0][-R:], H[:R], pos[0] + 8)
            sync(); t0 = time.time()
            for _ in range(REPS):
                dr._draft(prompts[0][-R:], H[:R], pos[0] + 8).tolist()
            sync()
            res[f"{ctx}/draft_R{R}"] = round((time.time() - t0) / REPS * 1e3, 2)
            print(f"{ctx} draft R={R} depth={dr.depth} {res[f'{ctx}/draft_R{R}']} ms", flush=True)
    del execs
    torch.cuda.empty_cache()
    if OUT:
        json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
