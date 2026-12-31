"""Qwen3.8 27B EXL3 CUDA: correctness gate of the batched decode (SessionPool.decode_batch: N sessions in ONE CUDA graph pass, BatchGraphDecode) vs the solo decode
(the same session alone, T = 1 GraphDecode), teacher-forced on the same token sequences (same method as qwen_spec_gate.py).
16 prompts (8 normal, 4 long, 4 repetitive; at CTX_LONG the same prompts behind a filler doc). Per prompt: prefill, greedy-generate N_NEW tokens ALONE (T = 1 graph) = the fixed
sequence + reference logprobs; re-run the solo teacher-forced (floor: solo vs solo, must be 0); then groups of 8 sessions are prefilled and stepped through decode_batch, forced to the
SAME tokens, logprobs saved per step. Mode: graph (the batch graph).
Reports KL(solo || batch) mean / p99 / max per position and top-1 agreement per ctx and mode; every top-1 flip with the top-2 margin (solo and batch) to tell near-ties from real errors.
Pass: KL mean ~1e-4, top-1 >= 99 %.
Usage: PACK [N_NEW=64] [OUT.json] [CTX_LONG=8192 (0 = skip)] [MODES=graph]"""
import gc, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.sessions import SessionPool
from kyojin_core.backends.cuda.graph_decode import GraphDecode, reserve
from kyojin_core.spec.state_iface import head_last_row
import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401
import adapters

CODE = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
ARTICLE = ("Gradient descent updates parameters in the direction of the negative gradient of the loss. The learning rate controls the step size: too large and "
           "the iterates diverge, too small and convergence is slow. Momentum keeps an exponential average of past gradients, which damps oscillations in "
           "narrow valleys. Adam combines momentum with a per-parameter scale from the running second moment, and adds bias correction for the first steps. "
           "Weight decay shrinks parameters toward zero; in AdamW it is decoupled from the adaptive scale. Learning-rate warmup avoids large early updates "
           "while the moment estimates are still noisy, and cosine decay lowers the rate smoothly toward the end of training. ") * 3
PROMPTS = {
    "normal": ["Explain what a hash table is in two sentences.", "What is 17 times 23? Show the steps.", "Summarise the plot of Romeo and Juliet.",
               "Write a Python class Stack with push, pop, peek and is_empty, with docstrings and a short usage example.",
               "Write an SQL query that returns the 5 customers with the highest total order amount, given tables customers(id, name) and orders(id, customer_id, amount).",
               "What is the difference between TCP and UDP? Give one use case for each.", "Solve x^2 - 5x + 6 = 0 and check both roots.",
               "Translate into French: 'The meeting was moved to Thursday because the projector was broken.'"],
    "long": ["Read this text and list the three most important ideas, then explain which one matters most for training large models:\n\n" + ARTICLE,
             "Review this code for bugs and style, then rewrite it:\n\n" + CODE * 4 + "\nprint([fib(i) for i in range(20)])\n",
             "Here is the start of a story. Continue it for a few paragraphs, keeping the tone:\n\nThe lighthouse keeper had not seen a ship in eleven days. "
             "Every evening he climbed the hundred and twelve steps, wound the clockwork, lit the lamp and wrote the same line in the log: no vessels sighted. "
             "On the twelfth evening the lamp would not light, and from the dark water below came the sound of a bell.",
             "Rewrite this email to be shorter and more polite:\n\nHi team, I have noticed that several of you keep pushing directly to the main branch without "
             "review, which breaks the build for everyone else and wastes hours every week. From now on every change must go through a pull request with at "
             "least one approval, and the CI must be green before merging. If this keeps happening I will remove push rights. Also please stop scheduling "
             "meetings on Friday afternoons, nobody is available then. Thanks."],
    "repetitive": ["Repeat this code exactly, then add a docstring to each function:\n" + CODE + "\n" + CODE.replace("fib", "fib2"),
                   "List the days of the week, then the months of the year, then repeat the days of the week in French.",
                   "Count from 1 to 40 in words, one number per line.",
                   "Repeat the following sentence ten times, numbered: The quick brown fox jumps over the lazy dog."],
}
a = sys.argv
pack = a[1]
NN = int(a[2]) if len(a) > 2 else 64
OUT = a[3] if len(a) > 3 else None
CTXL = int(a[4]) if len(a) > 4 else 8192
MODES = (a[5] if len(a) > 5 else "graph").split(",")
G = 8
M = adapters.load("qwen38", pack, "cuda"); dev = torch.device("cuda")
FILL = ["The quick brown fox jumps over the lazy dog near the river bank. ", "A small boat drifted slowly across the quiet harbour as the evening bells rang. ",
        "Engineers reviewed the build logs twice before approving the release candidate. ", "The market opened lower on Tuesday while traders waited for the central bank statement. "]
ALL = [q for cls in ("normal", "long", "repetitive") for q in PROMPTS[cls]]
CLS = [cls for cls in ("normal", "long", "repetitive") for _ in PROMPTS[cls]]
assert len(ALL) == 16
res = {"n_new": NN, "group": G}


def dump():
    if OUT:
        json.dump(res, open(OUT, "w"))


def chat(c):
    return M.chat_ids([{"role": "user", "content": c}], False)


def prompt(i, ctx):
    q = ALL[i]
    if ctx == "short":
        return chat(q)
    sent = FILL[i % len(FILL)] if i % 2 else FILL[(i + 1) % len(FILL)]
    per = (len(chat(sent * 200)) - len(chat(""))) / 200
    reps = max(1, int((int(ctx) - 64 - len(chat(q))) / per))
    return chat(f"Document {i}.\n" + sent * reps + "\n\nIgnore the text above. " + q)


def run(ex, ids, p0):
    t = torch.as_tensor(ids, dtype=torch.long, device=dev)
    with head_last_row():
        o = ex.run(tokens=t, pos=torch.arange(p0, p0 + t.numel(), device=dev), head_rows="last")
    return o["logits"].reshape(-1, o["logits"].shape[-1])[-1]


def pool(need):
    p = SessionPool(M.graph, M.backend, M.weights, M.new_state, max_ctx=need, max_sessions=G, run=run, chunk=2048)
    p.dev = dev
    return p


def lsm(x):
    return torch.log_softmax(x.reshape(-1).float(), -1).cpu()


def solo(ids, need, force=None):
    """one session alone on the T = 1 graph; greedy (force None) or teacher-forced; returns (tokens seq[0..NN], logprobs [NN, V] after seq[i])"""
    p = pool(need); s = p.open()
    first = int(p.prefill(s, ids).argmax())
    ex = p.sess[s]["ex"]; reserve(ex, len(ids) + NN + 4)
    g1 = GraphDecode(ex, rows=1)
    seq, lp = [first if force is None else force[0]], []
    for i in range(NN):
        lg = g1.step(seq[-1], len(ids) + i).reshape(-1)
        lp.append(lsm(lg))
        seq.append(int(lg.argmax()) if force is None else force[i + 1])
    del g1, p; gc.collect(); torch.cuda.empty_cache()
    return seq, torch.stack(lp)


def batched(idss, seqs, need):
    """len(idss) sessions through decode_batch, forced to seqs; returns logprobs [S][NN, V]"""
    p = pool(need)
    sids = [p.open() for _ in idss]
    for s, ids in zip(sids, idss):
        p.prefill(s, ids)
    lps = [[] for _ in sids]
    for i in range(NN):
        lg = p.decode_batch({s: seqs[k][i] for k, s in enumerate(sids)})
        for k, s in enumerate(sids):
            lps[k].append(lsm(lg[s]))                                  # rows of a static tensor: consume before the next step
    del p; gc.collect(); torch.cuda.empty_cache()
    return [torch.stack(x) for x in lps]


def compare(P, Q, tag):
    """P, Q: [NN, V] logprobs; returns per-position kl, agree, and flips (pos, solo margin, batch margin)"""
    kl = (P.exp() * (P - Q)).sum(-1).clamp(min=0)
    ap, aq = P.argmax(-1), Q.argmax(-1)
    flips = []
    for i in (ap != aq).nonzero().flatten().tolist():
        tp, tq = P[i].topk(2).values, Q[i].topk(2).values
        flips.append({"tok": i, "solo_margin": float(tp[0] - tp[1]), "batch_margin": float(tq[0] - tq[1]), "solo": int(ap[i]), "batch": int(aq[i]),
                      "batch_logp_gap_on_solo_top": float(Q[i].max() - Q[i][ap[i]])})
    return kl.tolist(), (ap == aq).tolist(), flips


def stats(kl, ag):
    k = torch.tensor(kl)
    return {"positions": len(ag), "kl_mean": k.mean().item(), "kl_p99": k.quantile(0.99).item(), "kl_max": k.max().item(), "top1": sum(ag) / len(ag), "flips": len(ag) - sum(ag)}


def regime(ctx):
    ids_all = [prompt(i, ctx) for i in range(16)]
    need = max(len(x) for x in ids_all) + NN + 8
    print(ctx, "prompt lens", [len(x) for x in ids_all], flush=True)
    seqs, ref, floor = [], [], []
    for i, ids in enumerate(ids_all):
        seq, lp = solo(ids, need); _, lp2 = solo(ids, need, force=seq)      # greedy reference, then the same tokens teacher-forced again (floor)
        seqs.append(seq); ref.append(lp); floor.append(compare(lp, lp2, "floor"))
        print(ctx, "solo", i, CLS[i], len(ids), "floor kl max %.3g" % max(floor[-1][0]), flush=True)
    out = {"prompt_lens": [len(x) for x in ids_all], "floor": stats(sum((f[0] for f in floor), []), sum((f[1] for f in floor), []))}
    print(ctx, "FLOOR", out["floor"], flush=True)
    for mode in MODES:
        kls, ags, flips, per = [], [], [], {}
        for g in range(0, 16, G):
            lps = batched(ids_all[g:g + G], [s[:NN] for s in seqs[g:g + G]], need)
            for k, q in enumerate(lps):
                i = g + k
                kl, ag, fl = compare(ref[i], q, mode)
                kls += kl; ags += ag
                flips += [dict(f, prompt=i, cls=CLS[i], row=k) for f in fl]
                per.setdefault(CLS[i], [[], []]); per[CLS[i]][0] += kl; per[CLS[i]][1] += ag
                print(ctx, mode, i, CLS[i], "kl mean %.3g max %.3g top1 %.3f" % (sum(kl) / len(kl), max(kl), sum(ag) / len(ag)), flush=True)
        out[mode] = dict(stats(kls, ags), by_class={c: stats(*v) for c, v in per.items()}, flips=flips)
        print(ctx, mode.upper(), {k: v for k, v in out[mode].items() if k != "by_class"}, flush=True)
    res[str(ctx)] = out; dump()


regime("short")
if CTXL:
    regime(str(CTXL))
print("RESULT", json.dumps({c: {m: {k: v for k, v in r.items() if k not in ("flips", "by_class", "prompt_lens")} if isinstance(r, dict) else r for m, r in x.items()} for c, x in res.items() if isinstance(x, dict)}), flush=True)
print("DONE", flush=True)
