"""Qwen3.8 27B EXL3 CUDA: correctness gate of the speculative verify path vs the plain decode path, teacher-forced on the same token sequences.
Per prompt: prefill once, snapshot the small states (GDN rec / conv, KV lengths), run the plain T = 1 graph decode greedily (its logits and its continuation
= the reference), restore, then run the M-row VERIFY graph (GraphDecode rows=M under verify_pass, armed GDN history) over the same continuation,
teacher-forced: each pass takes the next M reference tokens, keeps a random k in 1..M rows (the in-place rewind of a rejected tail, as a real
spec round) and continues at +k. Reports KL(plain || verify) mean / p99 / max per position and top-1 agreement, per prompt class, at short ctx and at CTX_LONG.
Pass: KL mean ~1e-4, top-1 >= 99 %.
Usage: PACK [N_SHORT] [N_LONG] [DEPTH] [OUT.json] [CTX_LONG (0 = skip)]"""
import gc, json, os, random, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.backends.cuda.graph_decode import GraphDecode, reserve
from kyojin_core.spec.state_iface import arm_states, head_last_row, reset_states, rewind_states, snapshot_states, verify_pass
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
NS, NL = (int(a[2]) if len(a) > 2 else 128), (int(a[3]) if len(a) > 3 else 64)
D = int(a[4]) if len(a) > 4 else 3
OUT = a[5] if len(a) > 5 else None
CTXL = int(a[6]) if len(a) > 6 else 32768
M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"
ROWS = D + 1
KEEP = os.environ.get("GATE_KEEP", "rand")        # rand = random k per pass + in-place rewind; full = keep all M rows (no rewind)
VMODE = os.environ.get("GATE_VERIFY", "graph")    # graph = the M-row verify CUDA graph (armed GDN history); eager = a plain eager M-row pass, no history (noise floor)
REGIMES = os.environ.get("GATE_REGIMES", "short,long").split(",")
rng = random.Random(0)
res = {"depth": D, "rows": ROWS, "keep": KEEP, "verify": VMODE}


def dump():
    if OUT:
        json.dump(res, open(OUT, "w"))


def chat(c):
    return M.chat_ids([{"role": "user", "content": c}], False)


def save(ex):
    """copy of everything but the (position-indexed) KV buffers: GDN rec / conv windows, lengths"""
    s = {}
    for nm, st in ex.state.items():
        if isinstance(st, dict):
            s[nm] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items() if k not in ("kk", "vv", "spec")}
    return s


def load(ex, s):
    for nm, d in s.items():
        st = ex.state[nm]
        for k, v in d.items():
            if torch.is_tensor(v) and torch.is_tensor(st.get(k)) and st[k].shape == v.shape:
                st[k].copy_(v)                                         # in place: captured graphs keep their pointers
            else:
                st[k] = v.clone() if torch.is_tensor(v) else v


def one(ex, g1, gm, ids, n):
    reset_states(ex.state)
    arm_states(ex.state, ROWS)
    o = None
    for c0 in range(0, len(ids), 2048):
        with head_last_row():
            o = ex.run(tokens=torch.as_tensor(ids[c0:c0 + 2048], dtype=torch.long, device=dev), pos=torch.arange(c0, min(len(ids), c0 + 2048), device=dev), head_rows="all")
    first = int(o["logits"].reshape(-1, o["logits"].shape[-1])[-1].argmax())
    reserve(ex, len(ids) + n + ROWS + 2)
    s0 = save(ex)
    L = len(ids)
    seq, lp = [first], []
    for i in range(n):                                                 # plain T = 1 graph path, greedy: reference logits + continuation
        lg = g1.step(seq[-1], L + i).reshape(-1)
        lp.append(torch.log_softmax(lg.float(), -1))
        seq.append(int(lg.argmax()))
    lp = torch.stack(lp)                                               # lp[i]: plain logprobs after token seq[i] at position L + i
    load(ex, s0)
    kl, agree, i, passes, rewinds = [], [], 0, 0, 0
    while i < n:
        toks = seq[i:i + ROWS]
        toks = toks + [toks[-1]] * (ROWS - len(toks))                  # padding rows past the end: causal, cannot change earlier rows
        k = min(rng.randint(1, ROWS) if KEEP == "rand" and VMODE == "graph" else ROWS, n - i)
        sn = snapshot_states(ex.state)
        if VMODE == "graph":
            out = gm.run(toks, L + i)["logits"]
        else:
            if n - i < ROWS:                                           # eager: no rewind possible, run exactly the remaining rows
                toks, k = toks[:n - i], n - i
            out = ex.run(tokens=torch.as_tensor(toks, dtype=torch.long, device=dev), pos=torch.arange(L + i, L + i + len(toks), device=dev), head_rows="all")["logits"]
        q = torch.log_softmax(out.reshape(len(toks), -1)[:k].float(), -1)
        p = lp[i:i + k]
        kl += (p.exp() * (p - q)).sum(-1).tolist()
        agree += (p.argmax(-1) == q.argmax(-1)).tolist()
        if k < ROWS:
            assert rewind_states(ex.state, sn, k, rows=ROWS), "in-place rewind refused"
            rewinds += 1
        passes += 1; i += k
    return {"kl": kl, "agree": agree, "passes": passes, "rewinds": rewinds, "n": n}


def stats(rs):
    kl = torch.tensor(sum((r["kl"] for r in rs), [])).clamp(min=0)
    ag = sum((r["agree"] for r in rs), [])
    return {"positions": len(ag), "kl_mean": kl.mean().item(), "kl_p99": kl.quantile(0.99).item(), "kl_max": kl.max().item(), "top1": sum(ag) / len(ag),
            "passes": sum(r["passes"] for r in rs), "rewinds": sum(r["rewinds"] for r in rs)}


def regime(name, wrap, n):
    ex = Executor(M.graph, M.backend, M.weights, M.new_state)
    g1, gm = GraphDecode(ex, rows=1), GraphDecode(ex, rows=ROWS, wrap=verify_pass)
    per = {}
    for cls, qs in PROMPTS.items():
        for j, q in enumerate(qs):
            r = one(ex, g1, gm, wrap(q), n)
            per.setdefault(cls, []).append(r)
            st = stats([r])
            print(name, cls, j, st, flush=True)
    out = {cls: stats(rs) for cls, rs in per.items()}
    out["all"] = stats(sum(per.values(), []))
    out["peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    print("RESULT", name, out, flush=True)
    res[name] = out; dump()
    del ex, g1, gm; gc.collect(); torch.cuda.empty_cache()


if "short" in REGIMES:
    regime("short", chat, NS)
if CTXL and "long" in REGIMES:
    SENT = "The quick brown fox jumps over the lazy dog near the river bank. "
    per_tok = (len(chat(SENT * 200)) - len(chat(""))) / 200

    def long_wrap(q):
        reps = int((CTXL - 64 - len(chat(q))) / per_tok)
        return chat(SENT * reps + "\n\nIgnore the text above. " + q)
    torch.cuda.reset_peak_memory_stats()
    regime("long", long_wrap, NL)
print("DONE", flush=True)
