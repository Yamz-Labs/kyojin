"""Qwen3.8 27B EXL3 CUDA: speculative decode ON the whole-step CUDA graph (GraphSpec graph mode: verify graph + in-place GDN rewind, n-gram drafter) vs the
plain T = 1 graph decode (PlainDecode), greedy, same executor reuse for both. Usage: PACK [N] [DEPTH] [OUT.json] [CTX_LONG (0 = skip)]
  1. selfcheck: armed verify of M rows + in-place rewind to k rows == k plain decode steps (GDN rec / conv window, static KV length, next logits)
  2. replay cost per row count (1 .. DEPTH + 1)
  3. short ctx: the 6 bench prompts of qwen_graph_spec_bench (2 repetitive, 4 normal): tok/s, acceptance, identity
  4. long ctx (CTX_LONG, default 32768): the qwen_ctx_bench filler (repetitive) and the same filler + a normal question"""
import gc, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "decensor")); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.graph.exec import Executor
from kyojin_core.spec.graph_spec import GraphSpec, PlainDecode
from kyojin_core.spec.drafters import CopyDrafter
from kyojin_core.spec.state_iface import arm_states, reset_states, rewind_states, snapshot_states
from kyojin_core.spec.heads.mtp_gqa import pack_mtp_drafter, with_taps
import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401 (registers the state kinds)
import adapters

CODE = "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n"
PROMPTS = ["Repeat this code exactly, then add a docstring to each function:\n" + CODE + "\n" + CODE.replace("fib", "fib2"),
           "Write a Python class Stack with push, pop, peek and is_empty, with docstrings and a short usage example.",
           "List the days of the week, then the months of the year, then repeat the days of the week in French.",
           "Explain what a hash table is in two sentences.", "What is 17 times 23? Show the steps.", "Summarise the plot of Romeo and Juliet."]
REPETITIVE = {0, 2}
a = sys.argv
pack, N, D = a[1], int(a[2]) if len(a) > 2 else 128, int(a[3]) if len(a) > 3 else 4
OUT = a[4] if len(a) > 4 else None
CTXL = int(a[5]) if len(a) > 5 else 32768
PARTS = set((a[6] if len(a) > 6 else "self,short,long").split(","))
DRAFTER = a[7] if len(a) > 7 else "mtp"                            # mtp = the pack's own MTP head (taps "hn"), ngram = prompt lookup, binder = greedy_decoder + spec.binder
M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"
EOS = set(M.eos)
res = {"depth": D, "n": N, "drafter": DRAFTER}


def new_ex(taps=False):
    return Executor(with_taps(M.graph) if taps else M.graph, M.backend, M.weights, M.new_state)


def new_spec():
    """(executor, GraphSpec) with the chosen drafter"""
    if DRAFTER == "mtp":
        ex = new_ex(True)
        dr = pack_mtp_drafter(M.graph, M.backend, M.weights, depth=D, graph_mode=True)
        assert dr is not None, "pack has no MTP head"
        return ex, GraphSpec(ex, dr, list(dr.tap_names), depth=D, graph=True)
    if DRAFTER == "binder":                                        # the production path: greedy_decoder -> spec.binder.bind_drafter (no flags)
        from kyojin_core.spec.graph_spec import greedy_decoder
        ex = new_ex()
        gs = greedy_decoder(ex, depth=D)
        assert isinstance(gs, GraphSpec), "binder bound no head: %s" % type(gs).__name__
        return gs.ex, gs
    ex = new_ex()
    return ex, GraphSpec(ex, CopyDrafter(), [], depth=D, graph=True)


def quality(ex, ids, y):
    """teacher-forced plain pass over prompt + spec output: top-1 agreement of each spec token with the plain model's argmax, and the mean logit margin
    (max logit - logit of the spec token; 0 when it is the argmax)"""
    reset_states(ex.state)
    full = list(ids) + list(y[:-1])
    keep = []
    for c0 in range(0, len(full), 2048):                           # chunked (32K prompts): keep the logits of the generated rows only
        o = ex.run(tokens=torch.as_tensor(full[c0:c0 + 2048], dtype=torch.long, device=dev), pos=torch.arange(c0, min(len(full), c0 + 2048), device=dev), head_rows="all")["logits"]
        o = o.reshape(-1, o.shape[-1])
        lo = max(0, len(ids) - 1 - c0)
        if lo < o.shape[0]:
            keep.append(o[lo:].float())
    lg = torch.cat(keep)
    yt = torch.as_tensor(y, device=dev)
    top1 = (lg.argmax(-1) == yt).float().mean().item()
    marg = (lg.max(-1).values - lg.gather(-1, yt[:, None])[:, 0]).mean().item()
    reset_states(ex.state)
    return {"top1": top1, "margin": marg}


def dump():
    if OUT:
        json.dump(res, open(OUT, "w"))


def first_diff(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))


# ---- 1. selfcheck on the real kernels: verify M rows (eager, armed) + rewind to k == k single steps
def selfcheck():
    ids = M.chat_ids([{"role": "user", "content": PROMPTS[1]}], False)
    rows = D + 1
    out = {}
    for k in (1, 2, rows - 1, rows):
        ea, eb = new_ex(), new_ex()
        arm_states(eb.state, rows)
        run = lambda ex, t, p0: ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device=dev), pos=torch.arange(p0, p0 + len(t), device=dev), head_rows="all")["logits"]
        la, lb = run(ea, ids, 0), run(eb, ids, 0)
        toks = [int(la.reshape(-1, la.shape[-1])[-1].argmax())] + [11, 220, 1000, 42, 7, 99][:rows - 1]
        p0 = len(ids)
        for i in range(k):
            la = run(ea, toks[i:i + 1], p0 + i)
        s0 = snapshot_states(eb.state)
        from kyojin_core.spec.state_iface import verify_pass
        with verify_pass():
            lv = run(eb, toks, p0)
        ok = rewind_states(eb.state, s0, k)
        ec = new_ex(); run(ec, ids, 0); run(ec, toks[:k], p0)          # unarmed: ONE pass of the kept rows (no history kernels, no rewind)
        er = ec2 = 0.0
        for nm, st in ec.state.items():
            if "rec" in st:
                sb = eb.state[nm]
                er = max(er, float((st["rec"][:, 0] - sb["rec"][:, 0]).abs().max()))
                ec2 = max(ec2, float((st["conv"][:, :, :st["_K"]].float() - sb["conv"][:, :, :sb["_K"]].float()).abs().max()))
        del ec
        nx = [77]
        la2, lb2 = run(ea, nx, p0 + k), run(eb, nx, p0 + k)
        dr = dc = 0.0
        for nm, st in ea.state.items():
            if "rec" in st:
                sb = eb.state[nm]
                dr = max(dr, float((st["rec"][:, 0] - sb["rec"][:, 0]).abs().max()))
                dc = max(dc, float((st["conv"][:, :, :st["_K"]].float() - sb["conv"][:, :, :sb["_K"]].float()).abs().max()))
        ns = {st["n"] for st in eb.state.values() if "kk" in st}
        out[k] = {"rewound": ok, "rec_vs_keep_pass": er, "conv_vs_keep_pass": ec2, "rec_maxdiff": dr, "conv_maxdiff": dc, "kv_n": sorted(ns), "want_n": p0 + k + 1,
                  "next_logit_maxdiff": float((la2.reshape(-1)[-la2.shape[-1]:] - lb2.reshape(-1)[-lb2.shape[-1]:]).abs().max()),
                  "next_argmax_same": int(la2.reshape(-1, la2.shape[-1])[-1].argmax()) == int(lb2.reshape(-1, lb2.shape[-1])[-1].argmax()),
                  "verify_row_argmax": lv.reshape(rows, -1).argmax(-1).tolist()}
        print("SELFCHECK keep", k, out[k], flush=True)
        del ea, eb; gc.collect(); torch.cuda.empty_cache()
    return out


if "self" in PARTS:
    res["selfcheck"] = selfcheck(); dump()

# ---- 2. + 3. short ctx
exp = new_ex()
pd = PlainDecode(exp, graph=True)
exs, gs = new_spec()
warm = M.chat_ids([{"role": "user", "content": "Hello there, how are you today?"}], False)
SHORT_NEED = max(len(M.chat_ids([{"role": "user", "content": q}], False)) for q in PROMPTS) + N + D + 2


def prep(dec, ex, need):
    """warm (lazy inits + captures), size the KV for the whole run, warm again: every graph is captured at the final capacity before any timing"""
    from kyojin_core.backends.cuda.graph_decode import reserve
    w = (lambda: dec.warmup(warm)) if isinstance(dec, GraphSpec) else (lambda: dec.generate(warm, 12))
    w(); reserve(ex, need)
    if hasattr(getattr(dec, "dr", None), "reserve"):
        dec.dr.reserve(need + 8)
    return w()


prep(pd, exp, SHORT_NEED)
res["replay_cost_ms"] = {r: 1000 * c for r, c in prep(gs, exs, SHORT_NEED).items()}
print("REPLAY ms per rows", res["replay_cost_ms"], flush=True); dump()
rows = []
for qi, q in enumerate(PROMPTS if "short" in PARTS else []):
    ids = M.chat_ids([{"role": "user", "content": q}], False)
    t = pd.t_decode; x = pd.generate(ids, N, EOS); tp = pd.t_decode - t
    a0, d0, r0, v0, t = gs.acc, gs.drafted, gs.rounds, gs.vrounds, gs.t_decode
    y = gs.generate(ids, N, EOS); ts = gs.t_decode - t
    r = {"prompt": qi, "repetitive": qi in REPETITIVE, "n_plain": len(x), "n_spec": len(y), "same": x == y, "first_diff": first_diff(x, y),
         "plain_tps": (len(x) - 1) / tp, "spec_tps": (len(y) - 1) / ts, "t_plain": tp, "t_spec": ts, "accepted": gs.acc - a0, "drafted": gs.drafted - d0,
         "rounds": gs.rounds - r0, "verify_rounds": gs.vrounds - v0}
    if not r["same"]:
        r["quality"] = quality(exp, ids, y)
    rows.append(r); print("SHORT", r, flush=True)
    res.setdefault("short", {})["prompts"] = rows; dump()


def agg(rs):
    tp = sum(r["t_plain"] for r in rs); ts = sum(r["t_spec"] for r in rs); n = sum(r["n_plain"] - 1 for r in rs); ns = sum(r["n_spec"] - 1 for r in rs)
    return {"plain_tps": n / tp, "spec_tps": ns / ts, "speedup": (ns / ts) / (n / tp), "identical": sum(r["same"] for r in rs), "of": len(rs),
            "accept_rate": sum(r["accepted"] for r in rs) / max(1, sum(r["drafted"] for r in rs)),
            "tok_per_verify": (sum(r["accepted"] for r in rs) + sum(r["verify_rounds"] for r in rs)) / max(1, sum(r["verify_rounds"] for r in rs))}


if rows:
    res["short"]["all"] = agg(rows); res["short"]["normal"] = agg([r for r in rows if not r["repetitive"]]); res["short"]["repetitive"] = agg([r for r in rows if r["repetitive"]])
    res["short"]["spec_stats"] = gs.stats()
    print("RESULT short all", res["short"]["all"], "\nRESULT short normal", res["short"]["normal"], "\nRESULT short repetitive", res["short"]["repetitive"], flush=True); dump()
del pd, gs, exp, exs; gc.collect(); torch.cuda.empty_cache()

# ---- 4. long ctx: one executor at a time (VRAM)
if CTXL:
    SENT = "The quick brown fox jumps over the lazy dog near the river bank. "
    chat = lambda c: M.chat_ids([{"role": "user", "content": c}], False)
    per = (len(chat(SENT * 200)) - len(chat(""))) / 200
    reps = int((CTXL - 64) / per)
    cases = {"filler": chat("Summarise the following text. " + SENT * reps),                       # qwen_ctx_bench text, as a well-formed chat prompt
             "filler+question": chat(SENT * reps + "\n\nIgnore the text above. " + PROMPTS[1])}
    res["long"] = {}
    for name, ids in cases.items():
        r = {"ctx": len(ids)}
        for mode in ("plain", "spec"):
            if mode == "plain":
                ex = new_ex(); dec = PlainDecode(ex, graph=True)
            else:
                ex, dec = new_spec()
            prep(dec, ex, len(ids) + N + D + 2)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = dec.t_decode
            y = dec.generate(ids, N, EOS)
            r[mode] = y; r[mode + "_tps"] = (len(y) - 1) / (dec.t_decode - t0)
            r[mode + "_peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20; r[mode + "_reserved_mib"] = torch.cuda.max_memory_reserved() / 2 ** 20
            if mode == "spec" and y != r["plain"]:
                r["quality"] = quality(ex, ids, y)
            if mode == "spec":
                r.update({"accepted": dec.acc, "drafted": dec.drafted, "verify_rounds": dec.vrounds,
                          "tok_per_verify": (dec.acc + dec.vrounds) / max(1, dec.vrounds), "accept_rate": dec.acc / max(1, dec.drafted)})
            del dec, ex; gc.collect(); torch.cuda.empty_cache()
        r["same"] = r["plain"] == r["spec"]; r["first_diff"] = first_diff(r["plain"], r["spec"]); r["speedup"] = r["spec_tps"] / r["plain_tps"]
        print("LONG", name, {k: v for k, v in r.items() if k not in ("plain", "spec")}, flush=True)
        res["long"][name] = r; dump()
print("DONE", flush=True)
