"""In-process A/B of a KV-store config on the served decoder (one pack load, arms in turn): for each arm a fresh SessionPool session (the
server's own spec / graph decoder, warm-up as the server does), greedy requests at each depth -> prefill tok/s, decode tok/s (emit times,
first 4 tokens dropped), draft acceptance; then a teacher-forced pass (prompt prefill + the reference arm's greedy tokens fed in R-row
chunks through the decode / verify kernels) -> per-position log-probs, KL(ref || arm) and top-1 agreement against the first arm.

  kvbits_ab.py PACK OUT.json [--arms 'fp16=;q44=KYOJIN_KV_BITS=4,4'] [--order ABBA] [--depths 1024,5120,32768] [--new 128] [--tf 64] [--rows 4]

Arm env: "K=V+K2=V2" (empty = the defaults). Every env var named by any arm is cleared before an arm applies its own.
"""
import argparse, gc, json, os, sys, time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def corpus():
    import glob
    fs = [os.path.join(ROOT, "README.md")] + sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True))
    t = "\n\n".join(open(f, errors="replace").read() for f in fs if os.path.isfile(f))
    return (t + "\n\n") * (600000 // max(len(t), 1) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--arms", default="fp16=;q44=KYOJIN_KV_BITS=4,4"); ap.add_argument("--order", default="ABBA")
    ap.add_argument("--depths", default="1024,5120,32768"); ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--tf", type=int, default=64); ap.add_argument("--rows", type=int, default=4); ap.add_argument("--ctx", type=int, default=65536); ap.add_argument("--phases", action="store_true")
    a = ap.parse_args()
    arms = {}
    for part in a.arms.split(";"):
        name, _, env = part.partition("=")
        arms[name] = dict(kv.split("=", 1) for kv in env.split("+") if "=" in kv)
    names = list(arms)
    keys = sorted({k for e in arms.values() for k in e})
    order = [names[ord(c) - 65] for c in a.order]                    # A = first arm, B = second, C = third ...
    depths = [int(x) for x in a.depths.split(",")]

    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.graph.exec import Executor
    from kyojin_core.chat import registry
    import subprocess
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "nogit"
    print(f"tree {ROOT} sha {sha}", flush=True)
    t0 = time.time()
    pk = load_pack(a.pack, "cuda", None)
    fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=a.pack)
    print(f"load {time.time() - t0:.1f}s", flush=True)
    text = corpus()
    enc = lambda s: pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)
    q = "\n\nWrite a 300-word story about a lighthouse."
    prompts = {}
    for d in depths:
        n = d * 4
        ids = enc(text[:n] + q)
        while abs(len(ids) - d) > 64 and n > 100:
            n = int(n * d / len(ids)); ids = enc(text[:n] + q)
        prompts[d] = ids
    warm = enc("Say hello.")
    res = {"sha": sha, "tree": ROOT, "order": order, "arms": arms, "depths": {d: len(p) for d, p in prompts.items()}, "runs": []}
    ref_tokens, ref_lp = {}, {}
    PH, PROF = {}, []
    if a.phases:                                                      # synced wall ms per spec phase (equal overhead in every arm)
        from kyojin_core.spec import graph_spec as GSM

        def timer(name, fn, key=None):
            def w(*args, **kw):
                torch.cuda.synchronize(); t = time.perf_counter()
                r = fn(*args, **kw)
                torch.cuda.synchronize()
                k = name if key is None else f"{name}{key(*args, **kw)}"
                c = PH.setdefault(k, [0.0, 0, 0.0]); dt = (time.perf_counter() - t) * 1e3; c[0] += dt; c[1] += 1; c[2] = max(c[2], dt)
                return r
            return w
        GSM.GraphSpec._pass = timer("pass_rows", GSM.GraphSpec._pass, key=lambda self, toks, p0: len(toks))
        GSM.GraphSpec._rewind = timer("rewind", GSM.GraphSpec._rewind)
        GSM.GraphSpec._snap = timer("snap", GSM.GraphSpec._snap)

    for i, arm in enumerate(order):
        for k in keys:
            os.environ.pop(k, None)
        os.environ.update(arms[arm])
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        run = {"idx": i, "arm": arm, "cells": {}}
        pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=a.ctx, max_sessions=1)
        sid = pool.open()
        gs = pool.decoder(sid)
        if a.phases and hasattr(gs, "dr"):
            for nm in ("propose", "feed"):
                if hasattr(gs.dr, nm):
                    setattr(gs.dr, nm, timer(nm, getattr(gs.dr, nm)))
            if os.environ.get("AB_PROF_PROPOSE"):                     # torch profiler over draft calls 10 .. 14 of every request
                inner, cnt = gs.dr.propose, [0]

                def prof_propose(k, _inner=inner):
                    cnt[0] += 1
                    if not 10 <= cnt[0] < 15:
                        return _inner(k)
                    from torch.profiler import profile, ProfilerActivity
                    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                        r = _inner(k); torch.cuda.synchronize()
                    PROF.append(pr.key_averages().table(sort_by="cuda_time_total", row_limit=14, max_name_column_width=60))
                    return r
                gs.dr.propose = prof_propose
        if hasattr(gs, "warmup"):
            gs.warmup(warm, extra=2048)
        pool.stream(sid, warm, 8)
        for d, ids in prompts.items():
            stamps, toks = [], []
            PH.clear()
            if os.environ.get("AB_PROF_PROPOSE") and hasattr(gs, "dr"):
                PROF.clear(); cnt[0] = 0
            t1 = time.perf_counter()

            def emit(tt):
                for t in tt:
                    stamps.append(time.perf_counter()); toks.append(int(t))
                return len(toks) >= a.new
            pool.stream(sid, ids, a.new + 1, emit=emit, reserve_ahead=2048)
            st = pool.sess[sid].get("spec_stats") or {}
            ttft = stamps[0] - t1 if stamps else None
            dec = (len(stamps) - 5) / (stamps[-1] - stamps[4]) if len(stamps) > 8 else None
            run["cells"][d] = {"prefill_tps": len(ids) / ttft if ttft else None, "decode_tps": dec, "n": len(toks),
                               "acc": st.get("accepted"), "drafted": st.get("drafted"), "rounds": st.get("verify_rounds"), "spec": st.get("spec")}
            if PROF:
                print(f"PROPOSE PROFILE arm {arm} depth {d} (call 12)\n" + PROF[min(2, len(PROF) - 1)], flush=True)
            if PH:
                run["cells"][d]["phases_ms"] = {k: [round(v[0], 2), v[1], round(v[0] / v[1], 3), round(v[2], 2)] for k, v in sorted(PH.items())}      # total, calls, mean, max
                caps = {f"verify{r}": g.n_capture for r, g in getattr(gs, "_g", {}).items()}
                caps.update({f"draft{r}": g[0].n_capture for r, g in getattr(getattr(gs, "dr", None), "_g", {}).items()})
                run["cells"][d]["captures_total"] = caps
            if i == 0:
                ref_tokens[d] = toks
            run["cells"][d]["same_as_ref"] = toks == ref_tokens.get(d)
            run["cells"][d]["prefix_match"] = next((j for j, (x, y) in enumerate(zip(toks, ref_tokens.get(d, []))) if x != y), min(len(toks), len(ref_tokens.get(d, []))))
        run["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        pool.close(sid); del pool, gs; gc.collect(); torch.cuda.empty_cache()

        # teacher-forced: the reference tokens through R-row steps (decode / verify kernels), log-probs per position
        if a.tf and order.index(arm) == i:                                # once per arm (first time it runs)
            tf = {}
            for d, ids in prompts.items():
                ex = Executor(pk.graph, pk.backend, pk.weights, pk.new_state)
                rn = lambda t, p0, rows="last": ex.run(tokens=torch.as_tensor(t, dtype=torch.long, device="cuda"), pos=torch.arange(p0, p0 + len(t), device="cuda"), head_rows=rows)["logits"]
                lg = None
                for s0 in range(0, len(ids), 1024):
                    lg = rn(ids[s0:s0 + 1024], s0)
                lps = [F.log_softmax(lg.reshape(-1, lg.shape[-1])[-1:].float(), -1)]
                forced = ref_tokens[d][:a.tf]
                p = len(ids)
                for s0 in range(0, len(forced) - 1, a.rows):
                    ch = forced[s0:s0 + a.rows]
                    o = rn(ch, p, "all"); p += len(ch)
                    lps.append(F.log_softmax(o.reshape(-1, o.shape[-1]).float(), -1))
                lp = torch.cat(lps)[:len(forced)]
                if i == 0:
                    ref_lp[d] = lp
                else:
                    r = ref_lp[d][:lp.shape[0]]
                    kl = (r.exp() * (r - lp)).sum(-1)
                    tf[d] = {"kl_mean": float(kl.mean()), "kl_p99": float(kl.quantile(0.99)), "kl_max": float(kl.max()),
                             "top1_agree": float((r.argmax(-1) == lp.argmax(-1)).float().mean()), "n": int(lp.shape[0])}
                del ex; gc.collect(); torch.cuda.empty_cache()
            run["teacher_forced"] = tf
        res["runs"].append(run)
        print(json.dumps({"arm": arm, "idx": i, "peak_gib": round(run["peak_gib"], 2),
                          "cells": {d: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items()} for d, c in run["cells"].items()},
                          "tf": run.get("teacher_forced")}), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
