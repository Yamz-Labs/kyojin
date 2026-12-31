"""Verify-pass kernel table per row count (GraphSpec._pass at R rows, same graph/capture path as a spec round) and the per-kernel delta vs R=1.
usage: verify_rows_prof.py PACK OUT.txt [--rows 1,2,3,5] [--ctx 1024] [--reps 8]"""
import argparse, collections, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import spec_round_prof as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--rows", default="1,2,3,5"); ap.add_argument("--ctx", type=int, default=1024); ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.chat import registry
    out = open(a.out, "w")

    def say(s):
        print(s, flush=True); out.write(s + "\n"); out.flush()
    pk = load_pack(a.pack, "cuda", None)
    fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=getattr(pk, "tok_dir", None) or a.pack)
    enc = lambda s: pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)
    text, q, n = S.corpus(), "\n\nWrite a 300-word story about a lighthouse.", a.ctx * 4
    ids = enc(text[:n] + q)
    while abs(len(ids) - a.ctx) > 64 and n > 100:
        n = int(n * a.ctx / len(ids)); ids = enc(text[:n] + q)
    pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=8192, max_sessions=1)
    if getattr(pk, "spec_head", None) is not None:
        pool.spec_head = pk.spec_head
    sid = pool.open(); gs = pool.decoder(sid)
    if hasattr(gs, "warmup"):
        gs.warmup(enc("Say hello."), extra=2048)
    toks = []
    pool.stream(sid, ids, 6, emit=lambda tt: toks.extend(int(t) for t in tt) or len(toks) >= 4, reserve_ahead=2048)
    p0 = len(ids) + 2
    say(f"ctx {len(ids)} p0 {p0}")
    tabs = {}
    for R in [int(x) for x in a.rows.split(",")]:
        tk = [1000 + i for i in range(R)]
        for _ in range(3):
            gs._pass(tk, p0)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(a.reps):
            gs._pass(tk, p0)
        torch.cuda.synchronize(); wall = (time.perf_counter() - t) / a.reps * 1e3
        _g = gs._gd(R) if getattr(gs, "graph", False) else None
        if _g is not None and getattr(_g, "g", None) is not None:
            rp = getattr(_g.g, "replay", None)
            if rp is not None:
                torch.cuda.synchronize(); t = time.perf_counter()
                for _ in range(a.reps):
                    rp()
                torch.cuda.synchronize(); say(f"   R={R}: bare graph replay {(time.perf_counter() - t) / a.reps * 1e3:.1f} ms/pass (pass wall above minus this = host work around the replay)")
                t = time.perf_counter()
                for _ in range(a.reps):
                    gs._pass(tk, p0, argmax=False)
                hostret = (time.perf_counter() - t) / a.reps * 1e3
                import cProfile, pstats, io
                cp = cProfile.Profile(); cp.enable()
                for _ in range(a.reps):
                    gs._pass(tk, p0, argmax=False)
                cp.disable(); torch.cuda.synchronize()
                io_ = io.StringIO(); pstats.Stats(cp, stream=io_).sort_stats("tottime").print_stats(9)
                say(f"   R={R}: host cProfile (tottime, {a.reps} calls):")
                for ln in io_.getvalue().splitlines():
                    if ln.strip() and ("ncalls" in ln or "/" in ln or "{" in ln):
                        say("      " + ln.strip()[:150])
                torch.cuda.synchronize(); say(f"   R={R}: host return time of _pass (no sync) {hostret:.1f} ms")
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pf:
            for _ in range(a.reps):
                gs._pass(tk, p0)
            torch.cuda.synchronize()
        g = collections.defaultdict(lambda: [0, 0.0])
        for e in pf.events():
            if e.device_type == torch.autograd.DeviceType.CUDA:
                g[e.name[:100]][0] += 1; g[e.name[:100]][1] += e.device_time
        tabs[R] = {k: (v[0] / a.reps, v[1] / a.reps / 1000) for k, v in g.items()}
        _g = gs._gd(R) if getattr(gs, "graph", False) else None
        say(f"R={R}: captured {getattr(_g, 'g', None) is not None} graph {getattr(gs, 'graph', None)} multi_ok {getattr(gs.ex.be, 'capture_safe_multi', lambda: None)()} n_eager {getattr(_g, 'n_eager', None)} n_capture {getattr(_g, 'n_capture', None)} wall {wall:.1f} ms/pass, kernel-sum {sum(v[1] for v in tabs[R].values()):.1f} ms, launches {sum(v[0] for v in tabs[R].values()):.0f}")
    base = tabs.get(1)
    for R in tabs:
        if R == 1 or base is None:
            continue
        d = sorted(((tabs[R].get(k, (0, 0))[1] - base.get(k, (0, 0))[1], tabs[R].get(k, (0, 0))[0] - base.get(k, (0, 0))[0], k) for k in set(tabs[R]) | set(base)), reverse=True)
        say(f"-- R={R} minus R=1: kernels with the largest delta (ms/pass, launches/pass)")
        for dt, dc, k in d[:14]:
            say(f"{dt:+8.3f} ms {dc:+7.1f}  {k}")
    say("-- R=1 top kernels (ms/pass, launches)")
    for k, (c, t) in sorted(base.items(), key=lambda kv: -kv[1][1])[:10]:
        say(f"{t:8.3f} ms {c:6.1f}  {k}")


if __name__ == "__main__":
    main()
