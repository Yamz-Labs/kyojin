"""Core spec decode: where one speculative round goes (draft + verify graph + rewind + head feed), the same table as the 1.x EXL3_TORCH_PROF.

One pack load, the server's own decoder (SessionPool.decoder), warm-up as the server does, then one greedy request on a fixed prompt; rounds
SKIP .. SKIP+STEPS run under the torch profiler: wall ms per round, kernel-sum ms per round (GPU busy), launches per round, the kernel table
(ms per round per kernel name), host sync sites per round (.item / .tolist / .cpu / .numpy), the verify row-count histogram, and the synced
wall ms of each phase over the whole request (a second request, profiler off).

  spec_round_prof.py PACK OUT.txt [--depth-tokens 1024] [--new 160] [--skip 20] [--steps 10]
Arms: env A/B via SRP_ARMS='name=K=V+K2=V2;name2=...' (each arm = a fresh session, same prompt; empty arm = defaults).
"""
import argparse, collections, json, os, sys, time, traceback

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if os.environ.get("SRP_GRAPH_CHECK"):
    import atexit
    from kyojin_core.spec.heads import paired_mtp as _gmm
    from kyojin_core.spec.state_iface import restore_states as _rs, snapshot_states as _ss
    _orig_prop, _gc = _gmm.MtpDrafter.propose, {"n": 0, "same": 0, "diff": [], "none": 0}

    def _chk(self, k):
        if not self._graph_ok() or not self.pend:
            return _orig_prop(self, k)
        mv, pend, ids, st = self.mv, list(self.pend), len(self.ids), _ss(self.ex.state)
        okf = self._graph_ok; self._graph_ok = lambda: False
        try:
            out_e = _orig_prop(self, k)
        finally:
            self._graph_ok = okf
        self.mv, self.pend = mv, pend
        _rs(self.ex.state, st)
        out_g = _orig_prop(self, k)
        _gc["n"] += 1
        if out_e == out_g:
            _gc["same"] += 1
        elif len(_gc["diff"]) < 6:
            _gc["diff"].append((out_e, out_g))
        return out_g
    _gmm.MtpDrafter.propose = _chk
    atexit.register(lambda: print("GRAPH-CHECK", _gc, flush=True))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def corpus():
    import glob
    if os.environ.get("SRP_CODE") == "1":                                  # real code prompt: repo python sources, request = rewrite them (copy-heavy output)
        t = "\n\n".join(open(f, errors="replace").read() for f in sorted(glob.glob(os.path.join(ROOT, "kyojin_core", "spec", "*.py")) + glob.glob(os.path.join(ROOT, "kyojin_core", "backends", "*.py"))))
        return (t + "\n\n") * (200000 // max(len(t), 1) + 1)
    fs = [os.path.join(ROOT, "README.md")] + sorted(glob.glob(os.path.join(ROOT, "docs", "**", "*.md"), recursive=True))
    t = "\n\n".join(open(f, errors="replace").read() for f in fs if os.path.isfile(f))
    return (t + "\n\n") * (200000 // max(len(t), 1) + 1)


def table(prof, k):
    g = collections.defaultdict(lambda: [0, 0.0])
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            g[e.name[:110]][0] += 1; g[e.name[:110]][1] += e.device_time
    busy = sum(v[1] for v in g.values())
    rows = sorted(g.items(), key=lambda kv: -kv[1][1])
    return busy / k / 1000, sum(v[0] for v in g.values()) / k, [(t / k / 1000, c / k, n) for n, (c, t) in rows[:45]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--depth-tokens", type=int, default=1024); ap.add_argument("--new", type=int, default=160)
    ap.add_argument("--skip", type=int, default=20); ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--depths", default=""); ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.chat import registry
    from kyojin_core.spec import graph_spec as GSM
    from kyojin_core.spec import batch_runner as BR
    import subprocess
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "nogit"
    out = open(a.out, "w")

    def say(s):
        print(s, flush=True); out.write(s + "\n"); out.flush()
    say(f"tree {ROOT} sha {sha}")
    pk = load_pack(a.pack, "cuda", None)
    from kyojin_core.server import alloc
    say(f"allocator {alloc.apply_default(model=a.pack, loaded=True)}")    # as the server after the load: without it the drafter stays eager on Strix
    fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=getattr(pk, "tok_dir", None) or a.pack)   # = the server (GGUF + KYOJIN_TOKENIZER_DIR)
    enc = lambda s: pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)
    text, q, d = corpus(), ("\n\nRewrite the first function above with full type hints and a docstring, keep the body." if os.environ.get("SRP_CODE") == "1" else "\n\nWrite a 300-word story about a lighthouse."), a.depth_tokens
    n = d * 4; ids = enc(text[:n] + q)
    while abs(len(ids) - d) > 64 and n > 100:
        n = int(n * d / len(ids)); ids = enc(text[:n] + q)
    if os.environ.get("SRP_PROMPT"):                                      # a free-form request instead of the repo corpus
        ids = enc(os.environ["SRP_PROMPT"])
    warm = enc("Say hello.")
    arms = {}
    for part in (os.environ.get("SRP_ARMS") or "default=").split(";"):
        nm, _, env = part.partition("=")
        arms[nm] = dict(kv.split("=", 1) for kv in env.split("+") if "=" in kv)
    keys = sorted({k for e in arms.values() for k in e})
    ref = None
    REF = {}
    for arm, env in arms.items():
        for k in keys:
            os.environ.pop(k, None)
        os.environ.update(env)
        pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=max([8192] + [int(x) + 4096 for x in a.depths.split(",") if x]), max_sessions=1)
        if getattr(pk, "spec_head", None) is not None:
            pool.spec_head = pk.spec_head                                  # = BatchGraphEngine.from_pack (the pack's bound drafter)
        sid = pool.open(); gs = pool.decoder(sid)
        if hasattr(gs, "warmup"):
            gs.warmup(warm, extra=2048)
        pool.stream(sid, warm, 8)
        say(f"== arm {arm} env {env} prompt {len(ids)} tok depth {getattr(gs, 'depth', None)} graph {getattr(gs, 'graph', None)}")
        st = {"n": 0, "prof": None, "rows": collections.Counter(), "sites": collections.Counter()}
        inner = GSM.GraphSpec._pass
        orig = {nm: getattr(torch.Tensor, nm) for nm in ("item", "tolist", "cpu", "numpy")}

        def mk(nm, f):
            def w(t, *x, **kw):
                fr = traceback.extract_stack(limit=7)[:-1][::-1]                      # the sync site, then the callers that led to it (an eager head / trunk pass shows which)
                st["sites"][f"{nm} " + " < ".join(f"{os.path.basename(f.filename)}:{f.lineno}" for f in fr[:6])] += 1
                return f(t, *x, **kw)
            return w

        def ppass(self, toks, p0, **kw):
            st["n"] += 1
            if st["n"] == a.skip + 1:
                from torch.profiler import profile, ProfilerActivity
                torch.cuda.synchronize()
                st["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]); st["prof"].__enter__(); st["t0"] = time.perf_counter()
                for nm, f in orig.items():
                    setattr(torch.Tensor, nm, mk(nm, f))
            if st["n"] == a.skip + a.steps + 1 and st["prof"] is not None:
                torch.cuda.synchronize(); st["wall"] = time.perf_counter() - st["t0"]
                for nm, f in orig.items():
                    setattr(torch.Tensor, nm, f)
                st["prof"].__exit__(None, None, None); st["done"] = st["prof"]; st["prof"] = None
            if st["prof"] is not None:
                st["rows"][len(toks)] += 1
            return inner(self, toks, p0, **kw)
        GSM.GraphSpec._pass = ppass
        toks = []
        try:
            pool.stream(sid, ids, a.new + 1, emit=lambda tt: toks.extend(int(t) for t in tt) or len(toks) >= a.new, reserve_ahead=2048)
        finally:
            GSM.GraphSpec._pass = inner
            for nm, f in orig.items():
                setattr(torch.Tensor, nm, f)
        if "done" in st:
            k = a.steps
            busy, launches, rows = table(st["done"], k)
            say(f"rounds={k} wall {st['wall'] / k * 1e3:.2f} ms/round, kernel-sum {busy:.2f} ms/round, launches/round {launches:.0f}, rows {dict(st['rows'])}")
            for t, c, nm in rows:
                say(f"{t:8.3f} ms {c:7.1f}/round  {nm}")
            say("sync sites per round:")
            for s, c in st["sites"].most_common(12):
                say(f"  {c / k:6.1f}  {s}")
        # phases (synced wall, profiler off), second request
        PH = {}

        def timer(name, fn, key=None):
            def w(*x, **kw):
                torch.cuda.synchronize(); t = time.perf_counter()
                r = fn(*x, **kw)
                torch.cuda.synchronize()
                kk = name if key is None else f"{name}{key(*x, **kw)}"
                c = PH.setdefault(kk, [0.0, 0]); c[0] += (time.perf_counter() - t) * 1e3; c[1] += 1
                return r
            return w
        saved = {nm: getattr(GSM.GraphSpec, nm) for nm in ("_pass",)}
        rnd = {nm: getattr(BR, nm) for nm in ("rewind_rows",)} | {"snapshot_states": BR.SI.snapshot_states}
        GSM.GraphSpec._pass = timer("pass_rows", saved["_pass"], key=lambda self, toks, p0, **kw: len(toks))
        BR.rewind_rows = timer("rewind", rnd["rewind_rows"]); BR.SI.snapshot_states = timer("snap", rnd["snapshot_states"])
        dsv = {}
        if hasattr(gs, "dr"):
            for nm in ("propose", "propose_conf", "extend_conf", "feed"):
                if hasattr(gs.dr, nm):
                    dsv[nm] = getattr(gs.dr, nm); setattr(gs.dr, nm, timer(nm, dsv[nm]))
        t2 = []
        try:
            pool.stream(sid, ids, a.new + 1, emit=lambda tt: t2.extend(int(t) for t in tt) or len(t2) >= a.new, reserve_ahead=2048)
        finally:
            for nm, f in saved.items():
                setattr(GSM.GraphSpec, nm, f)
            BR.rewind_rows, BR.SI.snapshot_states = rnd["rewind_rows"], rnd["snapshot_states"]
            for nm, f in dsv.items():
                setattr(gs.dr, nm, f)
        say("phases (synced): " + json.dumps({kk: [round(v[0] / v[1], 3), v[1]] for kk, v in sorted(PH.items())}))
        # plain timing, third request (no wrappers)
        stamps, t3 = [], []

        def em(tt):
            for t in tt:
                stamps.append(time.perf_counter()); t3.append(int(t))
            return len(t3) >= a.new
        pool.stream(sid, ids, a.new + 1, emit=em, reserve_ahead=2048)
        dec = (len(stamps) - 5) / (stamps[-1] - stamps[4]) if len(stamps) > 8 else None
        sst = pool.sess[sid].get("spec_stats") or {}
        ref = ref or t3
        try:
            from kyojin_core.spec.heads import paired_mtp as _gm
            from kyojin_core.backends import caps as _caps, plan_verdict as _pv
            _dr, _be = gs.dr, gs.dr.ex.be
            say("graph diag: enabled %s accel %s on_accel %s verdict %s env_ok %s multi_ok %s head_cap_ok %s" % (True, _caps.current().accel, _caps.on_accel(_dr.dev),
                _pv.verdict(_be, _dr.ex.g), getattr(_be, "_capture_env_ok", lambda: None)(), getattr(_be, "_graph_multi_ok", None), _gm.head_capture_ok(_dr.ex)))
        except Exception as _e:
            say(f"graph diag failed: {_e!r}")
        say(f"decode {dec:.2f} tok/s  stats {sst}  same_as_first_arm {t3 == ref}  same_as_profiled_run {t3 == toks[:len(t3)]} drafter {getattr(gs.dr, 'stats', None)}")
        say(f"text {pk.tokenizer.decode(t3)[:600]!r}")
        for dd in [int(x) for x in a.depths.split(",") if x]:            # timed greedy requests at more depths (no wrappers): tok/s, acceptance, text vs the first arm
            nn = dd * 4; ii = enc(text[:nn] + q)
            while abs(len(ii) - dd) > 64 and nn > 100:
                nn = int(nn * dd / len(ii)); ii = enc(text[:nn] + q)
            for rep in range(a.reps):
                stamps, tt = [], []

                def em2(x):
                    for t in x:
                        stamps.append(time.perf_counter()); tt.append(int(t))
                    return len(tt) >= a.new
                pool.stream(sid, ii, a.new + 1, emit=em2, reserve_ahead=2048)
                dec = (len(stamps) - 5) / (stamps[-1] - stamps[4]) if len(stamps) > 8 else None
                sst = pool.sess[sid].get("spec_stats") or {}
                rk = (dd, rep)
                REF.setdefault(rk, tt)
                fd = next((j for j, (x, y) in enumerate(zip(tt, REF[rk])) if x != y), None)
                say(f"depth {len(ii)} rep {rep} decode {dec:.2f} tok/s acc {sst.get('accepted')}/{sst.get('drafted')} rounds {sst.get('verify_rounds')} first_diff_vs_first_arm {fd}")
        pool.close(sid) if hasattr(pool, "close") else None
        del gs, pool
        torch.cuda.empty_cache()
    out.close()


if __name__ == "__main__":
    main()
