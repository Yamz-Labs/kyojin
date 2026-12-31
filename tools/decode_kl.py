"""Decode-path KL gate of an env knob (served CUDA-graph decode, 1 user, teacher forced): one process per arm dumps the next-token
log-probs of N decode steps fed the same ids; `cmp` reports KL(off||on) mean / max and top-1 agreement.
A knob read at capture time cannot be toggled inside one process (the graph freezes it), hence one load per arm.
usage: python tools/decode_kl.py dump PACK OUT.pt [--n 64] [--prompts 3] [--pf 200]      (set the knob in the environment; --pf = prefill rows)
       python tools/decode_kl.py cmp OFF.pt ON.pt [--kl 1e-3] [--top1 0.99]"""
import argparse, os, random, sys
sys.path.insert(0, os.environ.get("BD_SRC") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("dump", "cmp"))
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--prompts", type=int, default=3)
ap.add_argument("--pf", type=int, default=200)
ap.add_argument("--kl", type=float, default=1e-3)
ap.add_argument("--top1", type=float, default=0.99)
a = ap.parse_args()
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number code function".split()

if a.mode == "dump":
    if os.environ.get("DKL_EXACT_RMS") == "1":                     # reference arm: the fused rmsnorms (rmsw2 / add_rmsw2) in fp64
        from kyojin_core.backends.cuda import glue_triton as GT

        def _rmsw2(x, w, eps):
            xd = x.double()
            y = (xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + eps) * w.double()).float()
            return y, y.half()

        def _add_rmsw2(a_, b_, w, eps):
            r = a_ + b_
            return (r,) + _rmsw2(r, w, eps)
        GT.rmsw2, GT.add_rmsw2 = _rmsw2, _add_rmsw2
    if os.environ.get("DKL_EXACT_MIX") == "1":                     # reference arm: the decode depth_mix (+ norm epilogue) in fp64
        from kyojin_core.backends.rocm.kernels import glue_depth_mix as MX
        _orig = MX._launch_direct

        def _launch64(blks, cur, qry, out, nw, eps, eps_n, decode=False):
            if not decode:
                return _orig(blks, cur, qry, out, nw, eps, eps_n, decode)
            s = torch.stack([x.double() for x in list(blks) + [cur]], 0)
            s = s * torch.rsqrt(s.square().mean(-1, keepdim=True) + eps)
            o = torch.einsum("qts,std->qtd", torch.softmax(torch.einsum("qd,std->qts", qry.double(), s) / s.shape[-1] ** 0.5, -1), s)
            if nw is not None:
                o = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + eps_n) * nw.double().view(-1, 1, s.shape[-1])
            out.copy_(o)
            return out
        MX._launch_direct = _launch64
    if os.environ.get("DKL_EXACT_LIN") == "1":                     # reference arm: small linears with an fp64 sum (same input / output roundings)
        from kyojin_core.backends.cuda import glue_small as GS
        _ok = GS.small_linear_ok
        GS.small_linear_ok = lambda x, w: _ok(x, w)
        GS.small_linear = lambda x, w: (x.to(w.dtype).double() @ w.double().T).to(w.dtype).float()
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from kyojin_core.server.graph_engine import load_pack
    pk = load_pack(a.a, "cuda", None)
    eng = BatchGraphEngine.from_pack(pk, max(4096, a.pf + a.n + 64), slots=1)
    pool = eng.pool
    pool.close(eng.sid)
    out = []
    for i in range(a.prompts):
        rng = random.Random(i)
        ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(2 * (a.pf + a.n))))[: a.pf + a.n]
        sid = pool.open()
        try:
            pool.prefill(sid, ids[:a.pf])
            rows = []
            for j in range(a.n):                                    # step j consumes ids[pf - 1 + j] and predicts position pf + j
                lg = pool.decode_batch({sid: ids[a.pf - 1 + j]})[sid]
                rows.append(torch.log_softmax(lg.float().reshape(-1), -1).cpu())
            out.append(torch.stack(rows))
        finally:
            pool.close(sid)
    torch.save(out, a.b)
    print("DUMP", a.b, [tuple(o.shape) for o in out])
else:
    A, B = torch.load(a.a), torch.load(a.b)
    kls, agree, tot = [], 0, 0
    for p, q in zip(A, B):
        kls.append((p.exp() * (p - q)).sum(-1))
        agree += int((p.argmax(-1) == q.argmax(-1)).sum())
        tot += p.shape[0]
    k = torch.cat(kls)
    ok = float(k.mean()) <= a.kl and agree / tot >= a.top1
    print("DECODE_KL %s: KL(off||on) mean %.2e max %.2e  top1 agree %d/%d (%.4f)" % ("PASS" if ok else "FAIL", float(k.mean()), float(k.max()), agree, tot, agree / tot))
    sys.exit(0 if ok else 2)
