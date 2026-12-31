"""Parity + microbench of the ERNIE fast ops vs TorchRef. Usage: python bench_ernie_fastops.py OUT.json [KYOLANE_TREE_FOR_DS_EXT]"""
import json
import statistics
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backends.torch_fastops import TorchFastOps
from kyojin_core.backends import fastops_triton as K

dev = "cuda"
torch.manual_seed(0)


class Fast(TorchFastOps, TorchRef):
    pass


REF, FAST = TorchRef(dev), Fast(dev)
HC, D, ITERS = 4, 4096, 20
res = []


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def bench(fn, n=30):
    for _ in range(4):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def row(op, shape, err, ref_ms, fast_ms, note=""):
    r = dict(op=op, shape=shape, rel_err=err, ref_ms=round(ref_ms, 4), fast_ms=round(fast_ms, 4), speedup=round(ref_ms / fast_ms, 2) if fast_ms else None, note=note)
    res.append(r)
    print(json.dumps(r), flush=True)


def case(op, shape, ref_f, fast_f, cmp, note="", n=30):
    a, b = ref_f(), fast_f()
    row(op, shape, cmp(a, b), bench(ref_f, n), bench(fast_f, n), note)


def cmp_t(a, b):
    if isinstance(a, tuple):
        return max(rel(x, y) for x, y in zip(a, b))
    return rel(a, b)


for T in (1, 2048):
    tag = f"T={T}"
    # ---- hc_gates (ERNIE: outside_sqrt, magnitude 2, 20 sinkhorn iters) + inside mode
    fn = torch.randn(2 * HC + HC * HC, HC * D, device=dev) * 0.01
    base, scale = torch.randn(2 * HC + HC * HC, device=dev) * 0.1, torch.tensor([0.5, 0.5, 0.5], device=dev)
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn(T, HC, D, device=dev).to(dt)
        for mode in ("outside_sqrt", "inside"):
            kw = dict(hc=HC, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=ITERS, fn=fn, base=base, scale=scale, eps_mode=mode)
            case("hc_gates", f"{tag} {str(dt)[6:]} {mode}", lambda: REF.hc_gates(x, **kw), lambda: FAST.hc_gates(x, **kw), cmp_t)
        pre = torch.sigmoid(torch.randn(T, HC, device=dev))
        case("hc_collapse", f"{tag} {str(dt)[6:]}", lambda: REF.hc_collapse(x, pre, hc=HC), lambda: FAST.hc_collapse(x, pre, hc=HC), cmp_t)
        post, comb, f = torch.rand(T, HC, device=dev) * 2, torch.rand(T, HC, HC, device=dev), torch.randn(T, D, device=dev).to(dt)
        case("hc_residual", f"{tag} {str(dt)[6:]}", lambda: REF.hc_residual(x, post, f, comb), lambda: FAST.hc_residual(x, post, f, comb), cmp_t)
    # ---- router: 2 routers x 512 experts, top-10, sigmoid-sum + bias, per-expert scale
    xr = torch.randn(T, D, device=dev).bfloat16()
    router = (torch.randn(1024, D, device=dev) * 0.05).bfloat16()
    bias, sc = torch.randn(512, device=dev) * 0.1, torch.rand(512, device=dev) + 0.5
    rk = dict(top_k=10, score="sigmoid", norm=True, scale=sc, router=router, bias=bias, n_routers=2)
    sa, wa = REF.moe_route(xr, **rk)
    sb, wb = FAST.moe_route(xr, **rk)
    same = float((sa == sb).all(-1).float().mean())
    row("moe_route", f"{tag} 2x512 top10", rel(wa, wb), bench(lambda: REF.moe_route(xr, **rk)), bench(lambda: FAST.moe_route(xr, **rk)), f"rows with identical ids {same:.4f}; set-equal {float((sa.sort(-1).values == sb.sort(-1).values).all(-1).float().mean()):.4f}")
    # ---- SiTU: dense shared MLP (14336) and expert glue (T*10 rows x 2048), beta 4 / lb 25
    for nm, rows_, I in (("dense14336", T, 14336), ("expert2048", T * 10, 2048)):
        for dt in (torch.float32, torch.bfloat16):
            g, u = (torch.randn(rows_, I, device=dev) * 3).to(dt), (torch.randn(rows_, I, device=dev) * 30).to(dt)
            from kyojin_core.backends.torch_ref import _situ
            case("situ", f"{tag} {nm} {str(dt)[6:]}", lambda: _situ(g, u, 4.0, 25.0), lambda: K.situ(g, u, 4.0, 25.0), cmp_t)
    # ---- latent MoE glue (latent norm + out proj), experts stubbed
    routed = torch.randn(T, 2048, device=dev).bfloat16()
    lin, lout, lnw = (torch.randn(2048, D, device=dev) * 0.02).bfloat16(), (torch.randn(D, 2048, device=dev) * 0.02).bfloat16(), torch.rand(2048, device=dev).bfloat16()
    xl = torch.randn(T, D, device=dev).bfloat16()
    sel = torch.zeros(T, 10, dtype=torch.long, device=dev)
    wl = torch.ones(T, 10, device=dev)
    RS = type("RS", (TorchRef,), {"moe_experts": lambda self, *a, **k: routed})(dev)
    FS = type("FS", (TorchFastOps, RS.__class__), {})(dev)
    lk = dict(act="situ", n_expert=512, latent_in=lin, latent_out=lout, down=None, latent_norm=lnw, latent_eps=1e-6)
    case("moe_latent_glue", f"{tag} 4096->2048->4096 bf16", lambda: RS.moe_latent(xl, sel, wl, **lk), lambda: FS.moe_latent(xl, sel, wl, **lk), cmp_t)
    # ---- multimax
    V = 201216
    rg, ts_ = torch.tensor([-2.0, 2.5, -4.0, 5.0], device=dev), torch.tensor([0.3, -0.2, 0.05, 0.1], device=dev)
    for dt in (torch.bfloat16,):
        lg = (torch.randn(T, V, device=dev) * 4).to(dt)
        case("logit_multimax", f"{tag} V={V} {str(dt)[6:]} fp32-out", lambda: REF.logit_multimax(lg, ranges=rg, ts=ts_, fp32=True), lambda: FAST.logit_multimax(lg, ranges=rg, ts=ts_, fp32=True), cmp_t, n=10)
    del lg
    torch.cuda.empty_cache()

# ---- DS4.1 ext hc_mix (inside-eps, fp32 streams, hc 4) as the reference kernel
try:
    sys.path.insert(0, sys.argv[2])
    from exllamav3.ext import exllamav3_ext as ext
    for T in (1, 2048):
        x = torch.randn(T, HC, D, device=dev)
        fn = torch.randn(24, HC * D, device=dev) * 0.01
        fnh = fn.half() if T <= 32 else fn
        base, scale = torch.randn(24, device=dev) * 0.1, torch.tensor([0.5, 0.5, 0.5], device=dev)
        nch = ext.hc_mix_num_chunks(T, HC * D)
        part = torch.empty(T, nch, 25, device=dev)
        post, comb, col = torch.empty(T, HC, device=dev), torch.empty(T, HC, HC, device=dev), torch.empty(T, D, dtype=torch.half, device=dev)
        run = lambda: ext.hc_mix(x, fnh, base, scale, 1e-6, 1e-6, ITERS, part, post, comb, col)
        run()
        kw = dict(hc=HC, eps=1e-6, hc_eps=1e-6, magnitude=2.0, iters=ITERS, fn=fn, base=base, scale=scale, eps_mode="inside")
        pre, p2, c2 = K.hc_gates(x, **kw)
        colr = K.hc_collapse(x, pre)
        e = max(rel(post, p2), rel(comb, c2), rel(col, colr))
        row("hc_gates+collapse DS4.1-ext(inside,fp16 fn at T<=32)", f"T={T}", e, bench(run), bench(lambda: K.hc_collapse(x, K.hc_gates(x, **kw)[0])), "ref_ms = DS4.1 ext hc_mix, fast_ms = triton gates+collapse")
except Exception as ex:  # noqa
    print("DS ext compare skipped:", repr(ex)[:300])
    res.append(dict(op="ds41_ext_compare", note="skipped: " + repr(ex)[:300]))

json.dump(dict(rows=res, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, hip=bool(torch.version.hip)), open(sys.argv[1], "w"), indent=1)
print("DONE")
