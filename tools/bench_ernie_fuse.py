"""Parity + microbench of the fused small ERNIE decode nodes vs TorchRef, synthetic tensors at ERNIE shapes (no weights).
Usage: python bench_ernie_fuse.py OUT.json"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backends.torch_fuse import TorchFuse
from kyojin_core.backends import fuse_triton as K

dev = "cuda"
torch.manual_seed(0)


class Fast(TorchFuse, TorchRef):
    pass


Ref = TorchRef
REF, FAST = Ref(dev), Fast(dev)
res = []
D, H, HD, ROPE, G, R_O, HC, V = 4096, 64, 512, 64, 8, 1024, 4, 201216
YARN = dict(factor=16, orig=65536, beta_fast=32, beta_slow=1)


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def bench(fn, n=40):
    for _ in range(5):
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


def graph_ms(fn, n=20):
    """GPU time per call inside a CUDA graph (no Python / launch gaps); None when the op cannot be captured"""
    try:
        fn()
        torch.cuda.synchronize()
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                fn()
        g.replay()
        torch.cuda.synchronize()
        return bench(g.replay, 20) / n
    except Exception:
        torch.cuda.synchronize()
        return None


def case(node, shape, T, dt, rf, ff, truth=None):
    try:
        return _case(node, shape, T, dt, rf, ff, truth)
    except Exception as e:
        res.append(dict(node=node, shape=shape, T=T, error=repr(e)[:300]))
        print('CASE ERR', node, shape, repr(e)[:300], flush=True)


def _case(node, shape, T, dt, rf, ff, truth=None):
    a, b = rf(), ff()
    r = dict(node=node, shape=shape, T=T, dtype=str(dt).replace("torch.", ""), rel_err=rel(b, a), ref_ms=round(bench(rf), 4), fuse_ms=round(bench(ff), 4))
    if truth is not None:
        r["rel_err_vs_f32_truth"] = rel(b, truth())
        r["ref_rel_err_vs_f32_truth"] = rel(a, truth())
    r["speedup"] = round(r["ref_ms"] / r["fuse_ms"], 2)
    gr, gf = graph_ms(rf), graph_ms(ff)
    if gr and gf:
        r.update(ref_graph_ms=round(gr, 4), fuse_graph_ms=round(gf, 4))
    res.append(r)
    print(json.dumps(r), flush=True)


f8 = getattr(torch, "float8_e4m3fn", None)
for T in (1, 2048):
    pos = (torch.arange(T, device=dev) + 100000).long()
    for dt in (torch.float16, torch.float32) if T == 1 else (torch.float16,):
        x = lambda *s: torch.randn(*s, device=dev, dtype=dt)
        # ---- rmsnorm: the four per-layer sites
        for name, n, wn, split in (("input norm", D, D, None), ("q_a norm", 1024, 1024, None), ("kv norm", 512, 512, None), ("kv_a norm split", 576, 512, 512),
                                   ("per-head norm", H * HD, HD, None)):
            xx = x(T, n)
            w = (torch.rand(wn, device=dev) + 0.5).to(dt)
            case("rmsnorm", f"[{T},{n}] w{wn}" + (f" split {split}" if split else ""), T, dt,
                 lambda: REF.rmsnorm(xx, eps=1e-6, weight=w, split=split), lambda: FAST.rmsnorm(xx, eps=1e-6, weight=w, split=split),
                 lambda: REF.rmsnorm(xx.float(), eps=1e-6, weight=w.float(), split=split))
        # ---- rope_head_norm: q (64 heads, norm), kv (1 head), inverse on o (64 heads)
        for name, nh, norm, inv in (("q", H, True, False), ("kv", 1, False, False), ("inv", H, False, True)):
            xx = x(T, nh * HD)
            kw = dict(n_head=nh, head_dim=HD, rope_dim=ROPE, base=8e6, eps=1e-6, norm=norm, inverse=inv, yarn=YARN)
            case("rope_head_norm", f"{name} [{T},{nh}x{HD}] rope {ROPE} yarn pos~1e5", T, dt, lambda: REF.rope_head_norm(xx, pos, **kw),
                 lambda: FAST.rope_head_norm(xx, pos, **kw), lambda: REF.rope_head_norm(xx.float(), pos, **kw))
        # ---- vha_postmix
        U, Vv = (torch.randn(H, 16, device=dev) * 0.1).to(dt), (torch.randn(H, 16, device=dev) * 0.1).to(dt)
        oo = x(T, H * HD)
        case("vha_postmix", f"[{T},{H}x{HD}] rank 16", T, dt, lambda: REF.vha_postmix(oo, n_head=H, U=U, V=Vv), lambda: FAST.vha_postmix(oo, n_head=H, U=U, V=Vv),
             lambda: REF.vha_postmix(oo.float(), n_head=H, U=U.float(), V=Vv.float()))
        # ---- group_linear (o_a): fp8 weight as stored, plus the same in fp16
        xin = x(T, G * (H * HD // G))
        wf = torch.randn(G * R_O, H * HD // G, device=dev) * 0.05
        if f8 is not None:
            w8 = wf.to(f8)
            case("group_linear", f"[{T},{xin.shape[1]}] g{G} r{R_O} fp8 w", T, dt, lambda: REF.group_linear(xin, groups=G, weight=w8),
                 lambda: FAST.group_linear(xin, groups=G, weight=w8), lambda: REF.group_linear(xin.float(), groups=G, weight=w8.float()))
        w16 = wf.to(torch.float16)
        case("group_linear", f"[{T},{xin.shape[1]}] g{G} r{R_O} fp16 w", T, dt, lambda: REF.group_linear(xin, groups=G, weight=w16),
             lambda: FAST.group_linear(xin, groups=G, weight=w16), lambda: REF.group_linear(xin.float(), groups=G, weight=w16.float()))
        # ---- hyper_head
        xs = x(T, HC, D)
        fn, base, scale = (torch.randn(HC, HC * D, device=dev) * 0.01).to(dt), (torch.randn(HC, device=dev) * 0.1).to(dt), torch.tensor([0.5], device=dev, dtype=dt)
        nw = (torch.rand(D, device=dev) + 0.5).to(dt)
        kw = dict(hc=HC, eps=1e-6, hc_eps=1e-6, fn=fn, base=base, scale=scale, norm=nw, eps_mode="outside_sqrt")
        case("hyper_head", f"[{T},{HC},{D}]", T, dt, lambda: REF.hyper_head(xs, **kw), lambda: FAST.hyper_head(xs, **kw), lambda: REF.hyper_head(xs.float(), **{k: (v.float() if torch.is_tensor(v) else v) for k, v in kw.items()}))

# ---- lm_head path: epilogue (slice + fp32 + softcap) on [T, Vpad] logits, and the whole head on a synthetic EXL3 head
for T in (1, 2048 // 16):
    y = torch.randn(T, V, device=dev).half() * 3
    for cap in (0.0, 30.0):
        def old(y=y, cap=cap):
            z = y.float()[..., :V - 216]
            return cap * torch.tanh(z / cap) if cap else z
        case("lm_head epilogue", f"[{T},{V}] -> {V - 216} softcap {cap}", T, torch.float16, old, lambda y=y, cap=cap: K.head_epilogue(y, V - 216, cap))
json.dump(dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, rows=res), open(sys.argv[1], "w"), indent=1)
