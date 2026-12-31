"""ERNIE attention kernels: parity (rel err vs torch_ref, fp32 math) + microbench. usage: python attn_parity_bench.py parity|bench [--dtype fp16|bf16] [--out f.json]
Run from the tree root (kyojin_core importable). Prints one JSON line per measurement."""
import argparse, json, math, os, sys, time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from kyojin_core.backends.attn_kernels import AttnKernels, select
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backends import triton_attn_rows as tk
from kyojin_core.graph.swa_block import yarn_freqs_np

ap = argparse.ArgumentParser()
ap.add_argument("mode")
ap.add_argument("--dtype", default="fp16")
ap.add_argument("--out", default="")
A = ap.parse_args()
DT = {"fp16": torch.float16, "bf16": torch.bfloat16}[A.dtype]
dev = "cuda"
YARN = dict(factor=16.0, orig=65536, beta_fast=32, beta_slow=1)
RES = []


class Fast(AttnKernels, TorchRef):
    pass


def rec(**k):
    k.update(dtype=A.dtype, torch=torch.__version__, hip=bool(torch.version.hip), gpu=torch.cuda.get_device_name(0))
    RES.append(k)
    print(json.dumps(k), flush=True)


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def hca_args(g, D=1024, H=64, hd=512, ratio=128):
    r = lambda *s, sc=1.0: (torch.randn(*s, generator=g, device=dev) * sc)
    w = dict(ckv=r(hd, D, sc=D ** -0.5).to(DT), cgate=r(hd, D, sc=D ** -0.5).to(DT), cape=r(ratio, hd, sc=0.1), cnorm=(1 + 0.1 * r(hd)).to(DT), sinks=r(H))
    kw = dict(n_head=H, head_dim=hd, rope_dim=64, window=128, ratio=ratio, eps=1e-6, base=160000.0, yarn=YARN, **w)
    return r, kw


def run_hca(impl, r, kw, steps, D=1024, f32=False):
    st, outs, n = {}, [], 0
    F = (lambda t: t.float()) if f32 else (lambda t: t)
    if f32:
        kw = {k: (F(v) if torch.is_tensor(v) else v) for k, v in kw.items()}
    for T in steps:
        q, kv, x = r(T, 64 * 512, sc=0.5).to(DT), r(T, 512).to(DT), r(T, D).to(DT)
        pos = torch.arange(n, n + T, device=dev)
        outs.append(impl.attn_swa_pool(F(q), F(kv), F(x), pos, state=st, **kw)); n += T
    return outs


def parity():
    g = torch.Generator(device=dev).manual_seed(1)
    ref, fast = TorchRef(), Fast()
    # 1) compressor op vs fp64 reference
    B, R, HD, RD = 3, 128, 512, 64
    kvc, sc = torch.randn(B, R, HD, device=dev), torch.randn(B, R, HD, device=dev)
    w = 1 + 0.1 * torch.randn(HD, device=dev)
    ang = (torch.arange(B, device=dev, dtype=torch.float64) * R * 977)[:, None] * torch.from_numpy(yarn_freqs_np(RD, 160000.0, YARN)).to(dev)[None]
    out = tk.pool_compress(kvc, sc, w, ang.cos().float(), ang.sin().float(), 1e-6, RD)
    e = (kvc.double() * sc.double().softmax(1)).sum(1)
    e = e * torch.rsqrt(e.square().mean(-1, keepdim=True) + 1e-6) * w.double()
    t = e[:, -RD:].reshape(B, -1, 2)
    c, s = ang.cos(), ang.sin()
    rot = torch.stack([t[..., 0] * c - t[..., 1] * s, t[..., 0] * s + t[..., 1] * c], -1).flatten(1)
    exp = torch.cat([e[:, :-RD], rot], -1)
    rec(op="pool_compress", rel_err=rel(out, exp))
    # 2) HCA attention: prefill 300 then 5 decode steps (window wrap + one pool block + a second block at step 256)
    r, kw = hca_args(g)
    steps = [300, 1, 1, 1, 1, 1]
    r0 = torch.Generator(device=dev).manual_seed(5); r1 = torch.Generator(device=dev).manual_seed(5)
    ra, rb = (lambda g_: (lambda *s, sc=1.0: torch.randn(*s, generator=g_, device=dev) * sc))(r0), (lambda g_: (lambda *s, sc=1.0: torch.randn(*s, generator=g_, device=dev) * sc))(r1)
    oa, ob = run_hca(ref, ra, kw, steps, f32=True), run_hca(fast, rb, kw, steps)
    r2 = torch.Generator(device=dev).manual_seed(5)
    oc = run_hca(ref, (lambda *s, sc=1.0: torch.randn(*s, generator=r2, device=dev) * sc), kw, steps)
    rec(op="attn_swa_pool", steps=steps, rel_err=max(rel(a, b) for a, b in zip(ob, oa)), per_step=[rel(a, b) for a, b in zip(ob, oa)], dtype_noise_ref_in_dtype=max(rel(a, b) for a, b in zip(oc, oa)))
    steps = [2048, 1]
    r0 = torch.Generator(device=dev).manual_seed(6); r1 = torch.Generator(device=dev).manual_seed(6)
    mk = lambda g_: (lambda *s, sc=1.0: torch.randn(*s, generator=g_, device=dev) * sc)
    oa, ob = run_hca(ref, mk(r0), kw, steps, f32=True), run_hca(fast, mk(r1), kw, steps)
    rec(op="attn_swa_pool", steps=steps, rel_err=max(rel(a, b) for a, b in zip(ob, oa)), per_step=[rel(a, b) for a, b in zip(ob, oa)])
    # 3) MLA latent attention
    H, Rk, P, nope, vd = 64, 512, 64, 192, 256
    kb, vb, sk = torch.randn(H, Rk, nope, device=dev, generator=g) * Rk ** -0.5, torch.randn(H, vd, Rk, device=dev, generator=g) * Rk ** -0.5, torch.randn(H, device=dev, generator=g)
    kb, vb = kb.to(DT), vb.to(DT)
    for steps in ([200, 1, 1, 1], [2048, 1]):
        sa, sb, sc_, n, errs, noise = {}, {}, {}, 0, [], []
        for T in steps:
            q, kva = (torch.randn(T, H * (nope + P), device=dev, generator=g) * 0.5).to(DT), torch.randn(T, Rk + P, device=dev, generator=g).to(DT)
            pos = torch.arange(n, n + T, device=dev); n += T
            kwm = dict(n_head=H, kv_lora=Rk, rope_dim=P, window=0, hd=nope + P, vd=vd, rope_base=1e6, k_b=kb, v_b=vb, sinks=sk)
            kwf = dict(kwm, k_b=kb.float(), v_b=vb.float())
            o32 = ref.attn_mla(q.float(), kva.float(), pos, state=sb, **kwf)
            errs.append(rel(fast.attn_mla(q, kva, pos, state=sa, **kwm), o32))
            noise.append(rel(ref.attn_mla(q, kva, pos, state=sc_, **kwm), o32))
        rec(op="attn_mla", steps=steps, rel_err=max(errs), per_step=errs, dtype_noise_ref_in_dtype=max(noise))


def timeit(f, n=20):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


def bench():
    g = torch.Generator(device=dev).manual_seed(2)
    ref, fast = TorchRef(), Fast()
    r, kw = hca_args(g)
    for ctx in (8192, 131072):
        np_ = ctx // 128
        def mkst():
            return dict(ring=torch.randn(127, 512, device=dev, generator=g).to(DT), n=ctx, px=torch.zeros(0, 1024, device=dev), pool=torch.randn(np_ + 8, 512, device=dev, generator=g).to(DT), np=np_)
        q, kv, x, pos = r(1, 64 * 512, sc=0.5).to(DT), r(1, 512).to(DT), r(1, 1024).to(DT), torch.tensor([ctx], device=dev)
        def f_fast():
            st = dict(mkst_s); st["n"] = ctx; st["px"] = mkst_s["px"]; st["ring"] = mkst_s["ring"]; st["np"] = np_
            return fast.attn_swa_pool(q, kv, x, pos, state=st, **kw)
        mkst_s = mkst()
        ms_fast = timeit(f_fast)
        # torch ref state layout: full keys + pool (fp32)
        def f_ref():
            st = dict(kv=ref_keys, pos=ref_pos, px=torch.zeros(ctx % 128 * 0, 1024, device=dev), pool=ref_pool, n=0)
            st["px"] = torch.zeros(ctx - np_ * 128 + 0, 1024, device=dev) if False else torch.zeros(0, 1024, device=dev)
            return ref.attn_swa_pool(q, kv, x, pos, state=st, **kw)
        ref_keys, ref_pos = torch.randn(ctx, 512, device=dev, generator=g), torch.arange(ctx, device=dev)
        ref_pool = torch.randn(np_, 512, device=dev, generator=g)
        ms_ref = timeit(f_ref, 5) if ctx <= 131072 else None
        rec(op="hca_decode", ctx=ctx, pool_rows=np_, ms_triton=ms_fast, ms_torch_ref=ms_ref, select=select("swa_pool_decode", n_pool=np_))
        # MLA decode
        H, Rk, P, nope, vd = 64, 512, 64, 192, 256
        kb, vb, sk = (torch.randn(H, Rk, nope, device=dev, generator=g) * 0.04).to(DT), (torch.randn(H, vd, Rk, device=dev, generator=g) * 0.04).to(DT), torch.randn(H, device=dev, generator=g)
        qm, kva = (torch.randn(1, H * (nope + P), device=dev, generator=g) * 0.5).to(DT), torch.randn(1, Rk + P, device=dev, generator=g).to(DT)
        cache = torch.randn(ctx + 1, Rk + P, device=dev, generator=g).to(DT)
        kwm = dict(n_head=H, kv_lora=Rk, rope_dim=P, window=0, hd=nope + P, vd=vd, rope_base=1e6, k_b=kb, v_b=vb, sinks=sk)
        def m_fast():
            return fast.attn_mla(qm, kva, pos, state=dict(k=cache, n=ctx), **kwm)
        def m_ref():
            return ref.attn_mla(qm, kva, pos, state=dict(k=cache[:ctx], pos=torch.arange(ctx, device=dev)), **kwm)
        rec(op="mla_decode", ctx=ctx, ms_triton=timeit(m_fast), ms_torch_ref=timeit(m_ref, 5))
    # prefill 2K (HCA incl. compressor matmuls, MLA)
    T = 2048
    q, kv, x, pos = r(T, 64 * 512, sc=0.5).to(DT), r(T, 512).to(DT), r(T, 1024).to(DT), torch.arange(T, device=dev)
    rec(op="hca_prefill_2k", ms_triton=timeit(lambda: fast.attn_swa_pool(q, kv, x, pos, state={}, **kw), 10), ms_torch_ref=timeit(lambda: ref.attn_swa_pool(q, kv, x, pos, state={}, **kw), 5))
    qm, kva = (torch.randn(T, H * (nope + P), device=dev, generator=g) * 0.5).to(DT), torch.randn(T, Rk + P, device=dev, generator=g).to(DT)
    rec(op="mla_prefill_2k", ms_triton=timeit(lambda: fast.attn_mla(qm, kva, pos, state={}, **kwm), 10), ms_torch_ref=timeit(lambda: ref.attn_mla(qm, kva, pos, state={}, **kwm), 5))
    B = 16
    kvc, sc = torch.randn(B, 128, 512, device=dev), torch.randn(B, 128, 512, device=dev)
    cs = torch.randn(B, 32, device=dev)
    rec(op="pool_compress_16blocks", ms_triton=timeit(lambda: tk.pool_compress(kvc, sc, torch.ones(512, device=dev), cs, cs, 1e-6, 64)))


{"parity": parity, "bench": bench}[A.mode]()
if A.out:
    json.dump(RES, open(A.out, "w"), indent=1)
bad = [x for x in RES if x.get("rel_err", 0) > 1e-3]
print("PARITY_FAIL" if bad else "OK", [ (b["op"], b["rel_err"]) for b in bad], flush=True)
sys.exit(1 if bad else 0)
