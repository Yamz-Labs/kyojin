"""Cost of the dense masked MLA path (backends/attn_kernels.attn_mla, `allow is not None` branch: DSA-indexer layers in prefill) at its real shapes,
as the code runs it today (fp32 q / latent cache -> fp32 SGEMMs, fp32 [H, T, N] scores) vs the same maths with fp16 operands and fp32
accumulate / softmax. Read-only replica of the branch for measurement: attn_kernels.py itself is not touched. Also times the two absorbed-MLA
projections every MLA layer runs (q_lat = k_b . q_nope, out = v_b . o).
Usage: python tools/mla_allow_bench.py [--T 2048] [--N 2048,8192] [--H 32] [--R 512] [--P 64] [--nope 128] [--vd 128] [--reps 5]"""
import argparse
import math
import time

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.backends import triton_seg_prefill as tsp  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=2048)
ap.add_argument("--N", default="2048,4096,8192")
ap.add_argument("--H", type=int, default=32)
ap.add_argument("--R", type=int, default=512)
ap.add_argument("--P", type=int, default=64)
ap.add_argument("--nope", type=int, default=128)
ap.add_argument("--vd", type=int, default=128)
ap.add_argument("--Hall", type=int, default=64, help="heads of the projection timing")
ap.add_argument("--reps", type=int, default=5)
a = ap.parse_args()
dev = "cuda"
g = torch.Generator(device="cpu").manual_seed(0)


def timed(fn):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(a.reps):
        torch.cuda.synchronize()
        t = time.time()
        y = fn()
        torch.cuda.synchronize()
        ts.append(time.time() - t)
    return sorted(ts)[len(ts) // 2] * 1e3, y


def allow_branch(q, ck, k_b, v_b, sinks, allow, n, dt):
    """attn_kernels.attn_mla allow branch, operands in dt (fp32 = today)"""
    T, H, R, P = q.shape[0], k_b.shape[0], ck.shape[1] - a.P, a.P
    nope = q.shape[-1] - P
    qq, cc = q.to(dt), ck.to(dt)
    q_lat = torch.einsum("hrk,thk->thr", k_b.to(dt), qq[..., :nope])
    sc = (torch.einsum("thr,nr->htn", q_lat, cc[:, :R]) + torch.einsum("thp,np->htn", qq[..., nope:], cc[:, R:])) / math.sqrt(q.shape[-1])
    qpos = n + torch.arange(T, device=q.device)
    kpos = torch.arange(n + T, device=q.device)
    vis = (kpos[None, :] <= qpos[:, None]) & allow
    sc = sc.float().masked_fill(~vis[None], float("-inf"))
    sc = torch.cat([sc, sinks.float()[:, None, None].expand(-1, T, 1)], -1)
    p = torch.softmax(sc, -1)[..., :-1]
    o_lat = torch.einsum("htn,nr->thr", p.to(dt), cc[:, :R])
    return torch.einsum("hdr,thr->thd", v_b.to(dt), o_lat).reshape(T, -1).float()


def allow_flash(q, ck, k_b, v_b, sinks, allow, n):
    """the same branch through triton_seg_prefill (fp16 dots, fp32 softmax, allow as a row mask, causal ranges): no [H, T, N] tensor"""
    T, P = q.shape[0], a.P
    nope = q.shape[-1] - P
    R = ck.shape[1] - P
    q_lat = torch.einsum("hrk,thk->thr", k_b.half(), q[..., :nope].half())
    qq = torch.cat([q_lat, q[..., nope:].half()], -1)
    hi = (n + 1 + torch.arange(T, device=q.device)).to(torch.int32)
    o = tsp.seg_prefill(qq, ck.half(), torch.zeros_like(hi), hi, 1.0 / math.sqrt(q.shape[-1]), sinks, R, mask=allow)
    return torch.einsum("hdr,thr->thd", v_b.half(), o).reshape(T, -1).float()


T, H, R, P = a.T, a.H, a.R, a.P
k_b = (torch.randn(H, R, a.nope, generator=g) * 0.05).to(dev)
v_b = (torch.randn(H, a.vd, R, generator=g) * 0.05).to(dev)
sinks = torch.randn(H, generator=g).to(dev)
q = (torch.randn(T, H, a.nope + P, generator=g) * 0.5).to(dev)
for N in [int(x) for x in a.N.split(",")]:
    n = N - T
    ck = (torch.randn(N, R + P, generator=g) * 0.5).to(dev)
    allow = torch.rand(T, N, generator=g).to(dev) < 0.5
    allow[:, :64] = True
    t32, y32 = timed(lambda: allow_branch(q, ck, k_b, v_b, sinks, allow, n, torch.float32))
    t16, y16 = timed(lambda: allow_branch(q, ck, k_b, v_b, sinks, allow, n, torch.float16))
    tf, yf = timed(lambda: allow_flash(q, ck, k_b, v_b, sinks, allow, n))
    rel = float((y16 - y32).norm() / y32.norm())
    relf = float((yf - y32).norm() / y32.norm())
    print(f"allow branch T={T} N={N} H={H}: fp32 {t32:7.2f} ms | fp16 operands {t16:7.2f} ms (x{t32 / t16:4.2f}, rel {rel:.1e}) | "
          f"seg_prefill + mask {tf:7.2f} ms (x{t32 / tf:4.2f}, rel {relf:.1e})", flush=True)

H2 = a.Hall
k_b2 = (torch.randn(H2, R, a.nope, generator=g) * 0.05).to(dev)
v_b2 = (torch.randn(H2, a.vd, R, generator=g) * 0.05).to(dev)
q2 = (torch.randn(T, H2, a.nope, generator=g) * 0.5).to(dev)
o2 = (torch.randn(T, H2, R, generator=g) * 0.5).to(dev)
for dt in (torch.float32, torch.float16):
    tq, yq = timed(lambda: torch.einsum("hrk,thk->thr", k_b2.to(dt), q2.to(dt)).float())
    to, yo = timed(lambda: torch.einsum("hdr,thr->thd", v_b2.to(dt), o2.to(dt)).float())
    print(f"projections H={H2} T={T} {str(dt):14s}: q_lat {tq:6.2f} ms  out {to:6.2f} ms", flush=True)
