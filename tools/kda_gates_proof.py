"""kda_gates: portable core vs the old Triton kernel (git show origin/feat/v2-core~:kyojin_core/backends/kda_triton.py is its source: kept inline here) and the torch chain, cuda + rocm."""
import sys, torch, triton, triton.language as tl
sys.path.insert(0, '.')
from kyojin_core.ext import portable_glue as PG


@triton.jit
def _old(F_ptr, DT_ptr, ALOG_ptr, G_ptr, N, C, DK: tl.constexpr, LB, BN: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    m = i < N
    col = i % C
    f = tl.load(F_ptr + i, mask=m, other=0.0).to(tl.float32) + tl.load(DT_ptr + col, mask=m, other=0.0).to(tl.float32)
    x = tl.exp(tl.load(ALOG_ptr + col // DK, mask=m, other=0.0).to(tl.float32)) * f
    tl.store(G_ptr + i, LB / (1.0 + tl.exp(-x)), mask=m)


def old(f, dt, al, lb, H, D):
    T = f.shape[0]; C = H * D; g = torch.empty((T, H, D), dtype=torch.float32, device=f.device); N = T * C
    _old[(triton.cdiv(N, 1024),)](f.reshape(T, C).contiguous(), dt, al, g, N, C, DK=D, LB=float(lb), BN=1024, num_warps=4)
    return g


def chain(f, dt, al, lb, H, D):
    T = f.shape[0]
    return lb * torch.sigmoid(torch.exp(al.float()).reshape(1, H, 1) * (f.float() + dt.float().reshape(1, -1)).reshape(T, H, D))


def bench(fn, n=200):
    for _ in range(20): fn()
    torch.cuda.synchronize(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): fn()
    b.record(); torch.cuda.synchronize(); return round(a.elapsed_time(b) / n * 1000, 1)


assert PG._ext_fn("portable_kda_gates") is not None, "ext without portable_kda_gates"
for H, D, dtp in ((8, 64, torch.float16), (32, 128, torch.bfloat16), (16, 128, torch.float32)):
    for T in (1, 9, 512, 4096):
        gen = torch.Generator(device='cuda').manual_seed(T + H)
        f = (torch.randn(T, H * D, device='cuda', generator=gen) * 3).to(dtp)
        dt = torch.randn(H * D, device='cuda', generator=gen); al = torch.randn(H, device='cuda', generator=gen)
        new = PG.kda_gates(f, dt, al, -5.0, H, D); o = old(f, dt, al, -5.0, H, D); c = chain(f, dt, al, -5.0, H, D)
        r = dict(H=H, D=D, T=T, dt=str(dtp)[6:], new_vs_old=float((new - o).abs().max()), new_vs_chain=float((new - c).abs().max()), bit_equal_old=bool(torch.equal(new, o)))
        if T in (1, 512, 4096):
            r.update(old_us=bench(lambda: old(f, dt, al, -5.0, H, D)), new_us=bench(lambda: PG.kda_gates(f, dt, al, -5.0, H, D)), chain_us=bench(lambda: chain(f, dt, al, -5.0, H, D)))
        print(r)
