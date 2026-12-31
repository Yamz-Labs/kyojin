"""Parity + bandwidth of the skinny grouped GEMV vs the current group_linear / router logits path. usage: bench_ernie_gemv.py"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
from kyojin_core.backends import gemv_triton as G
from kyojin_core.backends import fuse_triton as F
dev = "cuda"
torch.manual_seed(0)


def tm(f, n=50):
    for _ in range(5): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e3


# o_group: groups 8, K 4096, R 1024 fp8
w8 = (torch.randn(8 * 1024, 4096, device=dev) * 0.05).to(torch.float8_e4m3fn)
x = torch.randn(1, 8 * 4096, device=dev)
ref = (x.view(8, 1, 4096).transpose(0, 1) .reshape(1, 8, 4096).float() @ w8.float().view(8, 1024, 4096).transpose(1, 2)).reshape(1, -1) if False else torch.einsum("gk,grk->gr", x.view(8, 4096), w8.float().view(8, 1024, 4096)).reshape(1, -1)
old = F.group_linear(x, groups=8, weight=w8); new = G.gemv(x, w8, 8)
for nm, y in (("old", old), ("new", new)):
    print("fp8 group %s max abs err vs fp32 ref %.3e (ref max %.2f)" % (nm, (y - ref).abs().max().item(), ref.abs().max().item()))
by = w8.numel()
for nm, f in (("old", lambda: F.group_linear(x, groups=8, weight=w8)), ("new", lambda: G.gemv(x, w8, 8))):
    ms = tm(f); print("fp8 group_linear %s %.3f ms  %.0f GB/s" % (nm, ms, by / ms / 1e6))
# router: bf16 [1024, 4096], x f32
r = torch.randn(1024, 4096, device=dev).bfloat16(); xr = torch.randn(1, 4096, device=dev)
ref = xr @ r.float().T; new = G.gemv(xr, r, 1, torch.float32)
print("router max abs err %.3e (ref max %.2f)" % ((new - ref).abs().max().item(), ref.abs().max().item()))
by = r.numel() * 2
for nm, f in (("old", lambda: xr @ r.float().T), ("new", lambda: G.gemv(xr, r, 1, torch.float32))):
    ms = tm(f); print("router %s %.3f ms  %.0f GB/s" % (nm, ms, by / ms / 1e6))
# block-scaled fp8 (loader layout: tensor + .fp8_scale)
sc = (torch.rand(64, 32, device=dev) * 3 + 0.01); w8s = w8.clone(); w8s.fp8_scale = sc
full = sc.repeat_interleave(128, 0).repeat_interleave(128, 1)
refs = torch.einsum("gk,grk->gr", x.view(8, 4096), (w8.float() * full).view(8, 1024, 4096)).reshape(1, -1)
print("scaled fp8 max abs err %.3e (ref max %.2f)" % ((G.gemv(x, w8s, 8) - refs).abs().max().item(), refs.abs().max().item()))
print("scaled fp8 %.3f ms" % tm(lambda: G.gemv(x, w8s, 8)))
