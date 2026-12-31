"""Microbench of the MXFP4 latent-expert decode GEMVs (kyojin_core/backends/mxfp4_moe.py) at the Nano shapes, up and down tuned separately,
a different expert set every call (no cache reuse). usage: python bench_mxfp4_gemv.py"""
import itertools, torch, triton
from kyojin_core.backends import mxfp4_moe as M
from kyojin_core.graph.packed_experts import PackedExperts
dev = "cuda"
E, FF, KI, TOPK, NSEL = 512, 4096, 768, 10, 64
torch.manual_seed(0)
def mk(n, k):
    return PackedExperts(torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev), torch.randint(118, 128, (E, n, k // 32), dtype=torch.uint8, device=dev), "mxfp4")
up, dn = mk(FF, KI), mk(KI, FF)
x = torch.randn(1, KI, device=dev)
sels = [torch.randperm(E, device=dev)[:TOPK].to(torch.int32) for _ in range(NSEL)]
wt_f = torch.rand(TOPK, device=dev)
h = torch.randn(TOPK, FF, device=dev); y = torch.empty(TOPK, KI, device=dev)
def t(fn, n=NSEL * 2):
    for i in range(8): fn(i)
    torch.cuda.synchronize(); a = torch.cuda.Event(True); b = torch.cuda.Event(True); a.record()
    for i in range(n): fn(i)
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) / n * 1e3
def f_up(bn, bk, nw):
    def f(i):
        M._up_gemv2[(TOPK, triton.cdiv(FF, bn))](x, sels[i % NSEL], up.q, up.scales, h, TOPK, FF, (KI // 2) // bk, x.stride(0), up.q.stride(0), up.q.stride(1), up.scales.stride(0), up.scales.stride(1), h.stride(0), 16.0, BLOCK_N=bn, BK=bk, ACT=1, num_warps=nw)
    return f
def f_dn(bn, bk, nw):
    def f(i):
        M._dn_gemv2[(TOPK, triton.cdiv(KI, bn))](h, sels[i % NSEL], wt_f, dn.q, dn.scales, y, KI, (FF // 2) // bk, h.stride(0), dn.q.stride(0), dn.q.stride(1), dn.scales.stride(0), dn.scales.stride(1), y.stride(0), BLOCK_N=bn, BK=bk, num_warps=nw)
    return f
for name, mkf, rows, kb in (("up", f_up, FF, KI // 2), ("down", f_dn, KI, FF // 2)):
    byt = TOPK * rows * (kb + kb // 16)
    res = []
    for bn, bk, nw in itertools.product((1, 2, 4, 8, 16), (32, 64, 128, 256, 512), (1, 2, 4, 8)):
        if kb % bk: continue
        try: res.append((t(mkf(bn, bk, nw)), bn, bk, nw))
        except Exception as e: pass
    print(name, f"{byt/1e6:.1f} MB; best:", ", ".join(f"{r[0]:.0f}us({byt/r[0]/1e3:.0f}GB/s) bn{r[1]} bk{r[2]} nw{r[3]}" for r in sorted(res)[:4]))
