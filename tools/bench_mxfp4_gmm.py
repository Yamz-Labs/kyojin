"""Tile sweep of the grouped MXFP4 prefill GEMM (mxfp4_moe._gmm_k) at the Nano shapes: T rows x top-10 over 512 experts. usage: python bench_mxfp4_gmm.py [T]"""
import itertools, sys, torch, triton
from kyojin_core.backends import mxfp4_moe as M
from kyojin_core.backends.moe_sort import tile_table
from kyojin_core.graph.grouped_experts import Tiles
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.packed_experts import PackedExperts
dev = "cuda"; E, FF, KI, D, TOPK = 512, 4096, 768, 768, 10
T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
g = torch.Generator(device=dev).manual_seed(0)
mk = lambda n, k: PackedExperts(torch.randint(0, 256, (E, n, k // 2), dtype=torch.uint8, device=dev, generator=g), torch.randint(118, 128, (E, n, k // 32), dtype=torch.uint8, device=dev, generator=g), "mxfp4")
up, dn = mk(FF, KI), mk(D, FF)
x = torch.randn(T, KI, device=dev).bfloat16(); sel = torch.stack([torch.randperm(E, device=dev, generator=g)[:TOPK] for _ in range(T)]); wt = torch.rand(T, TOPK, device=dev)
S = T * TOPK
flat = sel.reshape(-1).long(); o = get_ops("torch"); order = torch.argsort(flat, stable=True); tok = torch.div(order, TOPK, rounding_mode="floor").to(torch.int32)
def run(proj, BM, BN, BKB, nw):
    order, off, first = o.expert_tiles(flat, E, BM); be, r0, nr = tile_table(Tiles(order, off, first, BM, S // BM + E))
    if proj == "up":
        o = torch.empty((S, FF), dtype=torch.bfloat16, device=dev); w, N, kin, xx, mode = up, FF, KI, x, 0
    else:
        xx = torch.randn(S, FF, device=dev).bfloat16(); o = torch.empty((S, D), dtype=torch.float32, device=dev); w, N, kin, mode = dn, D, FF, 1
    f = lambda: M._gmm_k[(be.numel(), triton.cdiv(N, BN))](xx, tok, be, r0, nr, w.q, w.scales, o, N, (kin // 2) // BKB, xx.stride(0), w.q.stride(0), w.q.stride(1), w.scales.stride(0), w.scales.stride(1), o.stride(0), 16.0, MODE=mode, BM=BM, BN=BN, BKB=BKB, num_warps=nw)
    for _ in range(2): f()
    torch.cuda.synchronize(); a = torch.cuda.Event(True); b = torch.cuda.Event(True); a.record()
    for _ in range(3): f()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) / 3
for proj in ("up", "down"):
    res = []
    for BM, BN, BKB, nw in itertools.product((16, 32, 64), (32, 64, 128), (16, 32, 64), (2, 4, 8)):
        try: res.append((run(proj, BM, BN, BKB, nw), BM, BN, BKB, nw))
        except Exception: pass
    print(proj, "T", T, "best:", ", ".join(f"{r[0]:.1f}ms BM{r[1]} BN{r[2]} BKB{r[3]} nw{r[4]}" for r in sorted(res)[:4]), "| current (32,64,32,4):", [f"{r[0]:.1f}" for r in res if r[1:] == (32, 64, 32, 4)], flush=True)
