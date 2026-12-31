"""attn_decode_static (glue split-K decode attention) vs fp16 sdpa over the live prefix, at several caps / live lengths, eager and CUDA-graph replay
(one capture per cap, replays at several positions). Prints max abs diff, peak MB. Usage: [CAPS comma list]"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kyojin_core.backends.cuda.glue_triton import attn_decode_static, attn_split_for

F = torch.nn.functional
H, KV, D = 24, 4, 256
caps = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "600,8192,32768,65536,131072").split(",")]
torch.manual_seed(0)
worst = 0.0
for cap in caps:
    K = torch.randn(KV, cap, D, device="cuda").half(); V = torch.randn_like(K)
    q = torch.randn(1, H * D, device="cuda"); kn = torch.randn(1, KV * D, device="cuda"); vn = torch.randn_like(kn)
    pos = torch.zeros(1, dtype=torch.long, device="cuda")

    def ref(p):
        Kr, Vr = K[:, :p + 1].clone(), V[:, :p + 1].clone()
        Kr[:, p] = kn.reshape(KV, D).half(); Vr[:, p] = vn.reshape(KV, D).half()
        return F.scaled_dot_product_attention(q.reshape(H, 1, D).half()[None], Kr[None], Vr[None], enable_gqa=True)[0].reshape(1, H * D).float()

    torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    ps = sorted({0, 1, 127, 128, min(cap - 1, 4095), cap // 2, cap - 1})
    for fold in (False, True):
        for p in ps:                                                       # eager
            pos.fill_(p); y = attn_decode_static(q, kn, vn, pos, K, V, H, KV, D, fold=fold)
            e = (y - ref(p)).abs().max().item(); worst = max(worst, e)
            if e > 2e-3: print("FAIL eager", cap, p, fold, e)
        g = torch.cuda.CUDAGraph(); pos.fill_(ps[-1])
        with torch.cuda.graph(g):
            yg = attn_decode_static(q, kn, vn, pos, K, V, H, KV, D, fold=fold)
        for p in ps:                                                       # replay at other live lengths
            pos.fill_(p); g.replay(); torch.cuda.synchronize()
            e = (yg - ref(p)).abs().max().item(); worst = max(worst, e)
            if e > 2e-3: print("FAIL graph", cap, p, fold, e)
        del g
    print(f"cap {cap} split {attn_split_for(cap)} max_abs_so_far {worst:.2e} peak_extra_MB {(torch.cuda.max_memory_allocated() - base) / 2**20:.0f}", flush=True)
    del K, V; torch.cuda.empty_cache()
print("ATTN_CHECK", "OK" if worst <= 2e-3 else "FAIL", f"{worst:.2e}")
