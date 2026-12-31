import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from kyojin_core.backends.cuda.glue_triton import attn_static_splitk
F = torch.nn.functional
torch.manual_seed(0); dev = "cuda"; nkv, grp, D, cap = 4, 6, 256, 16384
K = torch.randn(nkv, cap, D, device=dev).half(); V = torch.randn(nkv, cap, D, device=dev).half()
def ref(q, pos):                                   # q [nkv, T*grp, D]
    T = q.shape[1] // grp; L = int(pos.max()) + 1
    m = torch.arange(L, device=dev)[None, :] <= pos.repeat_interleave(grp)[:, None]
    return F.scaled_dot_product_attention(q, K[:, :L], V[:, :L], attn_mask=m[None])
for T, live in ((1, 100), (1, 8000), (1, 16000), (8, 3000), (300, 5000)):
    q = torch.randn(nkv, T * grp, D, device=dev).half(); pos = torch.arange(live - T, live, device=dev)
    o = attn_static_splitk(q, K, V, pos, grp, CH=512 if T == 1 else max(512, cap // 8)); r = ref(q, pos)
    print("T", T, "live", live, "max err %.2e rel %.2e" % ((o.float() - r.float()).abs().max(), ((o.float() - r.float()).abs().max() / r.float().abs().max())), flush=True)
q = torch.randn(nkv, grp, D, device=dev).half()
for live in (512, 8192, 16000):
    pos = torch.tensor([live - 1], device=dev)
    for nm, f in (("splitk", lambda: attn_static_splitk(q, K, V, pos, grp)), ("sdpa-cap", lambda: F.scaled_dot_product_attention(q, K, V, attn_mask=(torch.arange(cap, device=dev) <= pos)[None, :]))):
        for _ in range(5): f()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(100): f()
        torch.cuda.synchronize(); print("live", live, nm, "%.3f ms" % ((time.time() - t) * 10), flush=True)
