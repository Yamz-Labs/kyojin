import sys, time, torch
from kyojin_core.backends.torch_ref import _topk_ids_stable
from kyojin_core.backends.tokidx_static import attend_decode
from kyojin_core.graph.qsa_allow import KeyAllow
N = int(sys.argv[1]); H, d, K, nh, nkv, hd = 4, 128, 2048, 32, 2, 128
dev = "cuda"; g = torch.Generator(device=dev).manual_seed(0)
ik = torch.randn(N, d, device=dev, generator=g); q = torch.randn(1, H, d, device=dev, generator=g); w = torch.rand(1, H, device=dev, generator=g)
Kc = torch.randn(nkv, N, hd, device=dev, dtype=torch.half); Vc = torch.randn_like(Kc); qa = torch.randn(1, nh * hd, device=dev, dtype=torch.half)
def t(f, n=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); s = time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time() - s) / n * 1e3
sc = (torch.relu(torch.einsum("thd,nd->thn", q, ik)) * w[:, :, None]).sum(1)
idx = _topk_ids_stable(sc, K); mask = torch.zeros(1, N, dtype=torch.bool, device=dev).scatter_(1, idx, True)
al = KeyAllow(idx, torch.ones_like(idx, dtype=torch.bool), N)
pos = torch.tensor([N - 1], device=dev)
kn = torch.randn(1, nkv * hd, device=dev, dtype=torch.half)
R = {
 "cat_keys": lambda: torch.cat([ik, ik[:1]], 0),
 "score": lambda: (torch.relu(torch.einsum("thd,nd->thn", q, ik)) * w[:, :, None]).sum(1),
 "sort": lambda: torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K],
 "topk_enc": lambda: _topk_ids_stable(sc, K),
 "mask_scatter": lambda: torch.zeros(1, N, dtype=torch.bool, device=dev).scatter_(1, idx, True),
 "attn_dense_sdpa": lambda: torch.nn.functional.scaled_dot_product_attention(qa.view(1, nh, 1, hd), Kc[None].repeat_interleave(nh // nkv, 1) if False else Kc[None], Vc[None], attn_mask=mask[None, None], enable_gqa=True),
 "attn_sparse": lambda: attend_decode(qa, kn, kn, pos, al, Kc, Vc, n_head=nh, n_kv=nkv, head_dim=hd),
}
print(f"N={N}", {k: round(t(f), 3) for k, f in R.items()}, "ms")
