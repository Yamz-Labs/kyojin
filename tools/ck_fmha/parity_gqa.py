"""GPU parity + timing: CK fmha (native GQA, hd256) vs attn_tiled.gqa_attn_tiled on a static KV (Flash-Next-like H24 / Hk2). Run under the strix lock."""
import sys, time, torch
sys.path.insert(0, ".")
from kyojin_core.backends import attn_kernels as AK, attn_tiled
H, Hk, D, cap = 24, 2, 256, 9216
g = torch.Generator(device="cuda").manual_seed(0)
for T, n0 in [(2048, 0), (2048, 4096), (4096, 4096)]:
    need = n0 + T
    K = (torch.randn(Hk, cap, D, generator=g, device="cuda") * 0.3).half(); V = torch.randn(Hk, cap, D, generator=g, device="cuda").half()
    qh = (torch.randn(H, T, D, generator=g, device="cuda") * 0.3).half()
    pv = torch.arange(n0, need, device="cuda")
    def tm(f):
        f(); torch.cuda.synchronize(); t = time.time()
        for _ in range(3): f()
        torch.cuda.synchronize(); return (time.time() - t) / 3 * 1e3
    ref = attn_tiled.gqa_attn_tiled(qh, K, V, need, qpos=pv)
    out = AK._gqa_ck_prefill(qh, K, V, need, H, Hk, D)
    if out is None:
        print("CK declined"); continue
    rel = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    print(f"T{T} n0={n0}: tiled {tm(lambda: attn_tiled.gqa_attn_tiled(qh, K, V, need, qpos=pv)):.1f} ms | CK {tm(lambda: AK._gqa_ck_prefill(qh, K, V, need, H, Hk, D)):.1f} ms | rel diff {rel:.4f}", flush=True)

# masked (shared-head allow mask) rows: CK bias vs the tiled path
for T, n0 in [(2048, 2048), (2048, 6144)]:
    need = n0 + T
    K = (torch.randn(Hk, cap, D, generator=g, device="cuda") * 0.3).half(); V = torch.randn(Hk, cap, D, generator=g, device="cuda").half()
    qh = (torch.randn(H, T, D, generator=g, device="cuda") * 0.3).half()
    m = torch.rand(T, need, generator=g, device="cuda") > 0.7
    m[torch.arange(T), n0 + torch.arange(T)] = True
    m &= torch.arange(need, device="cuda")[None, :] <= (n0 + torch.arange(T, device="cuda"))[:, None]
    ref = attn_tiled.gqa_attn_tiled(qh, K, V, need, mask=m[None])
    out = AK._gqa_ck_prefill(qh, K, V, need, H, Hk, D, mask=m[None])
    rel = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    print(f"MASK T{T} n0={n0}: tiled {tm(lambda: attn_tiled.gqa_attn_tiled(qh, K, V, need, mask=m[None])):.1f} ms | CK+bias {tm(lambda: AK._gqa_ck_prefill(qh, K, V, need, H, Hk, D, mask=m[None])):.1f} ms | rel diff {rel:.4f}", flush=True)
