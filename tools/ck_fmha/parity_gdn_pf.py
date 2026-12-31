"""GPU parity + timing: fused gdn prefill conv+SiLU+L2norm+repeat (kda_conv_norm_prefill n_v=48) vs the torch chain of TorchRef.gdn (n_k 16, n_v 48, d 128)."""
import sys, time, torch
sys.path.insert(0, ".")
from kyojin_core.backends import kda_triton as kt
n_k, n_v, dk, dv = 16, 48, 128, 128
C = 2 * n_k * dk + n_v * dv
g = torch.Generator(device="cuda").manual_seed(0)
for T in (1024, 2048):
    mixed = torch.randn(T, C, generator=g, device="cuda").half(); hist0 = torch.randn(3, C, generator=g, device="cuda").half()
    taps = (torch.randn(C, 4, generator=g, device="cuda") * 0.5).half()
    def ref():
        ext = torch.cat([hist0, mixed], 0)
        y = sum(ext[j:j + T] * taps.to(ext.dtype)[:, j] for j in range(4)); y = torch.nn.functional.silu(y)
        q, k, v = y.split([n_k * dk, n_k * dk, n_v * dv], -1); rep = n_v // n_k
        q = q.reshape(T, n_k, dk).repeat_interleave(rep, 1).float(); k = k.reshape(T, n_k, dk).repeat_interleave(rep, 1).float(); v = v.reshape(T, n_v, dv).float()
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * dk ** -0.5; k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        return q, k, v
    def fus(): return kt.kda_conv_norm_prefill(mixed, hist0.clone(), taps, n_k, dk, dv, n_v=n_v)
    def tm(f):
        f(); torch.cuda.synchronize(); t = time.time()
        for _ in range(5): f()
        torch.cuda.synchronize(); return (time.time() - t) / 5 * 1e3
    r, f = ref(), fus()
    rels = [((a - b).abs().max() / b.abs().max()).item() for a, b in zip(f, r)]
    print(f"T{T}: torch chain {tm(ref):.2f} ms | fused {tm(fus):.2f} ms | rel diff q/k/v {rels}", flush=True)
