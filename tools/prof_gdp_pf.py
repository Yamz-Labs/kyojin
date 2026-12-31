"""Microbench of the gated-DeltaProduct prefill op (gdp_triton.gdp) at the Nano dims: per-kernel GPU time at T rows, and a bit-identity digest.
  python tools/prof_gdp_pf.py [T=2048] [--digest]"""
import sys
import torch

T = int(next((a for a in sys.argv[1:] if a.isdigit()), 2048))
n_k, n_v, dk, dv, ck, n_hh = 24, 24, 128, 64, 4, 3
C = n_k * dk + n_k * n_hh * dk + n_v * n_hh * dv
dev, dt = "cuda", torch.bfloat16
g = torch.Generator(device=dev).manual_seed(7)
r = lambda *s, sc=1.0: (torch.randn(*s, device=dev, generator=g) * sc)
mixed, zz = r(T, C).to(dt), r(T, n_v * dv).to(dt)
a_raw, b_raw = r(T, n_v).to(dt), r(T, n_v * n_hh).to(dt)
conv, norm = r(C, ck, sc=0.5).to(dt), (1 + 0.1 * r(1, dv)).to(dt)
A_log, dt_bias = r(n_v), r(n_v)
st0 = {"hist": r(ck - 1, C).to(dt), "S": r(n_v, dk, dv, sc=0.05)}


def run():
    st = {"hist": st0["hist"].clone(), "S": st0["S"].clone()}
    y = gdp(mixed, zz, a_raw, b_raw, st, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=ck, eps=1e-5, conv=conv, norm=norm, A_log=A_log, dt_bias=dt_bias,
               gate_act="silu", n_hh=n_hh, gate_first=True, dtype=dt)
    return y, st


from torch.profiler import profile, ProfilerActivity


def digest(y, st):
    import hashlib
    h = hashlib.sha256()
    for t in (y, st["hist"], st["S"]):
        h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


y, st = run()
torch.cuda.synchronize()
print(f"== T={T} digest {digest(y, st)}")
with profile(activities=[ProfilerActivity.CUDA]) as p:
    for _ in range(3):
        run()
    torch.cuda.synchronize()
tot = 0.0
for e in p.key_averages():
    if e.device_time_total > 0 and e.count >= 3 and e.key.startswith("_"):
        print(f"   {e.key[:40]:40s} {e.device_time_total / e.count / 1000:8.3f} ms/call")
        tot += e.device_time_total / e.count / 1000
print(f"   total {tot:.3f} ms/layer (x32 = {tot * 32:.0f} ms)")
