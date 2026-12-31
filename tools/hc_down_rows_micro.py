"""ROCm micro: down-GEMV rows per block (1|2|4) of hc_gated_mix_dec_q8 on a decode-shaped site (T=1, hc=4, D=2048, R=256), 81 distinct sites per pass.

  python tools/hc_down_rows_micro.py [T] [D] [R]

Checks mix_raw / mixed / inj bitwise across the three row tiles (per-row accumulation order does not depend on the tile), then times the whole
pass (hc_down_inj_q8 + hc_up_mix_q8 per site) with events. Prints us/site and GB/s on the int8 weight bytes.
"""
import sys

import torch

from kyojin_core.backends import fastops_triton as F
from kyojin_core.ext import load_ext

T = int(sys.argv[1]) if len(sys.argv) > 1 else 1
D = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
R = int(sys.argv[3]) if len(sys.argv) > 3 else 256
S, HC = 81, 4
K = HC * D
ext = load_ext()
fn = ext.hc_gated_mix_dec_q8_rows
grp = tuple(ext.hc_q8_group_sizes())
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(0)
sites = []
for _ in range(S):
    down = (torch.randn(R, K, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    up = (torch.randn(K, R, device=dev, generator=g) * 0.05).to(torch.bfloat16)
    inj = (torch.randn(HC, K, device=dev, generator=g) * 0.02).to(torch.bfloat16)
    sites.append(F._hc_q8_weights(down, up, inj, grp))
n32 = torch.randn(T, HC, D, device=dev, generator=g)
mix_raw = torch.empty(T, R, device=dev)
mixed = torch.empty(T, D, device=dev, dtype=torch.bfloat16)
inj_f = torch.empty(T, HC, device=dev)
wbytes = S * ((R + HC) * K + K * R)


def run(rows):
    for q in sites:
        fn(n32, q[0], q[1], q[2], q[3], mix_raw, mixed, inj_f, True, rows)


ref = None
for rows in (4, 2, 1):
    fn(n32, *sites[0], mix_raw, mixed, inj_f, True, rows)
    cur = (mix_raw.clone(), mixed.clone(), inj_f.clone())
    if ref is None:
        ref = cur
    assert all(torch.equal(a, b) for a, b in zip(ref, cur)), f"rows={rows} not bitwise"
print("bitwise 4 == 2 == 1 OK", flush=True)
res = {}
for rep in range(3):                                  # ABAB-style: rotate the order each round
    for rows in ((4, 2, 1) if rep % 2 == 0 else (1, 2, 4)):
        for _ in range(5):
            run(rows)
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(20):
            run(rows)
        b.record()
        torch.cuda.synchronize()
        res.setdefault(rows, []).append(a.elapsed_time(b) / 20)
for rows, v in sorted(res.items(), reverse=True):
    ms = min(v)
    print(f"rows={rows}: {ms:.3f} ms/{S} sites = {ms / S * 1e3:.1f} us/site, {wbytes / ms / 1e6:.0f} GB/s int8 weights (all rounds {[round(x, 3) for x in v]})")
