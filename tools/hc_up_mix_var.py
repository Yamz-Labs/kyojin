"""hc_up_mix NBUF 2 vs 1 in chain-like conditions (x just written by a 33.5 MB copy, dirty L2), Qwen4 shape T=2048, no model load.

usage: python tools/hc_up_mix_var.py [T=2048] [D=2048] [rank=256]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from kyojin_core.ext.hc_fn import hc_up_mix_hip as HUM  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
D = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
RANK = int(sys.argv[3]) if len(sys.argv) > 3 else 256
HC = 4
g = torch.Generator(device="cuda").manual_seed(5)
r = lambda *s, sc=1.0: (torch.randn(*s, device="cuda", generator=g) * sc).half()  # noqa: E731
x = r(T, HC, D)
x0 = r(T, HC, D)
t16 = r(T, RANK, sc=0.5)
up = r(HC * D, RANK, sc=0.02)
rs = torch.rand(T * HC, device="cuda", generator=g)
nw = (1.0 + 0.1 * torch.randn(HC * D, device="cuda", generator=g)).float()
inv = 1.0 / HC
res = {}
for nbuf in (2, 1):
    out = HUM.hc_up_mix(t16, up, x, rs, nw, inv, nbuf=nbuf)
    torch.cuda.synchronize()
    ts, tb = [], []
    for _ in range(20):
        x.copy_(x0)
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        o = HUM.hc_up_mix(t16, up, x, rs, nw, inv, nbuf=nbuf)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(20):
        x.copy_(x0)
        o = HUM.hc_up_mix(t16, up, x, rs, nw, inv, nbuf=nbuf)
    e1.record()
    torch.cuda.synchronize()
    tb = e0.elapsed_time(e1) / 20
    res[nbuf] = (o, sum(ts) / len(ts), min(ts), tb)
    print(f"nbuf={nbuf} up mean {sum(ts)/len(ts):.3f} min {min(ts):.3f} batch(with copy) {tb:.3f}", flush=True)
print("bit-identical nbuf1 vs nbuf2:", torch.equal(res[1][0], res[2][0]), flush=True)
