"""Events split of the Qwen4 fp16 prefill hc_residual_gated_mix chain at T=2048 (no model load, < 60 s).

Times, per call: _hc_norm_k (HAS_RES, rs only), hc_down_stream, hc_up_mix, and the gaps between them (host dispatcher);
also standalone per-kernel ms (3x20 min) and host wall per call.
usage: python tools/hc_pair_split.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch  # noqa: E402

from kyojin_core.backends import fastops_triton as FT  # noqa: E402
from kyojin_core.ext.hc_fn import hc_down_hip as HD, hc_up_mix_hip as HUM  # noqa: E402

T, HC, D, R = 2048, 4, 2048, 256
dt = torch.float16
g = torch.Generator(device="cuda").manual_seed(11)
rnd = lambda *s, sc=1.0: (torch.randn(*s, device="cuda", generator=g) * sc).to(dt)  # noqa: E731
xp = rnd(T, HC, D)
post = torch.rand(T, HC, device="cuda", generator=g)
out = rnd(T, D)
norm = (1.0 + 0.1 * torch.randn(HC * D, device="cuda", generator=g)).to(dt)
down, inject = rnd(R, HC * D, sc=0.02), rnd(HC, HC * D, sc=0.02)
up = rnd(HC * D, R, sc=0.02)
kw = dict(hc=HC, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)

marks = []
cur = {"tag": None}


class P:                                    # Triton JITFunction proxy: events around the launch
    def __init__(self, k, tag):
        self.k, self.tag = k, tag

    def __getitem__(self, grid):
        def run(*a, **kw_):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            e0.record()
            r = self.k[grid](*a, **kw_)
            e1.record()
            marks.append((self.tag, e0, e1))
            return r
        return run


def wrap(mod, name, tag):
    real = getattr(mod, name)

    def f(*a, **kw_):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        r = real(*a, **kw_)
        e1.record()
        marks.append((tag, e0, e1))
        return r
    setattr(mod, name, f)
    return real


FT._hc_norm_k = P(FT._hc_norm_k, "norm")
real_down = wrap(HD, "hc_down_stream", "down")
real_up = wrap(HUM, "hc_up_mix", "up")

fn = lambda: FT.hc_residual_gated_mix(xp, post, out, dt, **kw)  # noqa: E731
for _ in range(3):
    fn()
torch.cuda.synchronize()
marks.clear()
t0 = time.perf_counter()
N = 20
for _ in range(N):
    fn()
th = (time.perf_counter() - t0) / N * 1e3
torch.cuda.synchronize()
# per tag GPU event durations and inter-event gaps (stream-serial order)
sums, gaps = {}, {}
prev = None
for tag, e0, e1 in marks:
    sums.setdefault(tag, []).append(e0.elapsed_time(e1))
    if prev is not None and tag == prev:
        gaps.setdefault(tag, []).append(e0.elapsed_time(prev_end) if False else 0)
    prev = tag
print(f"N={N} host wall/call {th:.3f} ms; marks {len(marks)}", flush=True)
for tag, v in sums.items():
    print(f"  {tag:6s} n={len(v):3d} mean {sum(v)/len(v):.3f} ms  sum/iter {sum(v)/len(v):.3f}", flush=True)
# total GPU span per iteration = from first to last event of each iteration
it_spans = []
for i in range(N):
    ms = marks[i * 3:(i + 1) * 3]
    it_spans.append(ms[0][1].elapsed_time(ms[-1][2]))
print(f"  iter GPU span mean {sum(it_spans)/len(it_spans):.3f} ms  min {min(it_spans):.3f} max {max(it_spans):.3f}", flush=True)
# gap down->up and norm->down
gn, gd = [], []
for i in range(N):
    n0, d0, u0 = marks[i * 3][1], marks[i * 3 + 1][1], marks[i * 3 + 2][1]
    n1, d1, u1 = marks[i * 3][2], marks[i * 3 + 1][2], marks[i * 3 + 2][2]
    gd.append(n1.elapsed_time(d0))
    gn.append(d1.elapsed_time(u0))
print(f"  gap norm_end->down_start {sum(gd)/N:.3f} ms, down_end->up_start {sum(gn)/N:.3f} ms", flush=True)


def tms(f, reps=20):
    f()
    torch.cuda.synchronize()
    best = 1e9
    for _ in range(3):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        for _ in range(reps):
            f()
        e1.record()
        torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / reps)
    return best


# standalone pieces (rebuild the inputs the chain uses)
rs_only, nf, n32, grid, meta = FT._hc_norm_bufs(xp[:, :, :].reshape(T, HC, D), D, down, HC, False, dt, skip_nf=True)
n_c = norm.reshape(HC, D).contiguous()
wcat = torch.cat([down, FT._hc_w_dt(inject, dt)])
sn_ok = HD.ok_stream(xp, wcat, HC, R)
print(f"  check ok_stream={sn_ok} skip_nf={meta.get('SKIP_NF')}", flush=True)
t = tms(lambda: FT._hc_norm_k[grid](xp, n_c, nf, n32, D, 1e-6, xp, post.reshape(T, HC).contiguous(), out, HAS_RES=True, **meta))
print(f"  norm standalone {t:.3f} ms", flush=True)
t16, post32 = real_down(xp, wcat, HC, R, n32, FT._hc_nw1(n_c))
t = tms(lambda: real_down(xp, wcat, HC, R, n32, FT._hc_nw1(n_c)))
print(f"  down standalone {t:.3f} ms", flush=True)
u16 = FT._hc_up16(FT._hc_w_dt(up, dt))
t = tms(lambda: real_up(t16, u16, xp, n32, FT._hc_nw1(n_c), 1.0 / HC))
print(f"  up standalone   {t:.3f} ms", flush=True)
