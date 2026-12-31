"""hc_down variants measured in CHAIN conditions (a norm launch right before, dirty L2), T=2048 Qwen4 shape, no model load.

usage: python tools/hc_down_var.py "base:FUSE,BASE" "bm64:FUSE,BM1=64" ... each arg NAME:DEF[,DEF] (FUSE = -DFUSE_NORM=1)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctypes  # noqa: E402

import torch  # noqa: E402

import hc_down_micro as HM  # noqa: E402
from kyojin_core.backends import fastops_triton as FT  # noqa: E402

T, HC, D, R = int(os.environ.get("HCT", "2048")), 4, 2048, 256
dt = torch.float16
g = torch.Generator(device="cuda").manual_seed(11)
rnd = lambda *s, sc=1.0: (torch.randn(*s, device="cuda", generator=g) * sc).to(dt)  # noqa: E731
xp = rnd(T, HC, D)
post = torch.rand(T, HC, device="cuda", generator=g)
out = rnd(T, D)
norm = (1.0 + 0.1 * torch.randn(HC * D, device="cuda", generator=g)).to(dt)
down, inject = rnd(R, HC * D, sc=0.02), rnd(HC, HC * D, sc=0.02)
n_c = norm.reshape(HC, D).contiguous()
wcat = torch.cat([down, FT._hc_w_dt(inject, dt)])
nw1 = FT._hc_nw1(n_c)
src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kyojin_core", "ext", "hc_fn", "hc_down.hip")
K = HC * D
nw1p, rsp = nw1.data_ptr(), 0


def prep(fuse):
    x = torch.empty((T, HC, D), dtype=dt, device="cuda")
    rs_only, nf, n32, grid, meta = FT._hc_norm_bufs(xp, D, down, HC, False, dt, skip_nf=fuse)
    if fuse:
        def norm_run():
            FT._hc_norm_k[grid](x, n_c, nf, n32, D, 1e-6, xp, post.reshape(T, HC).contiguous(), out, HAS_RES=True, **meta)
        buf = x
        rs_p = n32.data_ptr()
    else:
        def norm_run():
            FT._hc_norm_k[grid](x, n_c, nf, n32, D, 1e-6, xp, post.reshape(T, HC).contiguous(), out, HAS_RES=True, **meta)
        buf = nf
        rs_p = 0
    return norm_run, buf, rs_p, grid, meta, n32, x


for arg in sys.argv[1:]:
    name, defs = arg.split(":", 1)
    toks = [t for t in defs.split(",") if t]
    fuse = "FUSE" in toks
    extra = [t if t.startswith("-D") else f"-D{t}" for t in toks if t != "FUSE"]
    bm = next((int(t.split("=")[1]) for t in extra if t.startswith("-DBM1=")), 32)
    lib, mod, fn = HM._build(src, D, HC, R, [f"-DBM1={bm}", *extra, *(["-DFUSE_NORM=1"] if fuse else [])], "cuda")
    norm_run, buf, rs_p, grid, meta, n32, x = prep(fuse)
    t = torch.empty((T, R), dtype=dt, device="cuda")
    p = torch.empty((T, HC), dtype=torch.float32, device="cuda")
    P = ctypes.c_void_p
    args = [P(buf.data_ptr()), P(wcat.data_ptr()), P(t.data_ptr()), P(p.data_ptr()), ctypes.c_int(T), ctypes.c_int(K), P(rs_p), P(nw1p)]
    params = (ctypes.c_void_p * 8)(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream = torch.cuda.current_stream().cuda_stream
    gx, gy = (R + 127) // 128, (T + bm - 1) // bm

    def call():
        assert lib.hipModuleLaunchKernel(fn, gx, gy, 1, 256, 1, 1, 0, stream, params, None) == 0

    norm_run()
    call()
    torch.cuda.synchronize()
    ts, tn = [], []
    for _ in range(20):
        e0, e1, e2 = torch.cuda.Event(True), torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record()
        norm_run()
        e1.record()
        call()
        e2.record()
        torch.cuda.synchronize()
        tn.append(e0.elapsed_time(e1))
        ts.append(e1.elapsed_time(e2))
    # batched (throughput view)
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(20):
        norm_run()
        call()
    e1.record()
    torch.cuda.synchronize()
    print(f"{name:14s} {defs:20s} down mean {sum(ts)/len(ts):.3f} ms (min {min(ts):.3f})  norm {sum(tn)/len(tn):.3f}  pair batched {e0.elapsed_time(e1)/20:.3f}", flush=True)
