"""Cost of M rows over the cost of one row, for the products of a speculative round / a multi-user step: the weights are read once, so 2..64 rows should cost
little more than one. Runs the SERVED linears and expert blocks (whatever route the common policy picks) on synthetic weights at real shapes, on MLX, CUDA or ROCm.

  <lock> python tools/few_rows_bench.py [--dense nvfp4,mxfp4,exl3k4] [--experts nvfp4,mxfp4] [--shapes 5120x17408,...] [--ms 1,2,4,8,16,32,64]
Prints per case the time of every M in us, then the ratios t(M) / t(1). Weights rotate over --mib of distinct copies, so they stream from memory.
Experts: every row draws its own top-k of E experts, so the bytes grow with M there: the `bytes` line gives that floor (distinct experts of M rows / of one)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np

SHAPES = "5120x17408,17408x5120,5120x5120,2048x4096"                    # K x N: MLP up / down and attention projections of a dense 27-30B, a MoE model's
EXPERTS = (128, 8, 2048, 1024)                                          # E, top-k, hidden, expert width
rng = np.random.default_rng(0)


def fp4_parts(fmt, *lead, k):
    """random e2m1 nibbles + mid-range block scales (e4m3 per 16 | e8m0 per 32) as bytes"""
    q = rng.integers(0, 256, size=(*lead, k // 2), dtype=np.uint8)
    s = rng.integers(0x28, 0x40, size=(*lead, k // 16), dtype=np.uint8) if fmt == "nvfp4" else rng.integers(118, 124, size=(*lead, k // 32), dtype=np.uint8)
    return q, s


def trellis(k, n, bits):
    return rng.integers(-32768, 32767, size=(k // 16, n // 16, 16 * bits), dtype=np.int16), rng.choice([-1.0, 1.0], k).astype(np.float16), rng.choice([-1.0, 1.0], n).astype(np.float16) * np.float16(0.01)


class Mlx:
    name = "mlx"

    def __init__(self):
        import mlx.core as mx
        self.mx = mx
        self.dep = mx.compile(lambda x, y: mx.clip(x + y[:, :1].astype(x.dtype), -4, 4))

    def rows(self, m, k):
        return self.mx.random.normal((m, k), key=self.mx.random.key(1)).astype(self.mx.float16) * 0.1

    def linear(self, fmt, k, n):
        mx = self.mx
        if fmt.startswith("exl3k"):
            from kyojin_core.ext.mlx.exl3_linear import Exl3Linear
            tr, suh, svh = trellis(k, n, int(fmt[5:]))
            lin = Exl3Linear(mx.array(tr), mx.array(suh), mx.array(svh), cb="mul1")
            mx.eval(lin._words)
            return lin, tr.nbytes, lin.route
        from kyojin_core.ext.mlx import foreign_linear as FL, foreign_pack as FP
        q, s = fp4_parts(fmt, n, k=k)
        p = FP.Pack(fmt, n, k, q, meta=s.view(np.uint16) if fmt == "nvfp4" else s, **({"gscale": 0.01} if fmt == "nvfp4" else {}))
        lin = FL.ForeignLinear(p)
        return lin, p.nbytes, lin.dev.route

    def experts(self, fmt, relu2, E, D, F):
        from kyojin_core.backends.mlx_moe_experts import MlxPacked
        from kyojin_core.graph import packed_experts as PX
        mx = self.mx
        up, dn = (PX.PackedExperts(mx.array(q.view("<u4")), mx.array(s), fmt, rows="concat")
                  for q, s in (fp4_parts(fmt, E, F * (1 if relu2 else 2), k=D), fp4_parts(fmt, E, D, k=F)))
        port, kw = MlxPacked(), dict(act="relu2_clamp@8" if relu2 else "silu", gate_up=up, down=dn)
        dt = mx.bfloat16 if relu2 else mx.float16
        return lambda x, sel, w: PX.run(port, x.astype(dt), sel, w, **kw)

    def put(self, a):
        return self.mx.array(a)

    def time(self, calls, x, seconds):
        mx = self.mx

        def chain(reps):
            y = x
            for _ in range(reps):
                for f in calls:
                    y = self.dep(y, f(y))
            mx.eval(y)
        chain(2)
        end, one = time.perf_counter() + seconds / 2, 1e9           # warm: a cold clock doubles the time of a short launch, so it must not size the chain
        while time.perf_counter() < end:
            t = time.perf_counter(); chain(2); one = min(one, (time.perf_counter() - t) / 2)
        reps, best, end = max(1, int(0.03 / one)), 1e9, time.perf_counter() + seconds
        while time.perf_counter() < end:
            t = time.perf_counter(); chain(reps); best = min(best, (time.perf_counter() - t) / reps)
        return best / len(calls) * 1e6


class Torch:
    def __init__(self):
        import torch
        self.t, self.name = torch, "rocm" if getattr(torch.version, "hip", None) else "cuda"
        self.owner = type("Owner", (), {})()

    def rows(self, m, k):
        g = self.t.Generator(device="cuda").manual_seed(1)
        return (self.t.randn(m, k, device="cuda", generator=g) * 0.1).half()

    def linear(self, fmt, k, n):
        t = self.t
        if fmt.startswith("exl3k"):
            from kyojin_core.ext.exl3_linear import LinearEXL3
            tr, suh, svh = (t.from_numpy(a).cuda() for a in trellis(k, n, int(fmt[5:])))
            lin = LinearEXL3(None, k, n, suh=suh, svh=svh, trellis=tr, mul1=t.zeros(1, dtype=t.int32, device="cuda"))
            return lin.forward, tr.nbytes, lambda m: lin.route(m, False, tr.device)
        from kyojin_core.backends import foreign_quant_kernels as FQ
        q, s = (t.from_numpy(a).cuda() for a in fp4_parts(fmt, n, k=k))
        w = type("W", (), {"fmt": fmt, "shape": (n, k)})()
        ent = FQ._state(self.owner)["dense"][(id(w), q.device.index)] = FQ.FqMatrix.of(fmt, n, k, qs=q, meta=s, gs=0.01)

        def route(m):
            from kyojin_core.backends import linear_route as LR
            return LR.route(fmt, m, FQ._GEMV_MAXM, FQ._KQ_GEMV_FN, FQ._fp4_rows.span(ent, q.device))
        return (lambda x, w=w: FQ.linear(self.owner, x, w)), q.nbytes + s.nbytes, route

    def experts(self, fmt, relu2, E, D, F):
        from kyojin_core.backends.modelopt_moe import TorchPacked
        from kyojin_core.graph import packed_experts as PX
        t = self.t
        up, dn = (PX.PackedExperts(t.from_numpy(q).cuda(), t.from_numpy(s).cuda(), fmt, rows="concat")
                  for q, s in (fp4_parts(fmt, E, F * (1 if relu2 else 2), k=D), fp4_parts(fmt, E, D, k=F)))
        port, kw = TorchPacked(), dict(act="relu2_clamp@8" if relu2 else "silu", gate_up=up, down=dn)
        return lambda x, sel, w: PX.run(port, x, sel, w, **kw)

    def put(self, a):
        return self.t.from_numpy(a).cuda()

    def time(self, calls, x, seconds):
        cu = self.t.cuda
        for f in calls + calls:
            f(x)
        cu.synchronize()
        try:                                                         # a captured graph: no host time between the launches
            g = cu.CUDAGraph()
            with warnings.catch_warnings():
                warnings.simplefilter("error")                       # an empty graph (the route left the captured stream) is only a warning
                with cu.graph(g):
                    for f in calls:
                        f(x)
            run = g.replay
        except Exception:  # noqa: BLE001 - a route with a host sync has no graph
            run = lambda: [f(x) for f in calls]
        run(); cu.synchronize()
        a, b, best, end = cu.Event(enable_timing=True), cu.Event(enable_timing=True), 1e9, time.perf_counter() + seconds
        while time.perf_counter() < end:
            a.record(); run(); run(); b.record(); cu.synchronize()
            best = min(best, a.elapsed_time(b) / 2)
        return best / len(calls) * 1e3

    def wall(self, calls, x, seconds):
        """host clock around a synchronized pass: the expert routes include host-driven loops that device events do not see"""
        sync, best = self.t.cuda.synchronize, 1e9
        for f in calls + calls:
            f(x)
        sync()
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            t0 = time.perf_counter()
            for f in calls:
                f(x)
            sync()
            best = min(best, time.perf_counter() - t0)
        return best / len(calls) * 1e6


def table(tag, ms, us, extra=""):
    print(f"{tag:26s} us   " + " ".join(f"{m}:{u:.0f}" for m, u in zip(ms, us)) + extra)
    print(f"{'':26s} /one " + " ".join(f"{m}:{u / us[0]:.2f}" for m, u in zip(ms, us)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="nvfp4,mxfp4,exl3k4"); ap.add_argument("--experts", default="nvfp4,mxfp4")
    ap.add_argument("--shapes", default=SHAPES); ap.add_argument("--ms", default="1,2,4,8,16,32,64")
    ap.add_argument("--mib", type=int, default=400); ap.add_argument("--seconds", type=float, default=0.15); ap.add_argument("--json", default="")
    a = ap.parse_args()
    try:
        import mlx.core  # noqa: F401
        be = Mlx()
    except ImportError:
        be = Torch()
    ms, out = [int(m) for m in a.ms.split(",")], []
    print(f"# {be.name}")
    for fmt in filter(None, a.dense.split(",")):
        for shape in a.shapes.split(","):
            k, n = (int(v) for v in shape.split("x"))
            try:
                first, nb, route = be.linear(fmt, k, n)
                calls = [first] + [be.linear(fmt, k, n)[0] for _ in range(max(2, min(24, a.mib * 2 ** 20 // nb)) - 1)]
                us = [be.time(calls, be.rows(m, k), a.seconds) for m in ms]
            except Exception as e:  # noqa: BLE001 - a format this backend has no dense path for
                print(f"{fmt} {shape} skipped: {type(e).__name__}: {str(e)[:110]}", flush=True)
                continue
            table(f"{fmt} {shape}", ms, us, f"   {nb / us[0] / 1e3:.0f} GB/s at 1; " + " ".join(f"{m}={route(m)}" for m in ms))
            out.append(dict(backend=be.name, fmt=fmt, K=k, N=n, bytes=nb, ms=ms, us=us))
    E, topk, D, F = EXPERTS
    for fmt in filter(None, a.experts.split(",")):
        relu2 = fmt == "mxfp4"                                        # the two served pairs: gated NVFP4, clamped ReLU2 MXFP4
        try:
            layers, us, distinct = [be.experts(fmt, relu2, E, D, F) for _ in range(2)], [], []
            for m in ms:
                picks = [(np.stack([rng.permutation(E)[:topk] for _ in range(m)]).astype(np.int32), np.full((m, topk), 1 / topk, np.float32)) for _ in range(8)]
                distinct.append(np.mean([len(np.unique(s)) for s, _ in picks]) / topk)
                picks = [(be.put(s), be.put(w)) for s, w in picks]
                us.append(getattr(be, "wall", be.time)([lambda x, f=f, p=p: f(x, *p) for p in picks for f in layers], be.rows(m, D), a.seconds))
        except Exception as e:  # noqa: BLE001
            print(f"experts {fmt} skipped: {type(e).__name__}: {str(e)[:110]}", flush=True)
            continue
        table(f"experts {fmt}", ms, us, "   bytes " + " ".join(f"{m}:{d:.1f}" for m, d in zip(ms, distinct)))
        out.append(dict(backend=be.name, fmt="experts-" + fmt, ms=ms, us=us, bytes_ratio=distinct))
    if a.json:
        with open(a.json, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in out)


if __name__ == "__main__":
    main()
