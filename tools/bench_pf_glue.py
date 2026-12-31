"""Synthetic-shape microbench of the Mac PREFILL glue ops (no model load). Run under gpulock mac.
usage: python tools/bench_pf_glue.py depth_mix [T=8192] [D=2304]
Prints ms per call, effective GB/s and % of the copy ceiling (1052 GB/s, MAC-ROOF)."""
import sys
import time

import mlx.core as mx

CEIL = 1052.0


def timeit(fn, n=5):
    mx.eval(fn()); mx.synchronize()
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(n):
            y = fn()
        mx.eval(y); mx.synchronize()
        best = min(best, (time.perf_counter() - t0) / n * 1e3)
    return best


def cold(make, fn, nbytes_set, budget=2e9):
    """rotate over enough distinct input sets that the working set is far above the system cache (cold DRAM traffic like a layer chain);
    every output is kept and evaluated (mlx drops unevaluated results)"""
    k = max(2, int(budget // max(nbytes_set, 1)))
    sets = [make() for _ in range(k)]
    mx.eval([a for t in sets for a in t]); mx.synchronize()
    best = 1e9
    for _ in range(4):
        t0 = time.perf_counter()
        outs = [fn(*t) for t in sets]
        mx.eval(outs); mx.synchronize()
        best = min(best, (time.perf_counter() - t0) / k * 1e3)
        del outs
    return best


def line(name, ms, nbytes):
    gbs = nbytes / (ms * 1e-3) / 1e9
    print(f"{name:44s} {ms:8.3f} ms  {gbs:7.1f} GB/s  {100 * gbs / CEIL:5.1f}% ceiling  floor {nbytes / CEIL / 1e6:.3f} ms", flush=True)


def depth_mix(T, D):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.ext.mlx import depth_mix_metal as dm
    be = MLXBackend.__new__(MLXBackend)
    for n in (3, 6, 9):
        for nq in (1, 3):
            states = [mx.random.normal((T, D)).astype(mx.bfloat16) for _ in range(n)]
            q = mx.random.normal((nq, D)).astype(mx.bfloat16)
            mx.eval(states + [q])
            byts = n * T * D * 2 + T * nq * D * 4
            ref = None

            def fb():
                return be.depth_mix(*states, n_query=nq, eps=1e-6, query=q) if T > 2048 else None
            if T > 2048:
                ms = timeit(fb); line(f"depth_mix n{n} nq{nq} (dispatch T={T})", ms, byts)
                ref = fb()
            f = lambda: dm.depth_mix_rows(states, q, D, 1e-6)
            ms = timeit(f); line(f"depth_mix n{n} nq{nq} fused kernel", ms, byts)
            if ref is not None:
                r = mx.stack(list(ref), 0) if nq > 1 else ref
                o = f()
                o = mx.moveaxis(o, 1, 0) if nq > 1 else o[:, 0]
                print("   max|diff| vs dispatch", float(mx.max(mx.abs(o - r)).item()))


def sigmoid_gate(T, D):
    from kyojin_core.backends import mlx_hc_moe_ops as H
    for W in (D, 32768, 8192):
        for dx, dg in ((mx.float16, mx.float16), (mx.float32, mx.float16), (mx.float32, mx.float32), (mx.bfloat16, mx.bfloat16)):
            byts = T * W * (dx.size * 2 + dg.size)
            mk = lambda: (mx.random.normal((T, W)).astype(dx), mx.random.normal((T, W)).astype(dg))
            for rs in (False, True):
                if rs and dx != dg:
                    continue
                e = cold(mk, lambda a, b: H._sg_eager(a, b, rs), byts); line(f"sigmoid_gate W{W} {str(dx)[9:]}/{str(dg)[9:]} rs{int(rs)} eager", e, byts)
                f = cold(mk, lambda a, b: H.sigmoid_gate(a, b, rs), byts); line(f"sigmoid_gate W{W} {str(dx)[9:]}/{str(dg)[9:]} rs{int(rs)} fused", f, byts)
                a, b = mk()
                print("   bitwise", bool(mx.array_equal(H._sg_eager(a, b, rs), H.sigmoid_gate(a, b, rs)).item()))


if __name__ == "__main__":
    what = sys.argv[1]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 8192
    D = int(sys.argv[3]) if len(sys.argv) > 3 else 2304
    globals()[what](T, D)
