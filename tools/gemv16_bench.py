"""gemv16 sweep: stock MLX `x @ w.T` vs ext/mlx/gemv16 (TPG x RT variants) on dense 16-bit [N, K] weights, R = 1..8 rows.
Each cell is a compiled chain over distinct weight copies (>= ~400 MB in total, so the SLC does not serve repeats), output fed to the next input
(the dependent shape of a decode step). Prints us / GEMV and GB/s, plus max relative error vs an fp32 reference for stock and gemv16.
usage: python tools/gemv16_bench.py [--shapes N:K,...] [--rows 1,2,4,8] [--dtype f16|bf16] [--json OUT]"""
import argparse, json, time

import mlx.core as mx

from kyojin_core.ext.mlx import gemv16 as G

INK2 = "3072:2304,2304:3072,1024:2304,384:2304,24:2304,8600:2304,6144:2304,2048:2304"
GENERIC = "4096:4096,1024:4096,512:4096,14336:4096,4096:14336,5120:5120,8192:5120,128:2304,256:4096"
VARIANTS = [(32, 1), (32, 2), (64, 1), (64, 2), (128, 1), (128, 2), (256, 1), (256, 2), (512, 1), (512, 2)]


def chain(Ws, R, K, fn, dt):
    def f(x):
        for W in Ws:
            y = fn(x, W)
            N = y.shape[1]
            x = (y[:, :K] if N >= K else mx.pad(y, [(0, 0), (0, K - N)])) * 1e-2
        return x
    cf = mx.compile(f)
    x = (mx.random.normal((R, K)) * 0.1).astype(dt)
    mx.eval(x)
    for _ in range(2):
        mx.eval(cf(x))
    it, ts = 10, []
    for _ in range(3):                                   # median of 3 timed blocks
        a = time.perf_counter()
        for _ in range(it):
            x = cf(x)
        mx.eval(x)
        ts.append((time.perf_counter() - a) / it / len(Ws))
    return sorted(ts)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=INK2 + "," + GENERIC)
    ap.add_argument("--rows", default="1,2,4,8")
    ap.add_argument("--dtype", default="f16")
    ap.add_argument("--json", default="")
    ap.add_argument("--variants", default="", help="TPGxRT,... (default: built-in list)")
    a = ap.parse_args()
    global VARIANTS
    if a.variants:
        VARIANTS = [tuple(map(int, v.split("x"))) for v in a.variants.split(",")]
    dt = mx.float16 if a.dtype == "f16" else mx.bfloat16
    out = []
    for s in a.shapes.split(","):
        N, K = map(int, s.split(":"))
        mb = N * K * 2 / 1e6
        L = max(4, min(48, int(400 / mb) + 1))
        Ws = [(mx.random.normal((N, K)) * 0.05).astype(dt) for _ in range(L)]
        mx.eval(Ws)
        xr = (mx.random.normal((8, K)) * 0.5).astype(dt)
        ref = xr.astype(mx.float32) @ Ws[0].astype(mx.float32).T
        e_st = float(mx.max(mx.abs((xr @ Ws[0].T).astype(mx.float32) - ref)) / mx.max(mx.abs(ref)))
        for R in map(int, a.rows.split(",")):
            t0 = chain(Ws, R, K, lambda x, W: x @ W.T, dt)
            row = {"N": N, "K": K, "MB": round(mb, 2), "R": R, "stock_us": round(t0 * 1e6, 2), "stock_gbs": round(mb * 1e-3 / t0, 1), "err_stock": e_st}
            best = (float("inf"), 0, 0)
            for tpg, rt in VARIANTS:
                t = chain(Ws, R, K, lambda x, W: G.gemv(x, W, tpg, rt), dt)
                row[f"{tpg}x{rt}"] = round(t * 1e6, 2)
                if best is None or t < best[0]:
                    best = (t, tpg, rt)
            e_g = float(mx.max(mx.abs(G.gemv(xr, Ws[0], best[1], best[2]).astype(mx.float32) - ref)) / mx.max(mx.abs(ref)))
            row.update(best_us=round(best[0] * 1e6, 2), best=f"{best[1]}x{best[2]}", best_gbs=round(mb * 1e-3 / best[0], 1), err_g16=e_g,
                       speedup=round(t0 / best[0], 3))
            out.append(row)
            print(f"[{N:6d} x {K:6d}] {mb:7.1f} MB R={R}: stock {row['stock_us']:8.1f} us {row['stock_gbs']:6.0f} GB/s | best {row['best']:>7s} "
                  f"{row['best_us']:8.1f} us {row['best_gbs']:6.0f} GB/s x{row['speedup']:.2f} | err stock {e_st:.1e} g16 {e_g:.1e} | "
                  + " ".join(f"{tpg}x{rt}:{row[f'{tpg}x{rt}']:.1f}" for tpg, rt in VARIANTS), flush=True)
        del Ws
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
