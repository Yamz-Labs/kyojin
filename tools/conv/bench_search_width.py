"""Wall-clock per tile and reconstruction error of the trellis search at several widths (Gaussian tiles = a rotated expert).
usage: python bench_search_width.py [tiles] [K,K] [widths]"""
import importlib.util, sys, time
from pathlib import Path
import numpy as np
import mlx.core as mx

here = Path(__file__).resolve().parents[2] / "tools" / "conv" / "vendor" / "conv_viterbi.py"
spec = importlib.util.spec_from_file_location("conv_viterbi_local", here)
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)

n = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
Ks = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "2,3").split(",")]
widths = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "1,0.5,0.25,0.125").split(",")]
x = np.random.default_rng(0).standard_normal((n, 256)).astype(np.float32)
for K in Ks:
    base = None
    for wd in widths:
        V.CFG["width"] = wd
        V.quantize_tiles(x[:64], K)                       # warm-up / compile
        t = time.perf_counter(); wq, idx = V.quantize_tiles(x, K); mx.eval(wq); dt = time.perf_counter() - t
        err = float(np.mean((np.array(wq) - x) ** 2))
        if base is None: base = (dt, err)
        print(f"K={K} width={wd:<6} {dt / n * 1e3:8.3f} ms/tile {n / dt:9.0f} tiles/s speedup {base[0] / dt:5.2f}x mse {err:.5f} ratio {err / base[1]:.4f}", flush=True)
