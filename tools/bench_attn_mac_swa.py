"""Mac microbench + parity of the decode attention of attn_swa_pool (window + pool + sink, single kv head) at real shapes: ms per layer-call vs the byte floor.
  python tools/bench_attn_mac_swa.py --heads 64 --hd 512 --window 128 --ratio 128 --T 1,4 --ctx 1024,8192,32768,131072 --layers 43
Runs L layers per step (distinct states), one eval per step. Floor = (ring + pool) fp32 key bytes read once per (layer, row) at BW GB/s (default 1066)."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx

from kyojin_core.backends.mlx_swa_pool import MlxSwaPool
from kyojin_core.ext.mlx import swa_pool_dec as SD


def make_state(be, H, hd, W, ratio, ctx, rd, T, seed):
    k = mx.random.key(seed)
    ks = mx.random.split(k, 6)
    st = {"wk": mx.random.normal((W, hd), key=ks[0]), "wpos": mx.arange(ctx - W, ctx, dtype=mx.int32), "pk": mx.random.normal((ratio, hd), key=ks[1]),
          "ps": mx.random.normal((ratio, hd), key=ks[2]), "pool": mx.random.normal((16384 // ratio + 1 if ctx <= 16384 else ctx // ratio + 2, hd), key=ks[3])}
    return st


def run(args, H, hd, W, ratio, ctx, T, layers, on):
    SD.ENABLE = on
    mx.random.seed(1234)
    be = MlxSwaPool()
    D = 4096
    pos = mx.arange(ctx, ctx + T, dtype=mx.int32)
    q = mx.random.normal((T, H * hd)).astype(mx.float32)
    kv = mx.random.normal((T, hd))
    x = mx.random.normal((T, D))
    ckv, cg = mx.random.normal((hd, D)) * 0.02, mx.random.normal((hd, D)) * 0.02
    ape, nrm = mx.random.normal((ratio, hd)) * 0.1, mx.ones((hd,))
    sinks = mx.random.normal((H,))
    sts = [make_state(be, H, hd, W, ratio, ctx, 64, T, i) for i in range(layers)]
    kw = dict(n_head=H, head_dim=hd, rope_dim=64, window=W, ratio=ratio, eps=1e-6, base=10000.0, sinks=sinks, ckv=ckv, cgate=cg, cape=ape, cnorm=nrm)
    outs0 = None
    def step():
        o = [be.attn_swa_pool(q, kv, x, pos, state=s, **kw) for s in sts]
        mx.eval(o + [v for s in sts for v in s.values()])
        return o
    for _ in range(3):
        o = step()
    mx.synchronize()
    t0 = time.perf_counter()
    n = args.iters
    for _ in range(n):
        step()
    ms = (time.perf_counter() - t0) / n * 1e3
    return ms, o[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--hd", type=int, default=512)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--ratio", type=int, default=128)
    ap.add_argument("--T", default="1")
    ap.add_argument("--ctx", default="8192")
    ap.add_argument("--layers", type=int, default=43)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--bw", type=float, default=1066.0)
    a = ap.parse_args()
    print(f"swa_pool dec H{a.heads} hd{a.hd} W{a.window} ratio{a.ratio} layers {a.layers}: ms/step (all layers) stock | fused | floor | fused %floor | maxdiff")
    for T in map(int, a.T.split(",")):
        for ctx in map(int, a.ctx.split(",")):
            ms0, o0 = run(a, a.heads, a.hd, a.window, a.ratio, ctx, T, a.layers, False)
            ms1, o1 = run(a, a.heads, a.hd, a.window, a.ratio, ctx, T, a.layers, True)
            pool_rows = min(ctx // a.ratio, 16384 // a.ratio + 1) if a.ratio else 0
            by = (a.window + T + pool_rows) * a.hd * 4 * a.layers
            fl = by / (a.bw * 1e9) * 1e3
            d = float(mx.abs(o0 - o1).max())
            print(f"T{T} ctx{ctx}: {ms0:.2f} | {ms1:.2f} | {fl:.3f} | {100 * fl / ms1:.1f}% | {d:.2e}", flush=True)


if __name__ == "__main__":
    main()
