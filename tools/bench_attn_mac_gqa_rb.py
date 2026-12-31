"""Mac microbench of the relative-bias + sink GQA decode core (Ink2 class): vec kernel (ks 1 / auto) vs the op-by-op composite, ms per layer-call vs the KV byte floor.
  python tools/bench_attn_mac_gqa_rb.py --nh 18 --nkv 6 --T 1,4 --ctx 1024,8192,32768,131072"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
from kyojin_core.ext.mlx import attn_relbias_sink_vec as V

EXT = 256


def stock(q, k, v, rel, sink, pos, S):
    T, NH, HD = q.shape
    NKV = k.shape[1]
    G = NH // NKV
    kk = mx.repeat(k, G, axis=1).astype(mx.float32)
    vv = mx.repeat(v, G, axis=1).astype(mx.float32)
    s = mx.einsum("thd,shd->ths", q.astype(mx.float32), kk) * HD ** -0.5
    dist = pos[:, None] - mx.arange(S)[None, :]
    bias = mx.take_along_axis(rel, mx.clip(dist, 0, EXT - 1)[:, None, :].astype(mx.int32) + mx.zeros((T, NH, 1), mx.int32), axis=-1)
    s = s + mx.where(((dist >= 0) & (dist < EXT))[:, None, :], bias, 0.0)
    s = mx.where(dist[:, None, :] >= 0, s, -mx.inf)
    p = mx.softmax(mx.concatenate([s, sink[..., None]], -1), axis=-1)[..., :-1]
    return mx.einsum("ths,shd->thd", p, vv).reshape(T, -1)


def timeit(f, n, k=8):
    for _ in range(2):
        mx.eval([f() for _ in range(k)])
    t = time.perf_counter()
    for _ in range(n):
        mx.eval([f() for _ in range(k)])
    return (time.perf_counter() - t) / n / k * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nh", type=int, default=18)
    ap.add_argument("--nkv", type=int, default=6)
    ap.add_argument("--T", default="1")
    ap.add_argument("--ctx", default="8192")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--bw", type=float, default=1066.0)
    ap.add_argument("--iters", type=int, default=3)
    a = ap.parse_args()
    dt = {"bf16": mx.bfloat16, "f16": mx.float16}[a.dtype]
    print(f"relbias+sink GQA nh{a.nh} nkv{a.nkv} hd128 {a.dtype}: ms/call stock | vec ks1 | vec auto | vec ks16 | floor | best %floor | diff")
    for T in map(int, a.T.split(",")):
        for S in map(int, a.ctx.split(",")):
            mx.random.seed(2)
            q = mx.random.normal((T, a.nh, 128)).astype(dt)
            k = mx.random.normal((S, a.nkv, 128)).astype(dt)
            v = mx.random.normal((S, a.nkv, 128)).astype(dt)
            rel = mx.random.normal((T, a.nh, EXT)) * 0.1
            sink = mx.random.normal((T, a.nh))
            pos = mx.arange(S - T, S).astype(mx.float32)
            mx.eval(q, k, v, rel, sink, pos)
            run = lambda ks: (lambda: V.attend(q, k, v, rel, sink, pos, 0.0, EXT, True, 0, ks))
            m0 = timeit(lambda: stock(q, k, v, rel, sink, pos, S), a.iters) if S <= 32768 else float("nan")
            m1, ma, m16 = (timeit(run(x), a.iters) for x in (1, None, 16))
            d = float(mx.abs(run(None)().astype(mx.float32) - stock(q, k, v, rel, sink, pos, S)).max()) if S <= 32768 else float("nan")
            fl = 2 * S * a.nkv * 128 * 2 / (a.bw * 1e9) * 1e3
            print(f"T{T} S{S}: {m0:.3f} | {m1:.3f} | {ma:.3f} | {m16:.3f} | {fl:.4f} | {100 * fl / min(m1, ma, m16):.1f}% | {d:.1e}", flush=True)


if __name__ == "__main__":
    main()
