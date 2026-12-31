"""Mac microbench of the absorbed-MLA decode core (mla_decode_vec, kind 0 full causal): ms/layer-call vs the byte floor (ctx * D * bytes of the shared latent row read once, BW GB/s).
  python tools/bench_attn_mac_mla.py --heads 64 --T 1,4 --ctx 1024,8192,32768,131072 --dtype f16"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
from kyojin_core.ext.mlx import mla_decode_vec as MV
from kyojin_core.ext.mlx import mla_dec_nax as MN


def stock(qa, qp, buf, off, scale):   # op-by-op core (scores, rope scores, mask, softmax, P @ V)
    L, C = qa.shape[2], buf.shape[2]
    k = buf[:, :, :, :512].astype(mx.float32)
    s = (qa.astype(mx.float32) @ k.swapaxes(-1, -2) + qp.astype(mx.float32) @ buf[:, :, :, 512:576].astype(mx.float32).swapaxes(-1, -2)) * scale
    ok = mx.arange(C)[None, :] <= (off[0] + mx.arange(L))[:, None]
    p = mx.softmax(mx.where(ok, s, -mx.inf), axis=-1)
    return p @ k


def timeit(f, n, k=8):   # k independent calls per eval: amortises the eval round trip like a layer stack does
    for _ in range(2):
        mx.eval([f() for _ in range(k)])
    mx.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        mx.eval([f() for _ in range(k)])
    return (time.perf_counter() - t) / n / k * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", type=int, default=64)
    ap.add_argument("--T", default="1")
    ap.add_argument("--ctx", default="8192")
    ap.add_argument("--dtype", default="f16")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--bw", type=float, default=1066.0)
    ap.add_argument("--stock", type=int, default=1)
    ap.add_argument("--split", type=int, default=-1, help="key chunks per (head,row): -1 auto, 1 off")
    a = ap.parse_args()
    MV.SPLIT = a.split
    dt = {"f16": mx.float16, "f32": mx.float32}[a.dtype]
    bpe = 2 if a.dtype == "f16" else 4
    print(f"MLA decode H{a.heads} {a.dtype}: ms/call vec | stock | floor | vec %floor | maxdiff")
    for T in map(int, a.T.split(",")):
        for ctx in map(int, a.ctx.split(",")):
            mx.random.seed(1)
            buf = mx.random.normal((1, 1, ctx + 8, 576)).astype(dt)
            qa = mx.random.normal((1, a.heads, T, 512)).astype(dt)
            qp = mx.random.normal((1, a.heads, T, 64)).astype(dt)
            off = mx.array([ctx - T], dtype=mx.int32)
            sc = 576 ** -0.5
            mx.eval(buf, qa, qp)
            fv = mx.compile(lambda a, b, c, o: MV.attend(a, b, c, o, 0, None, None, sc, 0))
            v = lambda: fv(qa, qp, buf, off)
            ms = timeit(v, a.iters)
            fn = mx.compile(lambda a, b, c, o: MN.attend(a, b, c, o, None, sc))
            nx = lambda: fn(qa, qp, buf, off)
            msn = timeit(nx, a.iters)
            dn = float(mx.abs(nx().astype(mx.float32) - stock(qa, qp, buf, off, sc)).max()) if ctx <= 32768 else float('nan')
            ms0 = timeit(lambda: stock(qa, qp, buf, off, sc), a.iters) if a.stock and ctx <= 32768 else float("nan")
            d = float(mx.abs(v().astype(mx.float32) - stock(qa, qp, buf, off, sc)).max()) if ctx <= 32768 else float("nan")
            fl = ctx * 576 * bpe / (a.bw * 1e9) * 1e3
            print(f"T{T} ctx{ctx}: {ms:.3f} | {ms0:.3f} | {fl:.4f} | {100 * fl / ms:.1f}% | {d:.1e} || nax {msn:.3f} ms {100 * fl / msn:.1f}% diff {dn:.1e}", flush=True)


if __name__ == "__main__":
    main()
