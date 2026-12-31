"""Mac DSA / indexer-layer prefill attention (mla_flash_pf.attend: latent 512 + rope 64, sinks, per-row key lists): ms vs FLOPs (2*W*H*(576+512) per row) and TF/s.
  python tools/bench_attn_mac_dsa_pf.py --H 64 --T 2048 --S 8192 --W 512,1024,2048"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
from kyojin_core.ext.mlx import mla_flash_pf as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--S", type=int, default=8192)
    ap.add_argument("--W", default="512,1024,2048")
    ap.add_argument("--iters", type=int, default=4)
    a = ap.parse_args()
    H, T, S = a.H, a.T, a.S
    print(f"dsa pf attend H{H} T{T} S{S} (queries = last T rows): W | ms | TF/s (live keys)")
    mx.random.seed(3)
    qa = mx.random.normal((1, H, T, 512)).astype(mx.float16)
    qpe = mx.random.normal((1, H, T, 64)).astype(mx.float16)
    rows = mx.random.normal((1, 1, S, 576)).astype(mx.float16)
    sk = mx.random.normal((H,)).astype(mx.float32)
    for W in map(int, a.W.split(",")):
        cap = S - T
        ids = mx.sort(mx.random.randint(0, max(1, cap), (1, T, W)).astype(mx.int32), axis=-1)
        mx.eval(qa, qpe, rows, ids)
        assert F.supported(qa, qpe, rows, ids, sk)
        f = lambda: F.attend(qa, qpe, rows, ids, 0.05, sk)
        mx.eval(f())
        t = time.perf_counter()
        for _ in range(a.iters):
            mx.eval(f())
        ms = (time.perf_counter() - t) / a.iters * 1e3
        print(f"W{W} | {ms:.2f} | {2 * W * T * H * 1088 / ms / 1e9:.1f}", flush=True)


if __name__ == "__main__":
    main()
