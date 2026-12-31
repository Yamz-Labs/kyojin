"""Mac prefill SDPA sweep: mx.fast.scaled_dot_product_attention causal, TF/s of the causal FLOPs (2*T*(2S-T+1)/2*H*(Dk+Dv)) per (Dk, Dv, kv heads). Finds head dims that fall off the fused NAX kernel.
  python tools/bench_attn_mac_sdpa_pf.py --H 32 --T 2048 --S 8192 --dims 128:128,192:128,192:192,256:256,576:512 --kvh 1,32"""
import argparse, time
import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=32)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--S", type=int, default=8192)
    ap.add_argument("--dims", default="128:128,192:128,192:192,256:256,576:512")
    ap.add_argument("--kvh", default="1,32")
    ap.add_argument("--iters", type=int, default=4)
    a = ap.parse_args()
    H, T, S = a.H, a.T, a.S
    print(f"sdpa prefill causal H{H} T{T} S{S} f16: Dk:Dv kvh | ms | TF/s")
    for d in a.dims.split(","):
        dk, dv = map(int, d.split(":"))
        for kvh in map(int, a.kvh.split(",")):
            if H % kvh:
                continue
            q = mx.random.normal((1, H, T, dk)).astype(mx.float16)
            k = mx.random.normal((1, kvh, S, dk)).astype(mx.float16)
            v = mx.random.normal((1, kvh, S, dv)).astype(mx.float16)
            f = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=dk ** -0.5, mask="causal")
            mx.eval(f(), q, k, v)
            t = time.perf_counter()
            for _ in range(a.iters):
                mx.eval(f())
            ms = (time.perf_counter() - t) / a.iters * 1e3
            fl = 2 * (T * (S - T) + T * (T + 1) / 2) * H * (dk + dv)
            print(f"{dk}:{dv} kvh{kvh} | {ms:.2f} | {fl / ms / 1e9:.1f}", flush=True)


if __name__ == "__main__":
    main()
