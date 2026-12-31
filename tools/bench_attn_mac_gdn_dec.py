"""Mac microbench of the fused gated-delta decode step (gdn_fuse.fused_step, R rows): us per layer vs the state-traffic floor (fp32 state read + write at BW GB/s).
  python tools/bench_attn_mac_gdn_dec.py --hk 16 --hv 48 --R 1,4,8 --layers 48"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
from kyojin_core.ext.mlx import gdn_fuse as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hk", type=int, default=16)
    ap.add_argument("--hv", type=int, default=48)
    ap.add_argument("--R", default="1,4,8")
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--bw", type=float, default=1066.0)
    a = ap.parse_args()
    dt = {"bf16": mx.bfloat16, "f16": mx.float16}[a.dtype]
    hk, hv, L = a.hk, a.hv, a.layers
    C = 2 * hk * 128 + hv * 128
    fl = 2 * hv * 128 * 128 * 4 / (a.bw * 1e9) * 1e6
    print(f"GDN decode Hk{hk} Hv{hv} C{C} {a.dtype} {L} layers chained: us/layer | floor us | %floor")
    for R in map(int, a.R.split(",")):
        mx.random.seed(4)
        r = lambda *s: mx.random.normal(s).astype(dt)
        qkv, z, aa, bb, cs = r(1, R, C), r(1, R, hv, 128), r(1, R, hv), r(1, R, hv), r(1, 3, C)
        cw, A, dtb, nw = r(C, 4), mx.random.normal((hv,)), r(hv), mx.ones((128,), dtype=dt)
        states = [mx.random.normal((1, hv, 128, 128)) * 0.1 for _ in range(L)]
        mx.eval(qkv, z, aa, bb, cs, cw, A, dtb, nw, *states)

        def step(sts):
            o, c, ns = None, cs, []
            for s in sts:
                o, c2, s2 = G.fused_step(qkv, z, aa, bb, cs, s, cw, A, dtb, nw, 1e-6, hk, hv)[:3]
                ns.append(s2)
            return o, ns
        for _ in range(2):
            o, states = step(states)
            mx.eval(o, *states)
        t = time.perf_counter()
        for _ in range(5):
            o, states = step(states)
            mx.eval(o, *states)
        us = (time.perf_counter() - t) / 5 / L * 1e6
        print(f"R{R}: {us:.1f} | {fl:.1f} | {100 * fl / us:.1f}%", flush=True)


if __name__ == "__main__":
    main()
