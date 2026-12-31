"""Mac GDN decode LAYER microbench (R rows): in-projections (qkv, z, b, a) + fused_step + out_proj with 4-bit quantized weights at Q35-class dims, chained over L layers:
us/layer for (A) 4 separate quantized matmuls, (B) ONE concatenated in-projection matmul, (C) the fused_step alone, (D) projections alone, vs the weight-byte floor.
  python tools/bench_attn_mac_gdn_layer.py --D 2048 --hk 16 --hv 32 --layers 30 --R 1,4
--exl3 BITS: the whole layer of one row on trellis weights (mixer AND gated MLP, --ff wide, dense b | a beside the group), by turns in one process: every add + norm in its own
launch, against the folds of graph/lazy_fold, all or one kind of site. A fold timed on the MLP alone misses the readers a norm has in the mixer: a launch that starts beside a
long one and one that waits for it differ by a barrier, which only the chain shows.
  python tools/bench_attn_mac_gdn_layer.py --exl3 4 --cb mul1 --D 5120 --hk 16 --hv 48 --ff 17408 --layers 8"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
from kyojin_core.ext.mlx import gdn_fuse as G


def qw(o, i, bits=4, gs=64):
    w = (mx.random.normal((o, i)) * 0.02).astype(mx.bfloat16)
    q, s, b = mx.quantize(w, group_size=gs, bits=bits)
    return q, s, b


def exl3_layers(a):
    import statistics as st
    from types import SimpleNamespace as NS
    from kyojin_core.backends import mlx_gdn_v1 as V
    from kyojin_core.ext.mlx import decfuse as DF, fused_group as FG, gpu_port_glue as GP
    from kyojin_core.ext.mlx.exl3_linear import Exl3Linear
    D, hk, hv, L, h16 = a.D, a.hk, a.hv, a.layers, mx.float16
    C, Z, K = 2 * hk * 128 + hv * 128, hv * 128, a.exl3
    mx.random.seed(1)

    def lin(k, n):
        sign = lambda m: ((mx.random.randint(0, 2, (m,)) * 2 - 1) * 0.01).astype(h16)
        return Exl3Linear(mx.random.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype=mx.int16), sign(k), sign(n), cb=a.cb)
    rnd = lambda *sh: (mx.random.normal(sh) * 0.1).astype(h16)
    layers = [NS(mix=FG.Exl3Group([lin(D, C), lin(D, Z)]), o=lin(Z, D), mlp=FG.Exl3Group([lin(D, a.ff), lin(D, a.ff)]), down=lin(a.ff, D), a=rnd(hv, D), b=rnd(hv, D), cache={},
                 S=mx.random.normal((1, hv, 128, 128)) * 0.1) for _ in range(L)]
    norm, cw, A, dtb, nw, cs, x = NS(weight=mx.ones((D,), dtype=h16), eps=1e-6), rnd(C, 4), mx.random.normal((hv,)), rnd(hv), mx.ones((128,), dtype=h16), rnd(1, 3, C), rnd(1, D)

    def step(arm):
        """arm: "own" | "all" | "mixer" (only the norm the mixer reads is folded) | "mlp" | "stored" ("all", but b | a reads the norm from memory: a barrier more) """
        def seam(y, r, to):
            return DF.add_rms(y, r, norm) if arm in ("all", "stored", to) else GP.add_rmsnorm(y, r, norm.weight, norm.eps)
        r, n, sts = x, x, []
        for q in range(2 * L):
            l = layers[q % L]
            (m, z), (aa, b) = l.mix.fused(n), V._ba(l.cache, n if arm != "stored" else n.reshape(1, -1), l.b, l.a)
            o, _, S = G.fused_step(m[None], z.reshape(1, 1, hv, 128), aa[None], b[None], cs, l.S, cw, A, dtb, nw, 1e-6, hk, hv)[:3]
            r, n = seam(l.o(o.reshape(1, -1)), r, "mlp")
            r, n = seam(l.down(l.mlp.glu(n)), r, "mixer")
            sts.append(S)
        return [r, n, *sts]
    arms, T = a.arms.split(","), {}
    ref = None
    for arm in arms:
        y = step(arm); mx.eval(y); mx.eval(step(arm))
        ref = y[0] if ref is None else ref
        assert mx.array_equal(y[0], ref).item(), f"{arm}: not the bits of {arms[0]}"
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.seconds or len(T) < len(arms):
        for arm in (arms, arms[::-1])[len(T.get(arms[0], ())) % 2]:
            y = step(arm)
            t = time.perf_counter(); mx.eval(y); T.setdefault(arm, []).append((time.perf_counter() - t) / (2 * L) * 1e6)
    for arm in arms:
        d = [100 * (p / q - 1) for p, q in zip(T[arm], T[arms[0]])]
        print(f"{a.cb} {K} bit D{D} ff{a.ff} {arm:6s} min {min(T[arm]):7.2f}  med {st.median(T[arm]):7.2f} us/layer  vs {arms[0]} {st.median(d):+.2f} %, faster in {sum(v < 0 for v in d)} of {len(d)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exl3", type=int, default=0)
    ap.add_argument("--cb", default="mul1")
    ap.add_argument("--ff", type=int, default=17408)
    ap.add_argument("--arms", default="own,all,stored,mixer,mlp")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--D", type=int, default=2048)
    ap.add_argument("--hk", type=int, default=16)
    ap.add_argument("--hv", type=int, default=32)
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--R", default="1,4")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--bw", type=float, default=1066.0)
    a = ap.parse_args()
    if a.exl3:
        return exl3_layers(a)
    D, hk, hv, L, bits = a.D, a.hk, a.hv, a.layers, a.bits
    C = 2 * hk * 128 + hv * 128
    Z = hv * 128
    mx.random.seed(1)
    layers = []
    for _ in range(L):
        wqkv, wz, wb, wa, wo = qw(C, D, bits), qw(Z, D, bits), qw(hv, D, bits), qw(hv, D, bits), qw(D, Z, bits)
        cat = tuple(mx.concatenate([x[i] for x in (wqkv, wz, wb, wa)], 0) for i in range(3))
        layers.append(dict(qkv=wqkv, z=wz, b=wb, a=wa, o=wo, cat=cat, st=mx.random.normal((1, hv, 128, 128)) * 0.1))
    cw, A, dtb, nw = (mx.random.normal((C, 4)) * 0.1).astype(mx.bfloat16), mx.random.normal((hv,)), mx.random.normal((hv,)).astype(mx.bfloat16), mx.ones((128,), dtype=mx.bfloat16)
    cs = mx.random.normal((1, 3, C)).astype(mx.bfloat16)
    mm = lambda x, w: mx.quantized_matmul(x, w[0], w[1], w[2], transpose=True, group_size=64, bits=bits)
    byt = sum(l[k][0].nbytes + l[k][1].nbytes + l[k][2].nbytes for l in layers[:1] for k in ("qkv", "z", "b", "a", "o"))
    print(f"GDN layer D{D} Hk{hk} Hv{hv} {bits}bit {L} layers: weight bytes/layer {byt / 1e6:.1f} MB -> floor {byt / (a.bw * 1e9) * 1e6:.1f} us (+ state {2 * hv * 65536 / (a.bw * 1e9) * 1e6:.1f} us)")
    for R in map(int, a.R.split(",")):
        x = mx.random.normal((R, D)).astype(mx.bfloat16)

        def run(mode):
            h, sts = x, []
            for l in layers:
                if mode == "A":
                    qkv, z, b, aa = mm(h, l["qkv"]), mm(h, l["z"]), mm(h, l["b"]), mm(h, l["a"])
                elif mode in ("B", "D"):
                    y = mm(h, l["cat"])
                    qkv, z, b, aa = y[:, :C], y[:, C:C + Z], y[:, C + Z:C + Z + hv], y[:, C + Z + hv:]
                else:
                    qkv, z, b, aa = mx.zeros((R, C), dtype=mx.bfloat16), mx.zeros((R, Z), dtype=mx.bfloat16), mx.zeros((R, hv), dtype=mx.bfloat16), mx.zeros((R, hv), dtype=mx.bfloat16)
                if mode == "D":
                    o = qkv[:, :D] + 0
                    s2 = l["st"]
                else:
                    o, _, s2 = G.fused_step(qkv[None], z.reshape(1, R, hv, 128), aa[None], b[None], cs, l["st"], cw, A, dtb, nw, 1e-6, hk, hv)[:3]
                    o = o.reshape(R, -1)
                h = mm(o, l["o"]) + h if mode != "D" else h + o[:, :D]
                sts.append(s2)
            mx.eval(h, *sts)
        for mode, name in (("A", "4 qmm + step + out"), ("B", "1 cat qmm + step + out"), ("C", "step + out only"), ("D", "in-proj (cat) only")):
            run(mode); run(mode)
            t = time.perf_counter()
            for _ in range(4):
                run(mode)
            print(f"R{R} {name}: {(time.perf_counter() - t) / 4 / L * 1e6:.1f} us/layer", flush=True)


if __name__ == "__main__":
    main()
