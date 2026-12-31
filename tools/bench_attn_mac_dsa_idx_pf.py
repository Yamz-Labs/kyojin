"""Mac DSA prefill indexer sub-op microbench (NoPE-form stages of graph/kpool_block): ms per layer for a chunk of T rows over S keys pooled by kp, top n_top blocks.
  python tools/bench_attn_mac_dsa_idx_pf.py --T 2048 --S 8192 --H 32 --d 128 --kp 4 --ntop 512 --D 6144 --qr 2048"""
import argparse, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx
from kyojin_core.graph import kpool_plan as KPL
from kyojin_core.graph.ops import get_ops
from kyojin_core.backends.mlx_mla import _dsa_ids


def tm(f, n=3):
    mx.eval(f())
    t = time.perf_counter()
    for _ in range(n):
        mx.eval(f())
    return (time.perf_counter() - t) / n * 1e3


def main():
    ap = argparse.ArgumentParser()
    for k, v in dict(T=2048, S=8192, H=32, d=128, kp=4, ntop=512, D=6144, qr=2048).items():
        ap.add_argument("--" + k, type=int, default=v)
    a = ap.parse_args()
    T, S, H, d, kp, nt = a.T, a.S, a.H, a.d, a.kp, a.ntop
    P = S // kp
    mx.random.seed(2)
    cur = mx.random.normal((T, a.D)).astype(mx.float16)
    qa = mx.random.normal((T, a.qr)).astype(mx.float16)
    wq = (mx.random.normal((H * d, a.qr)) * 0.02).astype(mx.float16)
    wp = (mx.random.normal((H, a.D)) * 0.02).astype(mx.float16)
    pk = mx.random.normal((P, d))
    pos = mx.arange(S - T, S, dtype=mx.int32)
    gend = mx.arange(P, dtype=mx.int32) * kp + (kp - 1)
    col = mx.arange(S, dtype=mx.int32)
    rws = mx.compile(lambda s, w: KPL.block_scores(get_ops("mlx"), s, w, d ** -0.5))
    iq = (qa @ wq.T).astype(mx.float32).reshape(T, H, d)
    wt = (cur @ wp.T).astype(mx.float32) * H ** -0.5
    mx.eval(iq, wt, pk)
    print(f"DSA prefill indexer T{T} S{S} H{H} d{d} kp{kp} P{P} ntop{nt} (GLM-form), ms/layer:")
    print(f"  proj iq+wt        {tm(lambda: ((qa @ wq.T).astype(mx.float32), (cur @ wp.T).astype(mx.float32))):.2f}")
    sc = rws(iq @ pk.T, wt)
    print(f"  scores matmul+rws {tm(lambda: rws(iq @ pk.T, wt)):.2f}   (matmul {tm(lambda: iq @ pk.T):.2f})")
    sc = mx.where(gend[None] <= pos[:, None], sc, -mx.inf)
    mx.eval(sc)
    print(f"  argpartition      {tm(lambda: mx.argpartition(-sc, kth=nt - 1, axis=1)[:, :nt]):.2f}")
    order = mx.argpartition(-sc, kth=nt - 1, axis=1)[:, :nt]
    take = mx.isfinite(mx.take_along_axis(sc, order, axis=1))
    print(f"  put_along+take+mask [T,S] {tm(lambda: mx.take(mx.put_along_axis(mx.zeros(sc.shape, dtype=mx.bool_), order, take, axis=1), mx.minimum(col // kp, P - 1), axis=1)):.2f}")
    vis = mx.take(mx.put_along_axis(mx.zeros(sc.shape, dtype=mx.bool_), order, take, axis=1), mx.minimum(col // kp, P - 1), axis=1)
    mx.eval(vis)
    print(f"  _dsa_ids (cumsum compaction, host max) {tm(lambda: _dsa_ids(vis)):.2f}")
    print(f"  topk sort alt: mx.topk {tm(lambda: mx.topk(sc, nt, axis=1)):.2f}")
    from kyojin_core.ext.mlx import idx_scores16 as I16
    f = lambda: I16.scores(iq, pk, wt, d)
    print(f"  fp16 matmul + H-reduce scores {tm(f):.2f}   (fp32 stock {tm(lambda: rws(iq @ pk.T, wt)):.2f})")
    ref, got = rws(iq @ pk.T, wt), f()
    vis_ = gend[None] <= pos[:, None]
    r2, g2 = mx.where(vis_, ref, -mx.inf), mx.where(vis_, got, -mx.inf)
    print("    max rel score err:", float(mx.abs(got - ref).max() / mx.abs(ref).max()))
    tr = mx.argpartition(-r2, kth=nt - 1, axis=1)[:, :nt]
    tg = mx.argpartition(-g2, kth=nt - 1, axis=1)[:, :nt]
    mr = mx.put_along_axis(mx.zeros(ref.shape, dtype=mx.bool_), tr, mx.isfinite(mx.take_along_axis(r2, tr, axis=1)), axis=1)
    mg = mx.put_along_axis(mx.zeros(ref.shape, dtype=mx.bool_), tg, mx.isfinite(mx.take_along_axis(g2, tg, axis=1)), axis=1)
    print("    top-%d set overlap with fp32: %.4f   (min row %.4f)" % (nt, float((mr & mg).sum() / mr.sum()), float(((mr & mg).sum(axis=1) / mx.maximum(mr.sum(axis=1), 1)).min())))

if __name__ == "__main__":
    main()
