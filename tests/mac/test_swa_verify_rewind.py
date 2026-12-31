"""swa_pool verify blocks (T=4 rows, random keep + rewind_state) vs the stock one-row-at-a-time path, over a stream that crosses ring + pool boundaries.
python tests/mac/test_swa_verify_rewind.py"""
import pytest

import os, random, sys
os.environ.setdefault("KYOJIN_MAC_SPEC", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
pytest.importorskip("mlx")
import mlx.core as mx
from kyojin_core.backends import mlx_swa_pool as M
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import rewind_state
pytest.importorskip("mlx")
from kyojin_core.ext.mlx import swa_pool_dec as SD


def run(on, blocks, N, H, hd, W, ratio, D, data, seed):
    SD.ENABLE = on
    be = M.MlxSwaPool()
    q_all, kv_all, x_all, sinks, ckv, cg, ape, nrm = data
    kw = dict(n_head=H, head_dim=hd, rope_dim=16, window=W, ratio=ratio, eps=1e-6, base=10000.0, sinks=sinks, ckv=ckv, cgate=cg, cape=ape, cnorm=nrm)
    st, outs, p = {}, {}, 0
    rng = random.Random(seed)
    while p < N:
        T = 1 if (not blocks or p == 0) else min(4, N - p)
        snap = dict(st)
        o = be.attn_swa_pool(q_all[p:p + T], kv_all[p:p + T], x_all[p:p + T], mx.arange(p, p + T, dtype=mx.int32), state=st, **kw)
        mx.eval(o, *st.values())
        for i in range(T):
            outs.setdefault(p + i, o[i])
        keep = T if T == 1 else rng.randint(1, T)
        if keep < T:
            assert rewind_state(get_ops("mlx"), st, snap, keep)
        p += keep
    return outs


def test():
    mx.random.seed(5)
    N, H, hd, W, ratio, D = 70, 8, 64, 16, 8, 64
    data = (mx.random.normal((N, H * hd)), mx.random.normal((N, hd)), mx.random.normal((N, D)), mx.random.normal((H,)), mx.random.normal((hd, D)) * 0.2,
            mx.random.normal((hd, D)) * 0.2, mx.random.normal((ratio, hd)) * 0.1, mx.ones((hd,)))
    os.environ["KYOJIN_FP32_MM"] = "exact"                                  # the default GPU fp32 matmul is ~3e-3 off: the reference is the exact hi/lo form
    ref = run(False, False, N, H, hd, W, ratio, D, data, 0)
    os.environ.pop("KYOJIN_FP32_MM")
    for seed in range(3):
        for on in (False, True):
            got = run(on, True, N, H, hd, W, ratio, D, data, seed)
            worst = max(float(mx.abs(got[i] - ref[i]).max()) for i in range(N))
            print("fused" if on else "stock", "seed", seed, "max diff vs T=1 stock", f"{worst:.2e}")
            assert worst < (5e-3 if not on else 1e-4), (on, seed, worst)
    print("swa verify/rewind ok")


if __name__ == "__main__":
    test()
