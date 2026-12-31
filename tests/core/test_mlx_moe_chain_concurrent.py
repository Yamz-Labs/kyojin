"""MoeGather 3-launch chain (KYOJIN_MOE_CHAIN, default): many independent 1-row calls on ONE layer evaluated together must each equal the call
evaluated alone. The chain's arrival counters (mid on the tail of gate/up, combine on the tail of down) were one array per (layer, rows), shared by
every launch: two launches in flight at once mixed their arrivals (wrong outputs). Synthetic packed trellis stacks, GPU only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal GPU needed", allow_module_level=True)

from kyojin_core.ext.mlx import moe as M  # noqa: E402


def _stack(kin, nout, ks, seed, cb="mul1"):
    r = np.random.default_rng(seed)
    kt, nt = kin // 16, nout // 16
    words, off, parts = [], [0], []
    for K in ks:
        tr = r.integers(-32768, 32768, (kt, nt, 16 * K), dtype=np.int16)
        suh = (r.choice([-1.0, 1.0], kin) * r.uniform(0.5, 1.5, kin)).astype(np.float16)
        svh = (r.choice([-1.0, 1.0], nout) * r.uniform(0.5, 1.5, nout)).astype(np.float16)
        parts.append((suh, svh))
        w = np.ascontiguousarray(tr).view("<u4").reshape(-1)
        words.append(w); off.append(off[-1] + len(w))
    return M.Stack(mx.array(np.concatenate(words)), mx.array(np.array(off, "<u4")), mx.array(np.array(ks, "u1")),
                   mx.array(np.stack([p[0] for p in parts])), mx.array(np.stack([p[1] for p in parts])), kt, nt, cb)


def test_concurrent_chain_calls_on_one_layer():
    E, TOPK, H, I = 16, 8, 1024, 1024
    ks = [3] * E
    m = M.MoeGather(_stack(H, I, ks, 1), _stack(H, I, ks, 2), _stack(I, H, ks, 3), TOPK)
    assert m.chain_ok(1)
    r = np.random.default_rng(0)
    N = 24
    xs = [mx.array((r.standard_normal((1, H)) * 0.5).astype(np.float16)) for _ in range(N)]
    ids = [mx.array(r.choice(E, TOPK, replace=False).reshape(1, TOPK).astype(np.int32)) for _ in range(N)]
    wts = [mx.array(np.full((1, TOPK), 1.0 / TOPK, np.float32)) for _ in range(N)]
    ref = []
    for i in range(N):
        y = m(xs[i], ids[i], wts[i]); mx.eval(y); ref.append(np.array(y))
    bad = 0
    for _ in range(10):
        ys = [m(xs[i], ids[i], wts[i]) for i in range(N)]
        mx.eval(ys)
        bad += sum(int(not np.array_equal(np.array(a), b)) for a, b in zip(ys, ref))
    assert bad == 0, f"{bad} of {10 * N} concurrent chain calls differ from the call alone"
