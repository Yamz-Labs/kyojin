"""A planned sibling group on the real kernels of this machine (Metal fused, ROCm dec GEMV, CUDA sliced GEMM) against the members' own launches."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

KIN, WIDTHS = 1024, {"q": 512, "k": 512, "v": 1024}
GRAPH = NS(nodes=[NS(id=n, block="linear", ins=["h"], weights={"weight": n}) for n in WIDTHS])


def _parts(n, k, seed):
    r = np.random.default_rng(seed)
    sign = lambda m: (r.integers(0, 2, m) * 2 - 1).astype(np.float16)
    return r.integers(-32768, 32768, (KIN // 16, n // 16, 16 * k), dtype=np.int16), sign(KIN), sign(n) * np.float16(0.01)


@pytest.mark.parametrize("rows", [1, 3, 4])
@pytest.mark.parametrize("k", [3, 4])
def test_metal_group_matches_the_members(k, rows):
    """bit for bit below 4 rows; from 4 rows the member's own launch takes packed fp16 row FMAs (metal_src.half_on) and the group does not"""
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.gpu:
        pytest.skip("no Metal GPU")
    from kyojin_core.backends import mlx_linear_merge as M
    from kyojin_core.ext.mlx.exl3_linear import Exl3Linear
    ws = {n: NS(fmt="exl3", inner=Exl3Linear(*_parts(w, k, i), cb="mul1")) for i, (n, w) in enumerate(WIDTHS.items())}
    be = NS()
    assert M.plan_concat(be, GRAPH, ws.get) == 1
    x = mx.array(np.random.default_rng(9).standard_normal((1, rows, KIN)).astype(np.float32))
    n0 = M.STATS["launches"]
    for n, w in ws.items():
        y = M.lookup(be, x, w, None)
        ref = w.inner(x.reshape(-1, KIN).astype(mx.float16)).reshape(1, rows, -1).astype(mx.float32)
        y, ref, same = np.array(y), np.array(ref), y.dtype == x.dtype
        assert same and (np.array_equal(y, ref) if rows < 4 else np.linalg.norm(y - ref) < 2e-3 * np.linalg.norm(ref)), n
    assert M.STATS["launches"] == n0 + 1


@pytest.mark.parametrize("rows", [1, 5, 12])
def test_device_group_matches_the_members(rows):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA / ROCm device")
    from collections import defaultdict
    from kyojin_core.backends import exl3_kernels as EK, linear_merge as LM
    ws = {}
    for i, (n, w) in enumerate(WIDTHS.items()):
        t, su, sv = (torch.from_numpy(a).cuda() for a in _parts(w, 4, i))
        op = EK.Exl3Op({"trellis": t, "suh": su, "svh": sv, "mul1": torch.zeros(1, dtype=torch.int32)}, w, KIN, n, torch.device("cuda"))
        assert op.inner is not None, op.err
        ws[n] = NS(op=op, fmt="exl3")
    owner = NS(dev=torch.device("cuda"), L=lambda w: w.op)                      # the served-blocks backend: one linear per weight
    groups = LM.plan_graph(GRAPH, ws.get, owner, sliced=not torch.version.hip)
    assert groups and len(groups[0].ops) >= 2
    exact = isinstance(groups[0].kernel, LM.DecLaunch)
    x = torch.from_numpy(np.random.default_rng(9).standard_normal((rows, KIN)).astype(np.float16)).cuda()
    merged = {n: w.op(x, defaultdict(int)).clone() for n, w in ws.items()}
    assert all(g.broken is None for g in groups)
    assert groups[0].stats["launches"] > 0 or not groups[0].kernel.takes(rows)
    for w in ws.values():
        w.op.group = None
    for n, w in ws.items():
        ref = w.op(x, defaultdict(int))
        if exact and not (rows > 8 and torch.version.hip):
            # past 8 rows the member's own launch is the many-row one, which a group does not take: against the fp64 product on gfx1151 at 12 rows
            # the group is at 3.6e-4 and the member at 4.1e-4 (fp16 rounding)
            assert torch.equal(merged[n], ref), n
        else:
            err = (merged[n].float() - ref.float()).norm() / ref.float().norm()
            assert err < (1e-2 if rows == 1 else 2e-3), (n, float(err))       # one row alone may take the int8 GEMV (7e-3 from the exact product, the group 1e-3)
