"""one EXL3 vision projection (trellis / suh / svh) through VisionLeaf.group_op on the served kernel of each backend, against ref/exl3."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

KIN, NOUT, K = 256, 512, 3


def _parts():
    rs = np.random.RandomState(0)
    scale = lambda n: ((rs.rand(n) + 0.5) * np.sign(rs.randn(n))).astype(np.float16)
    return {"trellis": rs.randint(-2 ** 15, 2 ** 15, (KIN // 16, NOUT // 16, 16 * K)).astype(np.int16), "suh": scale(KIN), "svh": scale(NOUT)}


def _oracle(p, x):
    from kyojin_core.ref.exl3 import CB_PLAIN, dequant
    w = dequant(*(torch.from_numpy(p[k]) for k in ("trellis", "suh", "svh")), CB_PLAIN)      # [in, out]
    return x @ w.float().numpy()


def _run(leaf, wrap, unwrap):
    p = _parts()
    x = np.random.RandomState(1).randn(5, KIN).astype(np.float16).astype(np.float32)
    call, parts, stats = leaf.group_op({f"q.{k}": wrap(v) for k, v in p.items()}, "q")
    assert set(parts) == set(p) and leaf.group_op({}, "q") is None
    y, ref = unwrap(call(wrap(x))), _oracle(p, x)
    assert np.abs(y - ref).max() / np.abs(ref).max() < 5e-3                                   # fp16 input / accumulation rounding
    return stats


def test_torch_group():
    from kyojin_core.backends.torch_vision.towers import TorchLeaf
    leaf = TorchLeaf()
    leaf.dev = torch.device("cpu")
    stats = _run(leaf, torch.from_numpy, lambda y: y.float().numpy())
    assert stats["fallback"] == 1                                                              # no served kernel on the CPU: the dense oracle


def test_mlx_group():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal")
    from kyojin_core.backends.mlx_vision.towers import MlxLeaf
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        _run(MlxLeaf(), mx.array, lambda y: np.array(y.astype(mx.float32)))
    finally:
        mx.set_default_device(old)
