"""spec/heads/mtp_head.MTPHead on MLX and on torch: the same input projection (plain and hc streams) and the same head reads."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec.head_ops import top1_conf  # noqa: E402
from kyojin_core.spec.heads.mtp_head import MTPHead  # noqa: E402

V, D, T, HC = 40, 16, 3, 2


def _head(framework, weights, hc):
    h = object.__new__(MTPHead)
    h.OPS, h.hc, h.vocab, h.eps, h.off = framework, hc, V - 4, 1e-6, 0.0
    conv = torch.from_numpy if framework == "torch" else mx.array
    h.be = TorchRef() if framework == "torch" else MLXBackend()
    h.w = {k: conv(v) for k, v in weights.items()}
    h.dhead, h.dvocab = h.w["head"], h.vocab
    return h, conv


@pytest.mark.parametrize("hc", [0, HC])
def test_project_and_head_reads_match(hc, monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")                       # torch reads fp32 here: compare the maths, not the stream dtype
    rng = np.random.default_rng(3)
    r = lambda *s: (rng.normal(size=s) * 0.5).astype(np.float32)
    w = {"embed": r(V, D), "enorm": 1 + 0.1 * r(D), "head": r(V, D)}
    if hc:
        w.update(hnorm=1 + 0.1 * r(HC * D), fc=r(D, D), fc_hidden=r(D, D))
    else:
        w.update(hnorm=1 + 0.1 * r(D), fc=r(D, 2 * D))
    taps = r(T, HC, D) if hc else r(T, D)
    ids = [1, 7, 30]
    out = {}
    cpu = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        for fw in ("torch", "mlx"):
            h, conv = _head(fw, w, hc)
            toks = torch.tensor(ids) if fw == "torch" else mx.array(ids, dtype=mx.int32)
            y = conv(r(T, D) if fw == "torch" else out["y"])
            if fw == "torch":
                out["y"] = y.numpy()
            tr, pr = top1_conf(get_ops(fw), h.logits(y))                  # the batched round's read: one head pass over the lanes' rows
            vals = [h.project(toks, conv(taps)), h.logits(y), tr, pr]
            out[fw] = [np.array(v.tolist()) for v in vals]
    finally:
        mx.set_default_device(cpu)
    for a, b in zip(out["torch"], out["mlx"]):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4)
    assert out["torch"][1].shape == (T, V - 4)
