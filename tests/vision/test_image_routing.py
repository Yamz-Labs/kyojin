"""image rows in the trunk on a real Executor and backend: VisionRun -> vision/graph_hook -> embed overlay + image-row router bias."""
import numpy as np
import pytest

from kyojin_core.graph.exec import Executor
from kyojin_core.graph.spec import Graph, Node
from kyojin_core.vision.base import Span, VisionOut
from kyojin_core.vision.graph_hook import VisionRun


class Vis:
    class tower:
        ROW_BIAS = True

    def __init__(self, rows):
        self.r, self.stats = rows, {"encodes": 0}

    def out(self, plan):
        return VisionOut(self.r, None, ())

    def release(self):
        pass


def graph():
    nodes = [Node("embed", "embed", ("tokens",), ("h",), {"norm_eps": None}, {"table": "emb"}),
             Node("l0.moe", "moe_route", ("h",), ("sel", "w"), {"top_k": 1, "score": "softmax", "norm": True, "scale": 1.0},
                  {"router": "r.weight", "bias": "r.bias"})]
    return Graph("t", {}, ("tokens", "pos"), ("sel", "w"), nodes)


def check(backend, arr, tokens):
    eye = np.eye(4, dtype=np.float32)
    bias, bias_vl = np.array([9, 0, 0, 0], np.float32), np.array([0, 9, 0, 0], np.float32)
    w = {"emb": arr(np.zeros((8, 4), np.float32)), "r.weight": arr(eye), "r.bias": arr(bias), "r.bias_vl": arr(bias_vl)}
    ex = Executor(graph(), backend, w.get)
    plan = type("P", (), {"n_tokens": 2})()
    rows = arr(np.stack([eye[2], eye[3]]) * 0.5)                     # the image rows: the image bias (9 on expert 1) still wins
    ex.vision = VisionRun([Span(1, plan, Vis(rows))], end=5)
    first = ex.run(tokens=tokens([1, 2]), pos=tokens([0, 1]))        # the span crosses the chunk boundary
    second = ex.run(tokens=tokens([3, 4, 5]), pos=tokens([2, 3, 4]))
    got = [int(v) for out in (first, second) for v in np.asarray(out["sel"])[:, 0]]
    assert got == [0, 1, 1, 0, 0]
    assert ex.vision.done and not ex.patch and not ex.around          # nothing stays installed


def test_torch():
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    check(TorchRef(), lambda a: torch.from_numpy(np.ascontiguousarray(a)), torch.tensor)


def test_mlx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal")
    from kyojin_core.backends.mlx import MLXBackend
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        check(MLXBackend(), mx.array, lambda ids: mx.array(ids))
    finally:
        mx.set_default_device(old)
