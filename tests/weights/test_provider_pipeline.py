"""One pipeline (weights/provider.py): the MLX pack provider and the torch array provider give the same arrays for the same source."""
import numpy as np
import pytest

from kyojin_core.weights.source import WeightSource
from kyojin_core.weights.tensor import Tensor

PERM = [2, 0, 1]
DENSE = np.arange(12, dtype=np.float32).reshape(4, 3)


def _source():
    ws = WeightSource("gguf", "test", {})
    for name, fmt, a, meta in (("plain.weight", "f32", DENSE, {}), ("permuted.weight", "f32", DENSE, {"in_perm": PERM}),
                               ("ids", "i32", np.arange(5, dtype=np.int32), {})):
        ws._add(name, Tensor(name, name, fmt, a.shape, a.nbytes, lambda a=a: a.reshape(-1).view(np.uint8).reshape(*a.shape[:-1], -1), meta=dict(meta)))
    return ws


def _torch():
    pytest.importorskip("torch")
    from kyojin_core.backends import torch_weights_backend as T
    return T.weights(_source(), "cpu"), lambda x: x.numpy()


def _mlx():
    pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    return MlxPackWeights(_source()), lambda x: np.array(x)


def test_a_stored_matrix_keeps_its_bytes_and_carries_the_column_order():
    """a permutation that crosses the quant blocks: a matrix the kernels read stored is bound as stored, linear() gathers its input"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import torch_weights_backend as T
    raw, perm = np.zeros((32, 144), np.uint8), np.roll(np.arange(256), 5)
    ws = WeightSource("gguf", "test", {})
    ws._add("o", Tensor("o", "o", "q4_k", (32, 256), raw.nbytes, lambda: raw, meta={"in_perm": perm}))
    W = T.weights(ws, "cpu", linear_names=("o",), raw_dense_fmts=("q4_k",), fp16_rows=("o",))
    w = W("o")
    assert w.fmt == "q4_k" and w.fp16_rows and torch.equal(w.in_perm, torch.from_numpy(perm)) and W.bound["o"].endswith("+in_perm")
    assert torch.is_tensor(T.weights(ws, "cpu")("o"))      # no stored kernels for it: dense, columns in the HF order


@pytest.mark.parametrize("make", [_torch, _mlx], ids=["torch", "mlx"])
def test_dense_and_column_order_are_the_same_on_both_backends(make):
    W, host = make()
    np.testing.assert_array_equal(host(W("plain.weight")), DENSE)
    want = DENSE[:, np.argsort(PERM)]                      # W_hf x = W_stored x[..., perm]
    x = np.array([1.0, 2.0, 3.0], np.float32)
    np.testing.assert_allclose(want @ x, DENSE @ x[PERM])
    np.testing.assert_array_equal(host(W("permuted.weight")), want)
    assert W("permuted.weight") is W("permuted.weight")    # bound once
    assert W.bound["permuted.weight"].endswith("+in_perm")
