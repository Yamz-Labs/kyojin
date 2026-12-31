"""MLX == torch on the PLE n-gram block and the QSA indexer (one composition in graph/, two op tables): same inputs, same state, same allow sets."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.backends.mlx_hc_qsa_ple import HcQsaPleBlocks  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402


@pytest.fixture(autouse=True)
def _mlx_cpu():
    """the compositions are under test, not the GEMM: MLX's GPU fp32 matmul is not exact enough for this (M5 Ultra: up to 1e-2 off float64 from 3 rows)"""
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(old)


class _Mlx(HcQsaPleBlocks):
    def linear(self, x, weight):
        return x @ weight.T


def _f32(seed, *shape):
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def test_ple_ngram_matches():
    n, d, eos, ng, hpn, k = 2, 8, 1, 3, 2, 3
    heads, row = (ng - 1) * hpn, 6
    w = dict(key=_f32(1, n * d, heads * row), value=_f32(2, d, heads * row), norm_key=_f32(3, n, d), norm_query=_f32(4, n, d),
             norm_conv=_f32(5, n, d), conv1d=_f32(6, n * d, 1, k))
    table = _f32(7, 64, row)
    hashes = dict(layer_multipliers=np.array([3, 5, 7]), head_vocab_sizes=np.array([11, 13, 17, 19]), head_offsets=np.array([0, 11, 24, 41]))
    kw = dict(hc=n, eps=1e-6, ngram_size=ng, heads_per_ngram=hpn, eos_token_id=eos, conv_k=k)
    states = {}, {}
    for i, toks in enumerate(([4, 9, 1], [6], [2], [8, 3, 1, 5, 7, 2, 9, 9, 4, 6])):      # prefill, decode rows across the eos, a long chunk
        x = _f32(20 + i, len(toks), n, d)
        a = _Mlx().ple_ngram(mx.array(x), mx.array(toks), state=states[0], table=mx.array(table), **kw, **hashes,
                             **{key: mx.array(v) for key, v in w.items()})
        b = TorchRef().ple_ngram(torch.from_numpy(x), torch.tensor(toks), state=states[1], table=torch.from_numpy(table), **kw,
                                 **{key: torch.from_numpy(v) for key, v in hashes.items()}, **{key: torch.from_numpy(v) for key, v in w.items()})
        np.testing.assert_allclose(np.array(a), b.numpy(), rtol=1e-5, atol=1e-5)


def test_qsa_indexer_matches():
    n_head, hd, r, budget, D = 2, 8, 4, 8, 16
    w = dict(qk=_f32(1, (n_head + 1) * hd, D), q_norm=_f32(2, n_head, hd) * 0.1, k_norm=_f32(3, hd) * 0.1)
    kw = dict(n_head=n_head, head_dim=hd, budget=budget, compress_ratio=r, rope_dim=4, rope_base=1e4, eps=1e-6)
    states, n, masks = ({}, {}), 0, 0
    for i, T in enumerate((3, 9, 1, 2, 24)):
        x = _f32(10 + i, T, D)
        a = _Mlx().qsa_indexer(mx.array(x), mx.arange(n, n + T), state=states[0], **kw, **{key: mx.array(v) for key, v in w.items()})
        b = TorchRef().qsa_indexer(torch.from_numpy(x), torch.arange(n, n + T), state=states[1], **kw,
                                   **{key: torch.from_numpy(v) for key, v in w.items()})
        n += T
        assert (a is None) == (b is None)
        if a is not None:
            masks += 1
            np.testing.assert_array_equal(np.array(a.mask), b.mask.numpy())
        P = n // r
        if P:
            np.testing.assert_allclose(np.array(states[0]["blk_k"][:P]), states[1]["blk_k"][:P].numpy(), rtol=1e-5, atol=1e-5)
    assert masks >= 3
