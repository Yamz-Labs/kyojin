# SPDX-License-Identifier: MIT
"""The growing TurboQuant cache (engine/tq_cache.TQPool over engine/kv_window.TieredCache) is one body: the same rows through the torch and the MLX
codec give the same pool words, overlay and attention after appends, a rollback, a fork and a restore."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx.tq import TQKVCache as MlxCache  # noqa: E402
from kyojin_core.kv.tq_torch import TQKVCache as TorchCache  # noqa: E402

D, HK, HQ = 64, 2, 4


def _rows(seed, H, T):
    return np.random.default_rng(seed).standard_normal((1, H, T, D)).astype(np.float32)


def _drive(make, arr, out):
    c, outs = make(), []
    for i, T in enumerate((5, 1, 70, 3, 230, 1, 2)):
        c.update_and_fetch(arr(_rows(i, HK, T)), arr(_rows(50 + i, HK, T)))
        outs.append(out(c.scored(arr(_rows(90 + i, HQ, T)), D ** -0.5)))
        if i == 3:
            c.trim(2)
        if i == 4:
            old, n = c, c.offset
            c = c.fork()
            c.trim(40)
            c.update_and_fetch(arr(_rows(7, HK, 40)), arr(_rows(8, HK, 40)))           # the fork's writes never reach the source
            assert old.offset == n
            outs.append(out(old.state[0]).astype(np.float64))
        if i == 5:
            keep = c.state
            c = make()
            c.state = keep
    return outs, [out(x) for x in c.state[:c.NPOOL]], c.offset


@pytest.mark.parametrize("sink,window", [(4, 16), (0, 0), (4, 0), (0, 32)])
@pytest.mark.parametrize("bits", [4, 5, 6])
@pytest.mark.parametrize("pf_min", [64, 1 << 30])                                      # chunks through one attention call / the score path
def test_torch_cache_equals_mlx_cache(sink, window, bits, pf_min):
    mk = lambda cls: lambda: type("C", (cls,), {"PF_MIN": pf_min})(bits, bits, sink, window, 16, True)
    words = lambda x: x.view(torch.int32).numpy().view(np.uint32) if x.dtype == torch.uint32 else x.numpy()
    a, sa, na = _drive(mk(TorchCache), torch.from_numpy, words)
    b, sb, nb = _drive(mk(MlxCache), mx.array, np.array)
    assert na == nb
    for x, y in zip(a, b):
        assert x.shape == y.shape
        if x.dtype == np.float64:
            assert (x != y).mean() < 1e-3                                              # codes on a midpoint, an fp32 ulp apart
        else:
            assert np.abs(x - y).max() <= 4e-3 * np.abs(y).max()
    for i, (x, y) in enumerate(zip(sa, sb)):
        assert x.shape == y.shape and (x != y).mean() < (1e-3 if i % 2 == 0 else 5e-2)


def test_torch_fork_owns_its_rows():
    c = TorchCache(4, 4, 4, 16, 16)
    c.update_and_fetch(*(torch.from_numpy(_rows(i, HK, 20)) for i in (1, 2)))
    f, keep = c.fork(), c.kq[0].clone()
    f.trim(5)
    f.update_and_fetch(*(torch.from_numpy(_rows(i, HK, 5)) for i in (3, 4)))
    assert torch.equal(c.kq[0].view(torch.int32), keep.view(torch.int32)) and not torch.equal(f.kq[0].view(torch.int32), keep.view(torch.int32))


@pytest.mark.parametrize("sink,window", [(4, 16), (0, 0), (4, 0), (0, 32)])
def test_both_kernels_get_the_same_rows_and_lengths(sink, window):
    """TQPool._decode is one body: either backend's launch gets the same length, info row and fp16 rows; a refused shape takes the score path"""
    def run(cls, arr, ok=True):
        got = []
        spy = type("C", (cls,), {"kernel_ok": lambda self, q: ok, "launch": lambda self, q, scale, L, rows, info, new=None: got.append((L, info, *rows))})
        c = spy(4, 4, sink, window, 16, True)
        for i, T in enumerate((2, 1, 40, 3)):
            c.update_and_fetch(arr(_rows(i, HK, T)), arr(_rows(50 + i, HK, T)))
            q = arr(_rows(90 + i, HQ, 1))
            out = c._decode(q, D ** -0.5)
            assert ok or np.array_equal(np.array(out), np.array(c.scored(q, D ** -0.5)))
        return got

    a, b = run(TorchCache, torch.from_numpy), run(MlxCache, mx.array)
    assert len(a) == len(b) == 4
    for x, y in zip(a, b):
        assert x[0] == y[0] and np.array(x[1]).tolist() == np.array(y[1]).tolist()
        for r, s in zip(x[2:], y[2:]):
            assert r.shape == s.shape and np.abs(np.array(r) - np.array(s)).max() <= 1e-5
    assert run(TorchCache, torch.from_numpy, ok=False) == run(MlxCache, mx.array, ok=False) == []
