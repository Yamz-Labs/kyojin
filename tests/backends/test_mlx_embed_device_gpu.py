"""GPU check (Metal kernels): a GGUF row table's device gather (V1 StoredEmbedding, MlxGgufRowTable.take) returns the host dequant rows (rows), eager and
inside mx.compile. Q8_0 and Q4_K synthetic tables. Skips without Metal."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

import os, sys  # noqa: E402
sys.path.insert(0, os.path.dirname(__file__))
from test_mlx_rowtable_compile import _q8_table  # noqa: E402


@pytest.fixture(autouse=True)
def _gpu_default_device():
    """a GPU test: other test modules set the default device to the CPU at import (collection), which would make device_ok() False for the whole session"""
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _q4k_table(n, k, seed=1):
    """synthetic GGUF Q4_K table (144-byte super-blocks of 256: fp16 d, fp16 dmin, 12 scale bytes, 128 nibble bytes) from random bytes with sane scales"""
    from types import SimpleNamespace
    from kyojin_core.backends.mlx_pack_backend import MlxGgufRowTable
    rs = np.random.RandomState(seed)
    nb = n * k // 256
    blk = rs.randint(0, 256, (nb, 144)).astype(np.uint8)
    blk[:, 0:2] = rs.uniform(0.001, 0.01, nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    blk[:, 2:4] = rs.uniform(0.001, 0.01, nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    raw = blk.reshape(-1)
    t = SimpleNamespace(shape=(n, k), nbytes=raw.size, fmt="q4_k", loc=None, name="token_embd.weight", view=lambda: raw)
    return MlxGgufRowTable(t)


@pytest.mark.parametrize("make", [lambda: _q8_table(300, 512), lambda: _q4k_table(300, 512)])
def test_device_take_equals_host_rows(make):
    tb = make()
    assert tb.device_ok()
    ids = [0, 7, 299, 7, 123]
    host = np.asarray(tb.rows(ids), np.float32)
    dev = np.asarray(tb.take(mx.array(ids, dtype=mx.int32)).astype(mx.float32))
    assert dev.shape == host.shape
    np.testing.assert_allclose(dev, host, rtol=2e-3, atol=1e-4)                  # fp16 kernel output vs fp32 host dequant
    f = mx.compile(lambda i: tb.take(i).astype(mx.float32))
    for step_ids in ([5], [299], [0, 1, 2]):
        got = np.asarray(f(mx.array(step_ids, dtype=mx.int32)))
        np.testing.assert_allclose(got, np.asarray(tb.rows(step_ids), np.float32), rtol=2e-3, atol=1e-4)
