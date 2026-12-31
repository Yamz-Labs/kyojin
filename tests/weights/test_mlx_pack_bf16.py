"""MlxPackWeights dense bf16 tensors: bound as the stored bits (mx bf16 view of the u16 payload), equal bit for bit to the former fp32 round trip
on every finite normal value (subnormals now kept as stored instead of flushed), and without the fp32 temporaries (peak RSS for a [V, D] table stays near 2x its bytes, not ~7x)."""
import resource
import subprocess
import sys
import types

import numpy as np
import pytest


def _t(a16, fmt="bf16"):
    return types.SimpleNamespace(loc=None, fmt=fmt, shape=a16.shape, nbytes=a16.nbytes, name="t", view=lambda: a16)


def test_bf16_bound_as_its_stored_bits():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.weights.ggml_dequant import bf16_to_f32
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    rng = np.random.default_rng(0)
    u = rng.integers(0, 1 << 16, (37, 129), dtype=np.uint16)
    u[(u & 0x7F80) == 0x7F80] = 0x3F80                                       # finite values only (the old route canonicalised NaN payloads)
    w = MlxPackWeights.__new__(MlxPackWeights)
    w._pool = None                                                          # in-memory tensor: no pread
    got = w._to_array(_t(u))
    assert got.dtype == mx.bfloat16 and tuple(got.shape) == u.shape
    assert np.array_equal(np.array(got.view(mx.uint16)), u)
    old = mx.array(bf16_to_f32(u)).astype(mx.bfloat16)
    normal = (u & 0x7F80) != 0                                                # the old fp32 route flushed bf16 subnormals (|x| < 1.2e-38) to zero
    assert np.array_equal(np.array(got.view(mx.uint16))[normal], np.array(old.view(mx.uint16))[normal])


def test_bf16_bind_peak_memory_is_bounded():
    pytest.importorskip("mlx.core")
    code = """
import resource, types, numpy as np, mlx.core as mx
mx.set_default_device(mx.cpu); mx.set_cache_limit(0)
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
u = np.full((16384, 8192), 0x3F80, np.uint16)                            # 256 MiB, pages touched before r0
r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
w = MlxPackWeights.__new__(MlxPackWeights); w._pool = None
a = w._to_array(types.SimpleNamespace(loc=None, fmt="bf16", shape=u.shape, nbytes=u.nbytes, name="t", view=lambda: u)); mx.eval(a)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - r0) / u.nbytes)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    grow = float(r.stdout.strip().splitlines()[-1]) / (1 if sys.platform == "darwin" else 1 / 1024)   # ru_maxrss: bytes on macOS, KiB on Linux
    assert grow < 2.5, f"bf16 bind grew peak RSS by {grow:.2f}x the tensor bytes"
