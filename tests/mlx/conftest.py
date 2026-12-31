"""Isolation of the process-global kernel switches: mlx_exact_rows.apply() changes module
constants that are read at trace time and never restored, so a test that applies them changed every test that ran after it
(3 tests failed only in full-suite order). Snapshot before each test, restore after."""
import os

import pytest

_ENV = ("KYOJIN_FP32_MM", "KYOJIN_MAC_SPEC", "KYOJIN_SPEC_DEPTH")


def _attrs():
    out = []
    try:
        from kyojin_core.backends import mlx_swa_pool
        out.append((mlx_swa_pool, "FAST"))
    except Exception:
        pass
    try:
        from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts
        out += [(Exl3MlxExperts, "PIN_ROWS"), (Exl3MlxExperts, "PF_MIN")]
    except Exception:
        pass
    return out


@pytest.fixture(autouse=True)
def _restore_kernel_switches():
    try:
        import mlx.core as mx
        dev = mx.default_device()
        mx.set_default_device(mx.cpu)          # these tests are written for mx.cpu (module-level set_default_device); tests/ernie55/test_ops.py leaves the device on gpu
    except Exception:
        mx = dev = None
    saved = [(o, n, getattr(o, n)) for o, n in _attrs()]
    saved = [(o, n, dict(v) if isinstance(v, dict) else v) for o, n, v in saved]
    env = {k: os.environ.get(k) for k in _ENV}
    yield
    if mx is not None:
        mx.set_default_device(dev)
    for o, n, v in saved:
        cur = getattr(o, n)
        if isinstance(cur, dict):
            cur.clear(); cur.update(v)
        else:
            setattr(o, n, v)
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
