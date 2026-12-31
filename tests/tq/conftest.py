"""These tests assume mx.cpu (tiny shapes, exact fp32); other test files (tests/ernie55/test_ops.py) leave the default device on the GPU, so reset it for every test here."""
import pytest


@pytest.fixture(autouse=True)
def _mx_cpu_default():
    try:
        import mlx.core as mx
    except ImportError:
        yield
        return
    mx.set_default_device(mx.cpu)
    yield
