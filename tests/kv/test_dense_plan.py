"""kv/dense_plan: the launch plan of the dense attention kernels, checked against its definition (no array library)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.kv import dense_plan as DP

WANT = (1, 8, 6, 60)


@pytest.mark.parametrize("shape", [(60,), (6, 60), (1, 60), (6, 1), (8, 6, 60), (8, 1, 60), (1, 8, 6, 60), (1, 1, 8, 1, 60), (4, 60), (2, 8, 6, 60), (8, 60), (2, 1, 8, 6, 60)])
def test_fit_mask_is_broadcasting(shape):
    try:
        ok = np.broadcast_shapes((1, *shape) if len(shape) < 4 else shape, WANT)[-4:] == WANT and all(s == 1 for s in shape[:-4])
    except ValueError:
        ok = False
    fit = DP.fit_mask(shape, WANT)
    assert (fit is not None) == ok
    if ok:
        assert len(fit) == 4 and np.prod(fit) == np.prod(shape)


@pytest.mark.parametrize("keys", [1, 31, 32, 33, 1000, 4097])
@pytest.mark.parametrize("splits", [1, 3, 8])
def test_chunks_cover_the_range(keys, splits):
    n, chunk = DP.key_chunks(keys, splits, 32)
    assert n <= splits and (n - 1) * chunk < keys <= n * chunk
    n, chunk = DP.tail_chunks(keys, splits, 32)
    assert (n - 1) * chunk < keys and (n == 1 or keys - (n - 1) * chunk >= 32)


def test_bind():
    a = lambda *s: NS(shape=s)
    assert DP.bind("THD SD", a(2, 4, 16), a(9, 16)) == dict(T=2, H=4, D=16, S=9)
    assert DP.bind("THD SD", a(2, 4, 16), a(9, 8)) is None and DP.bind("THD", a(2, 4)) is None and DP.bind("1D", a(2, 4)) is None


def test_launch_fit_steps_down_once():
    class OutOfResources(Exception):
        pass
    tried, fitted = [], {}

    def launch(bn):
        tried.append(bn)
        if bn > 16:
            raise OutOfResources
        return bn
    smaller = lambda bn: (bn // 2,) if bn > 16 else None
    assert DP.launch_fit(fitted, "k", (64,), smaller, launch) == 16 and DP.launch_fit(fitted, "k", (64,), smaller, launch) == 16
    assert tried == [64, 32, 16, 16]
