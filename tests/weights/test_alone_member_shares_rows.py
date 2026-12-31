# SPDX-License-Identifier: MIT
"""A member of a same-input group that serves itself alone reads the group's bytes: no second copy of its weights (CPU, no kernel runs)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.ext.mlx import foreign_pack as FP  # noqa: E402
from kyojin_core.weights.formats import NVFP4_FMT  # noqa: E402

N, K = 1024, 2048


def _linear(seed, gscale):
    rs = np.random.RandomState(seed)
    qs = rs.randint(0, 256, (N, K // 2)).astype(np.uint8)
    meta = rs.randint(0x28, 0x48, (N, K // 16)).astype(np.uint8).view("<u2").reshape(N, K // 32)
    return FL.ForeignLinear(FP.Pack(NVFP4_FMT, N, K, qs, meta, gscale))


def test_the_rows_of_a_lone_member_are_views_of_the_group(monkeypatch):
    mx.set_default_device(mx.cpu)
    lins = [_linear(0, 1.0), _linear(1, 2.0)]
    dev = FL.DevPack.grouped([ln.dev for ln in lins])
    mx.eval(dev.arrays())
    grp = FL._Group(dev, [0, N, 2 * N])
    members = [FL.GroupMember(grp, i, ln) for i, ln in enumerate(lins)]
    for i, m in enumerate(members):
        m._ab = (i * N, (i + 1) * N)
    monkeypatch.setattr(FL.ForeignLinear, "__call__", lambda self, x: self)      # _alone returns the linear it built, no product runs
    before = mx.get_active_memory()
    alone = [m._alone(None) for m in members]
    assert mx.get_active_memory() - before < dev.nbytes() // 8                   # a copy adds all of dev.nbytes()
    for a, ln, m in zip(alone, lins, members):
        assert (a.dev.n, a.dev.k, a.dev.fmt) == (N, K, NVFP4_FMT) and m._alone(None) is a
        assert np.array_equal(np.array(a.dev.qs), np.array(ln.dev.qs)) and np.array_equal(np.array(a.dev.meta), np.array(ln.dev.meta))
        assert np.allclose(np.array(a.dev.gs), float(np.array(ln.dev.gs)[0]))
