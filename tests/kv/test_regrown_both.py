# SPDX-License-Identifier: MIT
"""One growth body (graph/mla_ops.regrown) and one 8-bit latent store (kv/mla_q8) for every array framework: same rows, same codes, same capacity."""
import numpy as np
import pytest

from kyojin_core.graph.mla_ops import doubled, regrown
from kyojin_core.graph.ops import get_ops, ops_of
from kyojin_core.kv import mla_q8 as MQ
from kyojin_core.kv.live import ensure_rows

FRAMEWORKS = [("torch", "torch"), ("mlx", "mlx.core")]


@pytest.fixture(params=FRAMEWORKS, ids=lambda p: p[0])
def o(request):
    pytest.importorskip(request.param[1])
    return get_ops(request.param[0])


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("live", [0, 3, 5, 9])                                          # 9: a counter past the buffer
def test_regrown(o, axis, live):
    a = np.random.default_rng(0).standard_normal((5, 5, 5)).astype(np.float32)
    old = o.asarray(a)
    new = o.to_numpy(regrown(o, old, 11, live, axis, fill=2))
    at = lambda lo, hi: (slice(None),) * axis + (slice(lo, hi),)
    m = min(live, 5)
    assert new.shape[axis] == 11 and (new[at(0, m)] == a[at(0, m)]).all() and (new[at(m, None)] == 2).all()
    assert (o.to_numpy(old) == a).all()


def test_doubled():
    assert [doubled(300, 301), doubled(300, 700), doubled(10, 11), doubled(300, 301, 400), doubled(300, 500, 400), doubled(10, 11, None, 0)] == \
        [600, 700, 256, 400, 500, 20]


def test_ensure_rows_pages_and_extra_keys(o):
    st = {"kk": o.zeros((2, 256, 4), "float16") + 1, "sk": o.zeros((2, 256, 1), "float16") + 3, "_kvx": ("sk",), "_kvpage": 192}
    assert ops_of(st["kk"]) is o and not ensure_rows(st, ("kk",), 256, 100)
    assert ensure_rows(st, ("kk",), 300, 100)
    assert st["kk"].shape[1] == st["sk"].shape[1] and st["kk"].shape[1] % 192 == 0
    assert (o.to_numpy(st["sk"])[:, :100] == 3).all() and (o.to_numpy(st["sk"])[:, 100:] == 0).all()
    with pytest.raises(KeyError):
        ensure_rows({}, ("kk",), 1, 0)


def _q8_run(o):
    r = np.random.default_rng(1)
    rows = lambda n: o.asarray((r.standard_normal((n, 192)) * r.random((n, 1)) * 8).astype(np.float32))
    st = {}
    MQ.alloc(st, 20, 128, 64, None, o.kind)
    MQ.write(st, rows(18), 0)
    st["n"] = 18

    def core(sh):
        sh["k"] = o.slice_update(sh["k"], rows(300), sh["n"], 0)
        sh["n"] += 300

    sh = MQ.shadow(st, 300, "float32")
    core(sh)
    MQ.fold(st, sh)
    assert MQ.is_q8(st) and st["n"] == 318
    return [o.to_numpy(st["k"]), o.to_numpy(st["ks"]), o.to_numpy(MQ.view(st, 318, "float32"))]


def test_q8_store_is_the_same_on_both():
    pytest.importorskip("torch"), pytest.importorskip("mlx.core")
    for a, b in zip(_q8_run(get_ops("torch")), _q8_run(get_ops("mlx"))):
        assert a.shape == b.shape and (a == b).all()
