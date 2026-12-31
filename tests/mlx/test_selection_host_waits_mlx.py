# SPDX-License-Identifier: MIT
"""Host waits of the prompt selections on MLX: a counter on every call that makes the host wait for the device (eval, item, tolist, int, bool, numpy).
A pass reads its positions once whatever the number of layers, and a selection cut in row blocks waits only for the block before the last one sent."""
import contextlib

import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.graph import poshint  # noqa: E402
from kyojin_core.graph.mla_block import scan_rows  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

READS = ("item", "tolist", "__int__", "__bool__", "__array__")


@contextlib.contextmanager
def host_waits():
    seen, old, ev = [], {n: getattr(mx.array, n) for n in READS}, mx.eval

    def counted(name, f):
        return lambda *a, **k: seen.append(name) or f(*a, **k)
    for n, f in old.items():
        setattr(mx.array, n, counted(n, f))
    mx.eval = counted("eval", ev)
    try:
        yield seen
    finally:
        mx.eval = ev
        for n, f in old.items():
            setattr(mx.array, n, f)


def test_the_counter_counts():
    with host_waits() as seen:
        x = mx.arange(4)
        mx.eval(x), x[0].item(), x.tolist(), int(x[1])
    assert len(seen) >= 4


def test_blocks_wait_only_for_the_block_before():
    o, x = get_ops("mlx"), mx.random.normal((40, 64))
    fn = lambda t0, sc: mx.max(sc, axis=1)
    with host_waits() as seen:
        got = scan_rows(o, lambda t0, n: x[t0:t0 + n], 40, fn, block=8)
    assert seen == ["eval"] * 4                                          # 5 blocks: the last one stays in flight
    with host_waits() as seen:
        scan_rows(o, lambda t0, n: x[t0:t0 + n], 40, fn, block=64)
    assert seen == [] and mx.array_equal(got, mx.max(x, axis=1))


class _Be:
    pass


def test_layers_share_one_read_of_the_positions():
    from kyojin_core.backends.mlx_dsa_indexer import _Keys

    class State(dict):
        fixed, cap, live = True, 256, None
    o, be, pos = get_ops("mlx"), _Be(), mx.arange(100, 140)
    layers = [State() for _ in range(6)]

    def run():
        return [_Keys().append(o, st, mx.ones((40, 8)), pos) for st in layers]
    with host_waits() as seen:
        assert run() == [140] * 6
    assert len(seen) >= 6                                                # outside a pass: one read per layer
    prev = poshint.enter(be, pos)
    try:
        with host_waits() as seen:
            assert run() == [140] * 6
    finally:
        poshint.leave(be, prev)
    assert seen == ["tolist"]
