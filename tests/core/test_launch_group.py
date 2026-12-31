"""graph/linear_merge_run.LaunchGroup + LaunchOps: one group body and one plan for every array library; the kernel is a stub doing the members' own math."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.graph import linear_merge_plan as LP, linear_merge_run as LR
from kyojin_core.graph.ops import get_ops

GRAPH = NS(nodes=[NS(block="linear", ins=["h"], weights={"weight": n}) for n in "abcde"])


class _Launch(LP.Members):
    fail, warm = False, True

    def takes(self, rows): return 1 <= rows <= 4
    def ready(self, rows): return self.warm

    def launch(self, x, rows):
        if self.fail:
            raise RuntimeError("refused")
        return [x @ i.w for i in self.members]


class _Ops(LR.LaunchOps):
    cap = 4

    def launch(self, inners, _):
        return _Launch(inners, self.cap)


def _setup(lib, table, widths=(128, 256, 128, 128, 128), k=(4, 4, 4, 4, 3)):
    pytest.importorskip("mlx.core" if lib == "mlx" else "torch")
    o, r = get_ops(lib), np.random.default_rng(0)
    ops = {n: NS(group=None, inner=NS(K=k[j], cb="mul1", in_features=128, out_features=w, w=o.put(r.integers(-2, 3, (128, w)).astype(np.float16))))
           for j, (n, w) in enumerate(zip("abcde", widths))}
    groups = LR.bind(GRAPH, ops.get, _Ops(lambda w: w, o, LR.launch_stats(), table))
    return o, ops, groups, o.put(r.integers(-2, 3, (1, 2, 128)).astype(np.float32))


@pytest.mark.parametrize("lib", ["mlx", "torch"])
@pytest.mark.parametrize("bound", ["op", "table"])
def test_one_launch_serves_the_members(lib, bound):
    table = {} if bound == "table" else None
    o, ops, groups, x = _setup(lib, table)
    assert [len(g.ops) for g in groups] == [4]                                 # another K stays alone
    g = groups[0]
    assert all((table.get(id(p)) if bound == "table" else p.group) is (g if n != "e" else None) for n, p in ops.items())
    for n in "abcd":
        y = g.output(ops[n], x)
        assert y.dtype == x.dtype and tuple(y.shape) == (1, 2, ops[n].inner.out_features)
        assert np.array_equal(o.host(y), o.host(x) @ o.host(ops[n].inner.w).astype(np.float32))
    assert (g.stats["launches"], g.stats["saved"], g.stats["miss"]) == (1, 3, 0)
    g.output(ops["a"], x)
    g.output(ops["b"], o.put(np.ones((1, 2, 128), np.float32)))                # another input: a launch of its own, never a parked output
    assert g.stats["launches"] == 3 and g.stats["miss"] == 3


@pytest.mark.parametrize("lib", ["mlx", "torch"])
def test_rows_capture_and_refusal(lib, monkeypatch):
    o, ops, (g,), x = _setup(lib, None)
    assert g.take(ops["a"], o.put(np.zeros((5, 128), np.float32))) is None      # more rows than the kernel takes
    g.kernel.warm = False
    monkeypatch.setattr(type(o), "stream_capturing", lambda self: True)
    assert g.take(ops["a"], x) is None and g.broken is None                    # it would allocate inside a capture
    g.kernel.warm, g.kernel.fail = True, True
    assert g.take(ops["a"], x) is None and "refused" in g.broken and g.stats["errors"] == 1
    assert all(p.group is None for p in ops.values()) and g.take(ops["b"], x) is None


def test_members_refuse_what_cannot_share_a_launch():
    i = lambda **k: NS(**{"K": 4, "cb": "mul1", "in_features": 256, "out_features": 128, **k})
    m = LP.Members([i(), i(out_features=384), i()])
    assert (m.widths, m.cols, m.total) == ([128, 384, 128], [0, 128, 512], 640)
    for bad in ([i()], [i(), i(K=3)], [i(), i(cb="mcg")], [i(), i(bias=1)], [i(), i(in_features=128)], [i(), i(out_features=100)], [i()] * 9):
        with pytest.raises(ValueError):
            LP.Members(bad)
    with pytest.raises(ValueError):
        LP.Members([i(), i(out_features=384)], equal=True)
