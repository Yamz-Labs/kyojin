"""CPU tests of the CUDA sibling-merge planning choice (backends/linear_merge.plan_graph): shape_pays decides each group
with shape_pays, a pure function of its shape (merged on verify rows; on one row only when launch-bound), never a timing, so every server start
computes with the same kernels (greedy determinism across restarts)."""
import dataclasses
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import caps
from kyojin_core.backends import linear_merge as LMC
from kyojin_core.graph.linear_merge_run import launch_stats

GRAPH = types.SimpleNamespace(nodes=[types.SimpleNamespace(block="dense_mlp", ins=["h"], weights={"gate": "gate", "up": "up", "down": "down"})])


class _Inner:
    def __init__(self, n_out=1024):
        self.K, self.in_features, self.out_features, self.mcg, self.mul1 = 4, 5120, n_out, False, True


class _Op:
    def __init__(self, n_out):
        self.inner, self.group = _Inner(n_out), None


class _Owner:
    dev = "cpu"

    def __init__(self, n_out):
        self.ops, self.n_out = {}, n_out

    def L(self, w):
        return self.ops.setdefault(w.name, _Op(self.n_out))


class _Launch(LMC.SlicedLaunch):
    def __init__(self, plan, ext, dev):
        self.plan = plan


@pytest.fixture
def planned(monkeypatch):
    monkeypatch.setattr(LMC, "sliced_plan", lambda inners, dev, ext: {"pays": LMC.shape_pays(inners)})
    monkeypatch.setattr(LMC, "SlicedLaunch", _Launch)
    monkeypatch.setattr(LMC, "_ext", lambda: types.SimpleNamespace(exl3_mgemm=None))
    has = dataclasses.replace(caps.build(), exl3_mgemm_slices=True)          # the rule of a build with the sliced GEMM, whatever build runs the test
    monkeypatch.setattr(caps, "build", lambda torch_mod=None: has)

    def _no_timing(*a, **k):
        raise AssertionError("the auto plan must not time anything")
    monkeypatch.setattr(torch.cuda, "Event", _no_timing)
    monkeypatch.setattr(torch.cuda, "synchronize", _no_timing)

    def run(n_out):
        monkeypatch.setattr(LMC, "STATS", launch_stats())
        owner = _Owner(n_out)
        weights = lambda nm: types.SimpleNamespace(name=nm, fmt="exl3")
        return LMC.plan_graph(GRAPH, weights, owner, sliced=True), owner
    return run


def test_auto_merges_a_launch_bound_group_on_every_row_count(planned, monkeypatch):
    groups, owner = planned(1024)                                          # 5120 -> 2 x 1024
    assert len(groups) == 1 and groups[0].kernel.plan["pays"] == {1: True, "rows": True}
    assert all(o.group is groups[0] for o in owner.ops.values())


def test_auto_keeps_a_bandwidth_bound_group_on_own_launches_at_one_row(planned, monkeypatch):
    groups, owner = planned(17408)                                         # 5120 -> 2 x 17408
    assert len(groups) == 1 and groups[0].kernel.plan["pays"] == {1: False, "rows": True}   # decode keeps its own launches, verify rows merge
    assert LMC.STATS["merged_1"] == 0 and LMC.STATS["merged_rows"] == 1


def test_auto_plan_is_identical_on_every_start(planned, monkeypatch):
    """the plan is a function of the shapes only: two plannings (two server starts) give the same decisions"""
    for n_out in (1024, 3072, 17408):
        a, _ = planned(n_out)
        b, _ = planned(n_out)
        assert [g.kernel.plan["pays"] for g in a] == [g.kernel.plan["pays"] for g in b]


def test_shape_rule_threshold():
    inn = lambda *w: [types.SimpleNamespace(in_features=4096, out_features=x) for x in w]
    assert LMC.shape_pays(inn(4096, 4096))[1]                              # 32 M weights: launch-bound
    assert not LMC.shape_pays(inn(4096, 4096, 64))[1]
    assert all(LMC.shape_pays(inn(*w))["rows"] for w in ((1024, 1024), (17408, 17408)))


def test_group_takes_by_row_count():
    g = _Launch({"pays": {1: False, "rows": True}}, None, "cpu")
    assert not g.takes(0) and not g.takes(1) and g.takes(2) and g.takes(LMC.MAX_ROWS) and not g.takes(LMC.MAX_ROWS + 1)
    g.plan = {"pays": {1: True, "rows": False}}
    assert g.takes(1) and not g.takes(4)


@pytest.mark.parametrize("dec_ok", [True, False])
def test_a_build_without_the_sliced_gemm_shares_the_decode_launch(monkeypatch, dec_ok):
    """the served-blocks backend on a build whose caps have no exl3_mgemm slices: its siblings are bound on the one-row decode launch"""
    monkeypatch.setattr(LMC, "STATS", launch_stats())

    def dec_x():
        """strips_hint"""
    monkeypatch.setattr(LMC, "_ext", lambda: types.SimpleNamespace(exl3_mgemm=None, exl3_dec_gemv_x=dec_x, exl3_dec_gemv_multi=None))
    monkeypatch.setattr(caps, "build", lambda torch_mod=None: types.SimpleNamespace(exl3_mgemm_slices=False))
    owner = _Owner(1024)
    L = owner.L

    def with_dec(w):
        op = L(w)
        op.inner.dec_ok, op.inner.dec_group = dec_ok, True
        return op
    owner.L = with_dec
    groups = LMC.plan_graph(GRAPH, lambda nm: types.SimpleNamespace(name=nm, fmt="exl3"), owner, sliced=True)
    assert len(groups) == 1 and isinstance(groups[0].kernel, LMC.DecLaunch)
    assert groups[0].kernel.takes(1) and not groups[0].kernel.takes(2)
