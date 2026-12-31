# SPDX-License-Identifier: MIT
"""graph/pattern_plan: the fused-span planning shared by the vendor pattern functions (no device, no kernels)"""
from types import SimpleNamespace

import pytest

from kyojin_core.graph import pattern_plan as PP
from kyojin_core.graph.spec import Node


def _n(i, block, ins, outs, weights=None, **params):
    return Node(i, block, tuple(ins), tuple(outs), params, weights or {})


def _parse(act, lim):
    return act == "swiglu", lim


def test_conv_epilogue_contract():
    conv = _n("c", "short_conv", ["x"], ["h"], k=4, channels=256)
    clip = _n("n", "head_norm_clip", ["h"], ["o"], dim=128, heads=2, mode="l2clip")
    assert PP.clip_absorbable(clip, conv.params["channels"])
    assert not PP.clip_absorbable(None, 256)
    assert not PP.clip_absorbable(clip, 384)
    assert not PP.clip_absorbable(_n("n", "head_norm_clip", ["h"], ["o"], {"scale": "s"}, dim=128, heads=2, mode="l2clip"), 256)


def test_clip_pair_folds_equal_temperatures_only_when_clips_are_private():
    nodes = [_n("q", "head_norm_clip", ["qx"], ["q"], heads=2, mode="scale_l2clip"), _n("r", "head_norm_clip", ["rx"], ["r"], heads=2, mode="scale_l2clip"),
             _n("pq", "pos_scale", ["q", "pos"], ["qs"], alpha=1), _n("pr", "pos_scale", ["r", "pos"], ["rs"], alpha=1),
             _n("t", "rel_bias_table", ["rs"], ["b"])]
    assert PP.clip_pair(nodes, 0, set(), ("b",)) == dict(r=1, qt=2, rt=3, rel_out="rs", table=4)
    assert PP.clip_pair(nodes, 0, set(), ("q",)) is None
    assert PP.clip_pair(nodes, 0, {1}, ("b",)) is None


@pytest.mark.parametrize("outs,extra,folded", [
    (("z0", "z1"), {}, True),
    (("y0", "z0", "z1"), {}, False),                                         # the un-normed mix is read outside the span
    (("z0", "z1"), {"weight_offset": 1.0}, False),
    (("z0", "z1"), {"scale": 0.5}, False),
])
def test_mix_epilogue_takes_one_private_plain_norm_per_query(monkeypatch, outs, extra, folded):
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import span_walk as SW
    monkeypatch.setattr(SW.caps, "on_accel", lambda x: True)
    nws = []

    class Mix:
        direct_ok = staticmethod(lambda states, q: False)

        def mix(self, states, q, eps=1e-6, out=None, nw=None, eps_n=1e-6, decode=False):
            nws.append(nw)
    mix = _n("m", "depth_mix", ["a", "b"], ["y0", "y1"], {"query": "q"}, n_query=2, eps=1e-6)
    norms = [_n("n%d" % k, "rmsnorm", ["y%d" % k], ["z%d" % k], {"weight": "w"}, eps=1e-6, **extra) for k in range(2)]
    w = {"q": torch.zeros(2, 32), "w": torch.ones(32)}
    span = SimpleNamespace(nodes=[mix, *norms], outs=outs)
    walk = SW.SR.Walk(None, span, {"a": torch.zeros(1, 32), "b": torch.zeros(1, 32)}, w.get, {})
    loc, done = walk.loc, walk.done
    assert SW.SpanWalker(torch, lambda mod: Mix())._mix(walk, 0, mix)
    assert (nws[0] is not None) == folded and done == ({1, 2} if folded else set())
    assert set(loc) - {"a", "b"} == ({"z0", "z1"} if folded else {"y0", "y1"})


def test_joint_linears_core_is_all_or_nothing_and_hoisted_join_on_their_own():
    nodes = [_n(i, "linear", ["x"], [i]) for i in ("a", "b", "h")]
    assert PP.joint_linears(nodes, {"h"}, lambda n: n.id, 8) == (["a", "b", "h"], [])
    segs, rest = PP.joint_linears(nodes, {"h"}, lambda n: None if n.id == "b" else n.id, 8)
    assert segs == ["h"] and [n.id for n in rest] == ["a", "b"]


def test_shared_swiglu_limit():
    w = {"gate": "g", "up": "u", "down": "d"}
    ex, sh = _n("e", "moe_experts", ["x"], ["y"], w, act="swiglu", limit=7), _n("s", "dense_mlp", ["x"], ["z"], w, act="swiglu", limit=7)
    assert PP.shared_swiglu_limit(ex, sh, _parse) == 7
    assert PP.shared_swiglu_limit(ex, _n("s", "dense_mlp", ["x"], ["z"], w, act="gelu"), _parse) is None
