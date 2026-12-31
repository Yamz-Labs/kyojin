# SPDX-License-Identifier: MIT
"""Batched next-token pick of BatchGraphEngine (server/batch_engine.pick_rows): greedy and sampled slots drawn on the device, ONE host read
for the N slots (was one sync per sampled slot), the same tokens as the per-slot picks (same ops, same seeded generators)."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.batch_engine import pick_rows  # noqa: E402
from kyojin_core.server.graph_engine import make_pick  # noqa: E402

READS = ("tolist", "item", "__int__", "__float__", "__bool__", "__index__")
SPS = [None, Sampling(0.8, 1.0, 0, 0.0, seed=1), Sampling(1.2, 0.9, 20, 0.0, seed=2), None, Sampling(0.7, 1.0, 0, 0.05, seed=3),
       Sampling(1.0, 0.95, 8, 0.02, seed=4)]


def slots(sps):
    return [types.SimpleNamespace(pick=None if sp is None else make_pick(sp)) for sp in sps]


def rows(n, r, V=97):
    g = torch.Generator().manual_seed(100 + r)
    return [torch.randn(V, generator=g) * 3 for _ in range(n)]


def count_reads(monkeypatch):
    reads = []
    for name in READS:
        orig = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, (lambda o, nm: lambda self, *a: (reads.append(nm), o(self, *a))[1])(orig, name))
    return reads


def test_same_tokens_as_per_slot_picks_over_rounds():
    a, b = slots(SPS), slots(SPS)                                    # two engines, same seeds
    for r in range(30):
        rs = rows(len(SPS), r)
        am = torch.stack(rs).argmax(-1).tolist()                     # the per-slot picks: one pick (or argmax) per slot
        ref = [int(sl.pick(rs[i])) if sl.pick is not None else am[i] for i, sl in enumerate(a)]
        got = pick_rows(b, rs)
        assert got == ref, (r, got, ref)
        assert all(isinstance(t, int) for t in got)
        assert got[0] == int(rs[0].argmax()) and got[3] == int(rs[3].argmax())


def test_one_host_read_for_all_slots(monkeypatch):
    sl = slots(SPS)
    rs = rows(len(SPS), 0)
    reads = count_reads(monkeypatch)
    pick_rows(sl, rs)
    assert reads == ["tolist"], reads


def test_all_greedy_and_a_pick_without_device_draw():
    rs = rows(3, 5)
    assert pick_rows(slots([None] * 3), rs) == [int(r.argmax()) for r in rs]
    custom = types.SimpleNamespace(pick=lambda row: 42)              # a pick with no .dev: its own value, placed in order
    sl = [types.SimpleNamespace(pick=None), custom, types.SimpleNamespace(pick=make_pick(Sampling(0.9, 1.0, 0, 0.0, seed=9)))]
    ref = make_pick(Sampling(0.9, 1.0, 0, 0.0, seed=9))(rs[2])
    assert pick_rows(sl, rs) == [int(rs[0].argmax()), 42, ref]


def test_make_pick_device_draw_is_the_pick():
    sp = Sampling(0.9, 0.9, 10, 0.01, seed=11)
    p1, p2 = make_pick(sp), make_pick(sp)
    for r in range(10):
        row = rows(1, r)[0]
        d = p2.dev(row)
        assert isinstance(d, torch.Tensor) and d.numel() == 1 and int(d) == p1(row)


def test_consecutive_rows_of_one_tensor_are_read_in_place():
    """the logits of a batched step reach the argmax without a copy; rows in another order, with a hole, of two tensors or strided are stacked"""
    from kyojin_core.graph.ops import get_ops
    o, lg = get_ops("torch"), torch.randn(6, 97)
    r, other = list(lg), list(torch.randn(6, 97))
    for rs, view in ((r, True), (r[2:5], True), (r[3:4], True), (r[::-1], False), (r[::2], False), (r[:2] + other[2:4], False), (list(lg.T), False), ([torch.randn(97)], False)):
        got = o.stack_rows(rs)
        assert torch.equal(got, torch.stack(rs)) and (got.untyped_storage().data_ptr() == rs[0].untyped_storage().data_ptr()) == view
