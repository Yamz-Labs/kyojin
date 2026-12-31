"""Neutral state kinds (graph/gdn_state_kinds): registered on import, CPU rewind / restore contracts."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import gdn_state_kinds as SK
from kyojin_core.spec import state_iface as SI


def test_registered_and_matching():
    assert SK.CatKV().matches({"kk": 1, "vv": 2}) and not SK.CatKV().matches({"kk": 1, "vv": 2, "n": 0})
    assert SK.GdnRecurrent().matches({"rec": 1, "conv": 2})


def test_cat_kv_rewind_keeps_prefix():
    st = {"kk": torch.arange(10.).view(1, 10, 1), "vv": torch.arange(10.).view(1, 10, 1)}
    SK.CatKV().rewind(st, {"kk": torch.zeros(1, 4, 1)}, 3)
    assert st["kk"].shape[1] == 7


def test_gdn_armed_rewind_copies_history():
    K, R, C = 3, 4, 2
    st = {"conv": torch.randn(1, C, SK._G.gdn_conv_width(K, R)), "rec": torch.randn(1, R, 1, 1, 1), "_K": K, "_hist": R, "_hT": R}
    k = SK.GdnRecurrent()
    snap = k.snapshot(st)
    assert snap == {"_armed": True}
    r1 = st["rec"][:, 2].clone()
    assert k.rewind(st, snap, 2)
    assert torch.equal(st["rec"][:, 0], r1)


def test_gated_conv_restore_in_place():
    st = {"conv": torch.ones(2, 3), "spec": {"kind": "conv", "conv_k": 4}}
    k = SI.ConvTail()
    assert k.matches(st)
    snap = k.snapshot(st)
    buf = st["conv"]
    buf.zero_()
    k.restore(st, snap)
    assert st["conv"] is buf and buf.sum() == 6
