"""One tap-name resolver for the torch / mlx block drafters and the DFlash2 head (spec/block_draft.graph_tap_names)."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")
from kyojin_core.spec import block_draft as BD
from kyojin_core.spec.heads import block_drafter as TB


def _g(*nodes):
    return NS(nodes=[NS(block=b, ins=i, outs=o) for b, i, o in nodes])


def test_plain_and_stream_graphs_share_one_resolver():
    plain = _g(("layer", ["x"], ["l0.out"]), ("layer", ["l0.out"], ["l3.out"]))
    assert BD.graph_tap_names([0, 3], plain) == ("l0.out", "l3.out")
    stream = _g(("expand_streams", [], ["s"]), ("layer", ["s"], ["l2.out"]), ("hc_gated_mix", ["l2.out"], ["mixed", "gate"]))
    assert BD.graph_tap_names([2], stream) == ("mixed",)
    assert TB.tap_names is BD.tap_names
    with pytest.raises(KeyError):
        BD.graph_tap_names([9], plain)
    with pytest.raises(ValueError, match="for a tap"):
        BD.graph_tap_names([9], plain, ValueError, " for a tap")
    mlx = pytest.importorskip("mlx.core")  # noqa: F841
    from kyojin_core.spec.heads import block_drafter as MB
    assert MB.tap_names is BD.tap_names
