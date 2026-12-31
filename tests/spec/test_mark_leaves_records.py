# SPDX-License-Identifier: MIT
"""a prefix mark holds the recurrent state, not the per-row records a verify or a captured step writes beside it (they doubled every mark's host copy)"""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import state_iface as SI  # noqa: E402


def _state(fill):
    return {"spec": {"kind": "recurrent", "conv_k": 4}, "hist": torch.full((3, 8), float(fill)), "S": torch.full((2, 4, 4), float(fill))}


@pytest.mark.parametrize("rows", [1, 4])
def test_a_mark_of_an_armed_state_holds_the_state_alone(rows):
    st = _state(1)
    SI.arm_states({"m": st}, rows)
    kind = SI._kind_of(st)
    for k, like in kind.REC.items():                                    # what a captured one-row step holds too
        st.setdefault(k, st[like].new_full((rows, *st[like].shape), 7.0))
    snap = SI.snapshot_prefix({"m": st})
    assert set(snap["m"][1]) == {"hist", "S"}
    recs = {k: st[k] for k in kind.REC}
    st["hist"].fill_(5.0); st["S"].fill_(5.0)
    assert SI.restore_prefix({"m": st}, snap)
    assert bool((st["hist"] == 1).all()) and bool((st["S"] == 1).all())
    assert all(st[k] is v for k, v in recs.items())                     # the live records stay where a captured graph reads them


def test_a_clone_of_the_mark_arms_as_a_fresh_state_does():
    st = _state(2)
    SI.arm_states({"m": st}, 4)
    snap, new = SI.snapshot_prefix({"m": st}), {"spec": st["spec"]}
    assert SI._put_slot(new, snap["m"], st)
    fresh = _state(2)
    SI.arm_states({"m": new}, 4); SI.arm_states({"m": fresh}, 4)
    shapes = lambda s: {k: tuple(v.shape) for k, v in s.items() if hasattr(v, "shape")}
    assert shapes(new) == shapes(fresh) and bool((new["S"] == 2).all())
