# SPDX-License-Identifier: MIT
"""A spec lane that decodes plain gives up its taps (so the batched round compiles / pipelines) and gets them back for the next spec round."""
from types import SimpleNamespace

from kyojin_core.server.mlx_batch import _lane_plain, _lane_spec


def _st():
    ex = SimpleNamespace(capture={"h1", "h2"}, captured={"h1": 1})
    return SimpleNamespace(ex=ex, drafter=object(), spec_depth=3, aux=("h1", "h2"), _spec_cfg=None)


def test_plain_then_spec_roundtrip():
    st = _st()
    dr, cap, capd = st.drafter, st.ex.capture, st.ex.captured
    _lane_plain(st)
    assert st.drafter is None and st.spec_depth == 0 and not st.aux and not st.ex.capture and not st.ex.captured
    _lane_plain(st)                                          # idempotent: the stash is kept
    _lane_spec(st)
    assert st.drafter is dr and st.spec_depth == 3 and st.aux == ("h1", "h2") and st.ex.capture is cap and st.ex.captured is capd
    _lane_spec(st)                                           # no-op once restored
    assert st.drafter is dr


def test_lane_without_taps_untouched():
    st = SimpleNamespace(ex=SimpleNamespace(capture=set(), captured={}), drafter=None, spec_depth=0, aux=(), _spec_cfg=None)
    _lane_plain(st)
    assert getattr(st, "_spec_cfg", None) is None
    _lane_spec(st)


def test_a_copy_lane_without_taps_gives_up_its_drafter():
    """a drafter that reads no taps (prompt copies) also keeps the batched plain round from compiling (decode_plan.lane_ok)"""
    st = SimpleNamespace(ex=SimpleNamespace(capture=set(), captured={}), drafter=object(), spec_depth=2, aux=(), _spec_cfg=None)
    dr = st.drafter
    _lane_plain(st)
    assert st.drafter is None and st.spec_depth == 0
    _lane_plain(st)
    _lane_spec(st)
    assert st.drafter is dr and st.spec_depth == 2
