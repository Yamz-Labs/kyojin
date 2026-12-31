# SPDX-License-Identifier: MIT
"""A lane put back to empty holds no KV buffer, whoever still refers to its old state dicts (CPU, no model)."""
import weakref
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_state import _fresh_state  # noqa: E402
from kyojin_core.engine.stepper_ops import snapshot_state_map  # noqa: E402


class Buf:
    """a stand-in for a KV buffer"""


def lane():
    ex = SimpleNamespace(g=SimpleNamespace(states={"kv": {}}), new_state=lambda k, spec: {}, state={"kv": {"k": Buf()}})
    return SimpleNamespace(ex=ex, n=9, _cuts=(), _cuts_of=ex.state, _mark=(ex.state, {}, 0, []))


def test_a_program_of_the_old_lanes_holds_no_buffer():
    st = lane()
    over = [st.ex.state]                                       # what a compiled round keeps of the lanes it ran last
    inner = [st.ex.state["kv"]]                                # the same with pooled recurrent states: the slots, not the map
    st._cuts = ((4, {"kv": ("dict", {"k": st.ex.state["kv"]["k"]})}),)
    buf = weakref.ref(st.ex.state["kv"]["k"])
    _fresh_state(st)
    assert buf() is None and st.n == 0 and st.ex.state["kv"] == {} and over and inner


def test_a_snapshot_keeps_its_buffers():
    st = lane()
    buf = st.ex.state["kv"]["k"]
    snap = snapshot_state_map(st.ex.state)
    _fresh_state(st)
    assert snap["kv"][1]["k"] is buf
