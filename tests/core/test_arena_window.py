# SPDX-License-Identifier: MIT
"""windowed attention in the slot arena: taken when the backend's hook says it takes a window, its fp16 ring kept by the session (graph/arena)"""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.arena import SlotArena  # noqa: E402


@pytest.mark.parametrize("window_hook", [True, False])
def test_a_window_needs_a_hook_that_takes_it(window_hook):
    def hook():
        pass
    hook.arena = True
    if window_hook:
        hook.arena_window = lambda be: True
    node = types.SimpleNamespace(state="a", block="attn_gqa", params={"window": 512}, weights={}, ins=("q", "k", "v", "pos"), outs=("a",))
    graph = types.SimpleNamespace(nodes=[node])
    why = SlotArena(graph, 2, 4096, "cpu").why_not(types.SimpleNamespace(attn_gqa_batch=hook), types.SimpleNamespace(g=graph))
    assert why is None if window_hook else "window" in why


def test_a_ring_store_stays_the_session_s_own():
    node = types.SimpleNamespace(state="a", block="attn_gqa", params={"window": 512})
    ar = SlotArena(types.SimpleNamespace(nodes=[node]), 2, 4096, "cpu")
    assert ar._own("a", {"kk": torch.zeros(2, 1536, 64, dtype=torch.float16), "_ring": 1536})
