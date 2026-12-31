"""sliding-window attention over the live store of kv/window_rows (CUDA + ROCm): the store never holds more rows than the window, so every past key is
visible and the layer runs as a full one (graph/gqa_block.attn_gqa_static: its decode, verify, prefill and tree-row kernels)"""
from __future__ import annotations

import torch

from kyojin_core.backends import caps
from kyojin_core.graph.gqa_block import attn_gqa_static
from kyojin_core.graph.poshint import host_pos0
from kyojin_core.kv import window_rows as WR


def attend(be, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, state):
    """-> [T, n_head * head_dim], or None: the ring store takes the call"""
    from kyojin_core.backends.attn_kernels import forced_impl
    T, capturing = q.shape[0], caps.capturing()
    if "kk" not in state:
        if n_head % n_kv or not caps.tile_width(head_dim) or forced_impl() == "torch":      # the reference's calls
            return None
        if capturing or allow is not None or not state.get("_win_rows") or host_pos0(be, pos) != 0:
            return None
        rows = WR.live_rows(window, max(T, int(state["_win_rows"])))
        if not rows:
            return None
        state["kk"], state["vv"] = (torch.zeros(n_kv, rows, head_dim, dtype=torch.float16, device=q.device) for _ in "kv")
        state["n"], state["_ring_win"] = 0, int(window)
    elif not capturing:
        p0 = host_pos0(be, pos)
        if state["kk"].shape[1] < p0 + T:
            WR.grow(state, p0 + T, p0)
            if state.get("_ring"):
                return None
    return attn_gqa_static(be, q, k_new, v_new, pos, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, state=state)
