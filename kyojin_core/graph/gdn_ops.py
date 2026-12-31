# SPDX-License-Identifier: MIT
"""Backend-neutral GDN / GQA scheduling helpers (no framework import)."""
from __future__ import annotations

from kyojin_core.kv import window_policy as WP

def gdn_conv_width(K: int, rows: int) -> int:
    """conv_state columns for verify calls of up to `rows` rows: the live window [0, K) + K + rows - 1 history columns; rows = 1: the plain K"""
    return K if rows <= 1 else 2 * K + rows - 1


def verify_hist(verifying, T, R):
    """does a gdn call of T rows on a state armed for R rows take the per-row history kernels (spec verify)?"""
    h = bool(verifying and T > 1 and R > 1)
    if h and T > R:
        raise ValueError(f"gdn verify of {T} rows on a state armed for {R}: arm_states(states, rows) with rows >= depth + 1")
    return h


def arm(state, n_k, n_v, dk, dv, conv_k, zeros):
    """first touch of a gdn state: conv [1, C, width] + rec [1, R, n_v, dk, dv]; zeros(shape, rec) allocates"""
    R = int(state.get("_R", 1))
    state["conv"], state["rec"] = zeros((1, 2 * n_k * dk + n_v * dv, gdn_conv_width(conv_k, R)), False), zeros((1, R, n_v, dk, dv), True)
    state["_K"], state["_hist"] = conv_k, R


def hist_tail(ext, conv_k, default=None):
    """conv history after `ext` rows ([..., rows, C]): the last conv_k - 1 rows (none for conv_k <= 1)"""
    return ext[..., -(conv_k - 1):, :] if conv_k > 1 else default


class RecState:
    """a growing recurrent slot: (hist, S) as attributes, armed on first touch (rec_get)"""

    def __init__(self, spec=None):
        self.hist = self.S = None


def rec_vals(state) -> dict:
    """the values of a recurrent state by name, writable: the state itself (dict) or its attributes"""
    return state if isinstance(state, dict) else vars(state)


def _keyed(state) -> bool:
    return getattr(state, "fixed", False) or isinstance(state, dict)


def rec_peek(state):
    """(hist, S) of a recurrent state object (dict-like when fixed, else attributes), (None, None) before the first row"""
    if _keyed(state):
        return (state["hist"] if "hist" in state else None), (state["S"] if "S" in state else None)
    return getattr(state, "hist", None), getattr(state, "S", None)


def rec_get(state, init):
    """rec_peek, armed on first touch: init() -> (hist, S)"""
    hist, S = rec_peek(state)
    if S is None:
        hist, S = init()
        rec_put(state, hist, S)
    return hist, S


def rec_put(state, hist, S):
    if _keyed(state):
        state["hist"], state["S"] = hist, S
    else:
        state.hist, state.S = hist, S


def win_lo(off, T, S, window, tree):
    """first key a prompt chunk (T > 8 rows at off..off+T-1) of a sliding window can see (0 = keep all)"""
    return WP.first_key(off, T, window) if window and tree is None and T > 8 else 0
