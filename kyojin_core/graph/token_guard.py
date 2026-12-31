# SPDX-License-Identifier: MIT
"""The non-finite logit guard, written once: a row with no logit above -inf (all NaN / -inf) gives NO_TOKEN, never token 0.
Session.push ends that reply with NON_FINITE_ERROR. Every check is a lazy device op: no host read of its own."""
from __future__ import annotations

from kyojin_core.graph.ops import ops_of

NO_TOKEN = -1                        # the Metal sampling kernels write it as uint32 0xFFFFFFFF
NON_FINITE_ERROR = "non-finite logits: no logit of the reply's row is above -inf (NaN / -inf), no token can be chosen"


def is_token(tok: int) -> bool:
    """False for NO_TOKEN, in its signed or uint32 form"""
    return 0 <= tok < 0x80000000


def token_argmax(x):
    """argmax along the last axis of a logits array (mlx / torch / numpy), NO_TOKEN where the winner is not above -inf"""
    o = ops_of(x)
    if o is not None:
        return o.token_argmax(x)
    import numpy as np
    x = np.asarray(x)
    am = x.argmax(-1)
    best = np.take_along_axis(x, np.expand_dims(am, -1), -1)[..., 0]
    return np.where(best > -np.inf, am, NO_TOKEN)


def draw_valid(o, probs, draw):
    """draw(probs) -> one token per row, NO_TOKEN for a row that holds no probability mass (what a non-finite logits row gives: NaN or all 0).
    Such a row is drawn as uniform, so the library's draw neither raises for the whole batch nor picks token 0"""
    ok = probs.sum(-1) > 0
    tok = draw(o.where(ok[..., None], probs, 1.0)).reshape(-1)
    return o.where(ok.reshape(-1), tok, NO_TOKEN)
