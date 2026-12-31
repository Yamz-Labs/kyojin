# SPDX-License-Identifier: MIT
"""graph/mla_dsa_rows.attend_joined: a plain step gives back the rings the last joined verify pass kept for a rewind (they are one array for all sessions)"""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import mla_dsa_rows as R  # noqa: E402
from kyojin_core.graph import mla_dsa_state as ST  # noqa: E402


def _cache():
    cls = next(c for c in vars(ST).values() if isinstance(c, type) and "put_rings" in vars(c))
    c = cls.__new__(cls)
    c.window, c.live = [None], None
    return c


def test_a_plain_step_after_a_joined_verify_pass_keeps_no_rings():
    S, W, D = 3, 4, 2
    o = types.SimpleNamespace(attend_sessions=11, concat=torch.cat)
    o.attend_rows = lambda layer, part, q, kv, n: (q, torch.arange(len(part) * n * W * D).float().reshape(len(part) * n, W, D))
    caches = [_cache() for _ in range(S)]
    rows = [types.SimpleNamespace(place=i, st=types.SimpleNamespace(cache=c, attn=types.SimpleNamespace(layer_idx=0))) for i, c in enumerate(caches)]
    for n in (4, 1):
        x = torch.zeros(1, S * n, D)
        R.attend_joined(o, None, rows, x, x, n)
        for i, c in enumerate(caches):
            assert c.window[0][0, 0, 0] == ((i + 1) * n - 1) * W * D            # the ring behind the session's last row
            kept = c._rows_of(0)
            assert (kept.shape[0] == n) if n > 1 else (kept is None and not c._rings)
