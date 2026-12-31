# SPDX-License-Identifier: MIT
"""The blocks loop_control and depth_mix in front of a device's kernels: one contract, one fallback. A backend states
  gate_limits, mix_limits     what its kernels take (keys below; a missing key = any)
  gate_on(*ts)                the operands are float arrays where the launches run
  gate_launch(cur, msg, eps, down, gain, forget, norm)     -> [T, D]; norm = (weight, eps) folded in when gate_limits["norm"]
  mix_launch(states, q, eps)  -> the mixed rows, their query axis = mix_axis
  next_block(name)            the implementation behind the kernels (the next class unless the backend routes elsewhere)"""
from __future__ import annotations

from . import mixer_math as MM


def _within(lim: dict, **have) -> bool:
    """each value against its limit: a number is a maximum, a tuple the accepted values"""
    return all(v in lim[k] if isinstance(lim[k], tuple) else v <= lim[k] for k, v in have.items() if k in lim)


class LoopGateBlocks:
    gate_limits: dict = {}
    mix_limits: dict = {}
    mix_axis = 1

    def next_block(self, name):
        return getattr(super(), name)

    def loop_gate(self, cur, msg, *, eps, down, gain, forget, norm=None):
        """loop_control [+ its rmsnorm] by the kernels, None outside their contract"""
        lim = self.gate_limits
        if not self.gate_on(cur, msg, down, gain, forget) or cur.ndim != 2 or msg.shape != cur.shape or down.ndim != 2:
            return None
        (T, D), r = cur.shape, down.shape[0]
        if not (T > 0 and D > 0 and D % lim.get("step", 1) == 0 and _within(lim, width=D, rank=r, eps=eps) and down.shape[1] == 2 * D
                and tuple(gain.shape) == tuple(forget.shape) == (D, r) and gain.dtype == forget.dtype and (norm is None or lim.get("norm"))):
            return None
        return self.gate_launch(cur, msg, eps, down, gain, forget, norm)

    def loop_control(self, cur, msg, **k):
        y = self.loop_gate(cur, msg, **k)
        return self.next_block("loop_control")(cur, msg, **k) if y is None else y

    def mix_ok(self, states, queries: int, eps) -> bool:
        """the depth-mix kernel takes these states [T, D] for this many queries"""
        lim = self.mix_limits
        if not self.gate_on(*states) or states[0].ndim != 2:
            return False
        T, D = states[0].shape
        return (T > 0 and D > 0 and queries > 0 and D % lim.get("step", 1) == 0 and _within(lim, width=D, states=len(states), queries=queries, eps=eps)
                and all(s.shape == states[0].shape for s in states))

    def depth_mix(self, *states, n_query, eps, query, rows=None):
        q = MM.query_rows(query, states[0].shape[-1], rows)
        if self.mix_ok(states, q.shape[0], eps):
            return MM.per_query(self.mix_launch(list(states), q, eps), n_query, self.mix_axis)
        return self.next_block("depth_mix")(*states, n_query=n_query, eps=eps, query=query, rows=rows)
