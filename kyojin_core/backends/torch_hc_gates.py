# SPDX-License-Identifier: MIT
"""CUDA / ROCm loop-control, depth-mix and hyper-connection blocks: what the Triton / HIP kernels take and how they are launched (contract and fallback:
graph/loop_gates, graph/hc_mix)."""
from __future__ import annotations

import functools

import torch

from kyojin_core.graph.hc_mix import GatedMixBlocks
from kyojin_core.graph.loop_gates import LoopGateBlocks

_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


class HcGateBlocks(LoopGateBlocks, GatedMixBlocks):
    """the loop-control / depth-mix / hyper-connection blocks of the device backends. Hooks: K (the module holding the fused / prefill entry points),
    _ref_call(name, ...) (the next implementation of a block when the call is outside the kernels' contract)."""
    gate_limits = dict(step=32, width=4096, rank=(64,), eps=(1e-6,))
    mix_limits, mix_axis = dict(step=128, width=4096, states=10, eps=(1e-6,)), 0

    def next_block(self, name):
        return functools.partial(self._ref_call, name)

    def gate_on(self, *ts):
        return all(torch.is_tensor(t) and t.is_cuda and t.dtype in _FLOATS for t in ts)

    def gate_launch(self, cur, msg, eps, down, gain, forget, norm):
        if cur.shape[0] <= 8:
            return self.K.loop_control_fused(cur, msg, down, gain, forget, self._ctl)
        return self.K.loop_control_prefill(cur, msg, down, gain, forget, self._ctl, eps=eps)

    def mix_launch(self, states, q, eps):
        return self.K.depth_mix_fused(states, q.contiguous()) if states[0].shape[0] <= 8 else self.K.depth_mix_prefill(states, q, eps=eps)

    def mix_kit(self):
        try:
            from kyojin_core.backends.fastops_triton import MIX
        except ImportError:                          # no triton
            return None
        return MIX

    def _mix_reference(self, x, **kw):
        return self._ref_call("hc_gated_mix", x, **kw)
