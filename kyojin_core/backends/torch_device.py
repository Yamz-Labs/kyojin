# SPDX-License-Identifier: MIT
"""The one GPU device backend class of CUDA and ROCm: the kernel launches and op mixins they share. A device is a declaration on top of it: its
kernel modules `K`, its DeviceTable (backends/torch_tables), its block policy (graph/device_policy) and its attention row policy (graph/device_blocks)."""
from __future__ import annotations

import torch

from kyojin_core.backends import reference as R
from kyojin_core.backends.attn_kernels import AttnKernels
from kyojin_core.backends.exl3_kernels import Exl3Mixin
from kyojin_core.backends.foreign_quant_kernels import ForeignQuantMixin
from kyojin_core.backends.torch_fastops import TorchFastOps
from kyojin_core.backends.torch_fuse import TorchFuse
from kyojin_core.backends.torch_graph_decode_ops import MEMO_HOLDERS
from kyojin_core.backends.torch_hc_gates import HcGateBlocks
from kyojin_core.backends.torch_mixers import gated_short_conv, gated_short_conv_batch
from kyojin_core.backends.torch_tq import TorchTq
from kyojin_core.engine.kv_ring import LowRankBias
from kyojin_core.graph import conv_ring as CR
from kyojin_core.graph.arena import ArenaStates
from kyojin_core.graph.device_blocks import CaptureGate, RingShortConv
from kyojin_core.graph.token_indexer_batch import TokenIndexerBatch
from kyojin_core.kv.qc_static import QcAttnMixin


class OpStack(QcAttnMixin, TorchTq, AttnKernels, TorchFuse, TorchFastOps, TokenIndexerBatch):
    """the op mixins stacked over a reference executor: each is guarded by op + shape + device and hands over to the next class otherwise"""


# what the graph walkers bind on the backend for one run and the blocks read back from `self` (graph/exec, graph/batch, graph/round_pass, engine/stepper_ops)
RUN_CONTEXT = ("_cur_pos", "_batch_pos", "_query_pos", "_host_tokens", "_ple_rows", "_ple_dev", "_batch_pool", "_rec_cap", "_multi_lane", "_ced_ragged", "_ced_half", "_cut_seg",
               "_mrope_prompt")


def shares_run_context(cls):
    """an op stack object held by a backend (`owner`): its RUN_CONTEXT names are the owner's, read and written there. Without it a block it serves saw no
    device positions / host tokens and silently took its slow path; an unbound name raises AttributeError, so a reader's own default applies"""
    def of_owner(name):
        def get(self):
            try:
                return self.owner.__dict__[name]
            except (AttributeError, KeyError):
                raise AttributeError(name) from None

        def put(self, value):
            setattr(self.owner, name, value)
        return property(get, put)
    for name in RUN_CONTEXT:
        setattr(cls, name, of_owner(name))
    return cls


class DeviceBackend(HcGateBlocks, RingShortConv, CaptureGate, QcAttnMixin, TorchTq, ForeignQuantMixin, Exl3Mixin):
    xp = torch
    DEVICE = None                   # backends/torch_tables.DeviceTable

    def __new__(cls, *a, **k):
        be = super().__new__(cls)
        MEMO_HOLDERS.add(be)        # here: a backend of a kernel row has an __init__ of its own
        return be

    gated_short_conv, gated_short_conv_batch = gated_short_conv, gated_short_conv_batch

    def fused_patterns(self):
        """step-compiler patterns (graph/program.py) of this device"""
        from kyojin_core.backends.torch_patterns import collect
        return collect(self)

    def blocks(self):
        return dict(self.DEVICE.blocks)

    def _capture_env_ok(self) -> bool:
        return bool(self.dev.type == "cuda" and self.DEVICE.capture_env(self))

    def side_queue(self):
        """graph/side_queue: the second queue of a captured step, where the device table has it"""
        if not self.DEVICE.side_queue:
            return None
        from kyojin_core.backends.torch_side_queue import queue
        return queue()

    @staticmethod
    def side_ok(weight):
        """graph/side_queue.plan's `ok`: the trellis kernels keep one decode workspace a queue has to itself, their spans fork on their own (graph/moe_shared)"""
        from kyojin_core.backends.exl3_kernels import _all_exl3, _is_exl3_stack
        from kyojin_core.graph.side_queue import nodes_of

        def ok(step):
            ws = [weight(name) for n in nodes_of(step) for name in n.weights.values() if isinstance(name, str)]
            return not any(_all_exl3(w) or _is_exl3_stack(w) for w in ws)
        return ok

    def _packed_tile(self, T) -> dict:
        tile = self.DEVICE.prefill_tile(T)
        return {} if tile is None else {"pf_tile": tile}

    def _attn_decode(self, q, k_new, v_new, tab, sinks, pos, state, *, n_head, n_kv, head_dim, swa, window, ext, gate):
        T = q.shape[0]
        return self.K.attention_relbias_window_static(q.reshape(T, n_head, head_dim), k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim),
                                                      state["kk"], state["vv"], tab, sinks, pos, swa, window, ext, ring=bool(state.get("_ring")), gate=gate)

    def _attn_sessions(self, q, k_new, v_new, tab, sinks, pos, states, *, rows, n_head, n_kv, head_dim, window, ext, gate=None):
        from kyojin_core.backends.torch_static_store import arena_table, session_table
        if isinstance(states, ArenaStates):
            stores, sess, slots = arena_table(states)
            cap, ring = states.max_kv, bool(window)
        else:
            cap, ring, slots = max(s["kk"].shape[1] for s in states), any(s.get("_ring") for s in states), None
            stores, sess = session_table([[s[n] for s in states] for n in ("kk", "vv")], q.device, [s["kk"].shape[1] for s in states])
        if sess is None:
            return None
        B = q.shape[0]
        return self.K._kern("attn_relbias_sink_pf").attn_sessions(
            q.reshape(B, n_head, head_dim), k_new.reshape(B, n_kv, head_dim), v_new.reshape(B, n_kv, head_dim), stores, sess, min(cap, window + rows) if window else cap,
            tab, sinks, pos, window, ext, n_kv=n_kv, rows=rows, ring=ring, slots=slots, gate=gate)

    def _attn_prefill(self, q, kk, vv, tab, sinks, pos0, lo, *, n_head, head_dim, swa, window, ext):
        T = q.shape[0]
        if isinstance(tab, LowRankBias):
            return self.K.attention_relbias_window_lr(q.reshape(T, n_head, head_dim), kk, vv, tab.R, tab.tbl, sinks, pos0, lo, swa, window, ext)
        if not (q.is_cuda and head_dim in self.DEVICE.bias_head_dims):
            return R.attention_relbias_window(q, kk, vv, tab, sinks, pos0, lo, swa, window, ext)
        q = q.reshape(T, n_head, head_dim)                      # the flash kernel reads [T, heads, head_dim]; a graph hands the heads flat
        if self.DEVICE.prefill_fp16:
            q, kk, vv = q.half().contiguous(), kk.contiguous(), vv.contiguous()
            tab, sinks = None if tab is None else tab.half().contiguous(), sinks.float().contiguous()
        return self.K.attention_relbias_window(q, kk, vv, tab, sinks, pos0, lo, swa, window, ext, **(self.DEVICE.prefill_tile(T, window if swa else 0, kk.shape[1]) or {}))

    def _conv_rows(self, x, ring, taps, pos, *, dyn=None, res=None, epi=None, **rows):
        cv = self.K._kern("glue_short_conv")
        out = torch.empty(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
        return cv.conv_fused(x.float().contiguous(), ring, taps.float().contiguous(), pos, out, dyn=None if dyn is None else dyn.float().contiguous(),
                             res=res, epi=cv.EPI_NONE if epi is None else epi, **rows)

    def _conv_launch(self, x, taps, state, off, p, dyn, pos_dev):
        if pos_dev is None:
            pos_dev = CR.pos_tensor(torch, state, off, p, x.device)
        elif pos_dev.dtype not in (torch.int32, torch.int64):
            pos_dev = pos_dev.to(torch.int32)
        return self._conv_rows(x, state["ring"][:, off:off + x.shape[1]], taps, pos_dev, dyn=dyn)
