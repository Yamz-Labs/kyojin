# SPDX-License-Identifier: MIT
"""Entries of the latent-attention layers, once for every backend: rotary heads, absorbed MLA, the per-token key indexer. A backend adds launches, the
absorb weights and the key stores through the hooks of LatentMixerBlocks."""
from __future__ import annotations

import numpy as np

from kyojin_core.graph.mla_forward import mla_graph
from kyojin_core.graph.mrope import head_rows
from kyojin_core.graph.sparse_mla import rope_positions
from kyojin_core.graph.tokidx import buffered
from kyojin_core.graph.weight_cache import cast_weight


class LatentMixerBlocks:
    MLA_OPS = None                    # the op table of mla_graph with the backend's MLA kernels
    state_only = False                # set around a fill's last stateful node: attention writes its key rows and returns None
    mla_masked = False                # the store has no kernel: every step takes the masked dense route

    def rope_launch(self, x, pos, *, dims, base, mode, head_major=False):
        """x [T, H, hd] roped at pos [T] (rope_split's channel layout) in the backend's rope kernel, None = the array form"""
        return None

    def mla_weights(self, q, H, R, nope, k_b, v_b, kv_b): return k_b, v_b            # (k_b [H, R, nope], v_b [H, vd, R]) resident, kv_b split
    def mla_store(self, state, pos, R): return state                                 # the store mla_graph writes
    def index_keys(self, x, state): raise NotImplementedError                        # the tokidx.KeyStore of an indexer state

    def rope_heads(self, x, pos, rope_pos=None, *, dims, base, head_dim=None, mode="neox", mrope_section=None, mrope_interleaved=True):
        """rotate partial / full rotary dims of each head (head_dim; None = x is [T, dims] or [T, H, dims]). mode norm = consecutive pairs on the trailing
        `dims` (MLA nope | pe), neox = split halves (the first `dims`), proportional = zero-padded inv_freq over the full head_dim.
        rope_pos int [3, T] (graph/mrope.py): equal axes take the plain rope, unequal ones the sectioned rope. A traced step cannot look: its device array is
        text rows, unless the stepper marks the prompt rows of an image request (self._mrope_prompt)."""
        o, xh = self.OPS, x.reshape(x.shape[0], -1, head_dim or x.shape[-1])
        if rope_pos is not None:
            dev = o.is_tensor(rope_pos)
            text = dev and o.TRACES and not getattr(self, "_mrope_prompt", False)
            rows = rope_pos if dev else o.as_long(np.asarray(rope_pos), o.device_of(x))
            pos = head_rows(o, rows, (mrope_section, mrope_interleaved), dims // 2, text or mrope_section is None)
            if o.POS_CONTIGUOUS and not text and pos.ndim == 1:
                pos = np.array(pos)                                  # looked at above: its offset is a host int
        y = self.rope_launch(xh, pos, dims=dims, base=base, mode=mode) if getattr(pos, "ndim", 1) == 1 else None
        return (rope_positions(o, xh, pos, dims=dims, mode=mode, base=base) if y is None else y).reshape(x.shape)

    def attn_mla(self, q, kva, pos, allow=None, *, n_head, kv_lora, rope_dim, window, rope_base=1e4, masked=False, k_b=None, v_b=None, kv_b=None,
                 sinks=None, state, **_):
        """q [T, H * hd] (its tail already roped), kva [T, R + rope] = [normed latent | un-roped key pe], k_b / v_b [H, R, nope] / [H, vd, R], or the combined kv_b"""
        o, T = self.OPS, q.shape[0]
        if k_b is not None or kv_b is not None:
            k_b, v_b = self.mla_weights(q, n_head, kv_lora, q.reshape(T, -1).shape[1] // n_head - rope_dim, k_b, v_b, kv_b)
        store, roped = self.mla_store(state, pos, kv_lora), not o.POS_CONTIGUOUS
        if roped and rope_dim:                                       # one position per row; else mla_graph ropes at the store's offset
            kva = o.concat([kva[:, :kv_lora], self.rope_heads(kva[:, kv_lora:kv_lora + rope_dim], pos, dims=rope_dim, base=rope_base, mode="norm")], -1)
        if self.mla_masked and hasattr(allow, "to_dense_mask"):
            allow = allow.to_dense_mask(store.n + T, o.device_of(kva))
        return mla_graph(self.MLA_OPS, q, kva, pos, allow, n_head=n_head, kv_lora=kv_lora, rope_dim=rope_dim, window=window, rope_base=rope_base,
                         masked=masked or self.mla_masked, k_b=k_b, v_b=v_b, sinks=sinks, state=store, rope_q=False, rope_k=not roped, state_only=self.state_only)

    def token_indexer(self, x, pos, *, n_head, head_dim, top_k, eps, q_norm, q_norm_bias, wq, wk, k_norm, k_norm_bias, wts, state=None):
        """DSA lightning indexer, per-token keys: None while N <= top_k, else the selection. The norm weights are widened once, not at every step"""
        o, cache, state = self.OPS, self.__dict__.setdefault("_indexer_w32", {}), {} if state is None else state
        qn, qb, kn, kb = (cast_weight(o, cache, w, "float32") for w in (q_norm, q_norm_bias, k_norm, k_norm_bias))
        pos = o.cast(pos, o.INDEX) if o.is_tensor(pos) else o.as_long(pos, o.device_of(x))
        return buffered(o, lambda a, w: self.linear(a, weight=w), self.index_keys(x, state), x, pos, n_head=n_head, head_dim=head_dim, top_k=top_k, eps=eps,
                        q_norm=qn, q_norm_bias=qb, wq=wq, wk=wk, k_norm=kn, k_norm_bias=kb, wts=wts, state=state)
