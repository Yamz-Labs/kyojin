# SPDX-License-Identifier: MIT
"""Torch kit of the TurboQuant store (engine/tq_store holds the composition): tensor layout, pool (de)quantization, the capturable native / host
decode kernels and the prefill kernels. The public store functions are kyojin_core.kv.tq_static."""
from __future__ import annotations

import torch

from kyojin_core.backends import caps
from kyojin_core.backends.torch_kv import tq_attn as TA
from kyojin_core.engine import tq_store as S
from kyojin_core.kv import tq_static as _kv_tq
from kyojin_core.kv import tq_torch as TT

class _Kit(S.StoreKit):
    """the store kit of engine/tq_store: rows-layout int32 words, circular fp16 ring, one junk sink row"""
    prefix, word_dtype, ops = "tq_", "int32", "torch"

    def fmt(self, st):
        return st["_tqfmt"][:4]

    def rows(self, st, name):
        return st["tq_" + name][0]

    def dequant(self, st, which, words, scales):
        return TT.tq_read(words, scales, bits=st["_tqfmt"][0 if which == "k" else 1], dim=st["tq_sk"].shape[-1])

    def capturing(self):
        return caps.capturing()

    def device_ok(self, st, q):
        """the device-length decode kernels (capturable) serve this store on CUDA and HIP; otherwise the host-length op"""
        return caps.on_accel(q) and _kv_tq.dev_enabled(st["tq_sk"].shape[-1], *st["_tqfmt"][:2])

    def device_positions(self, q, pos, T):
        return pos.reshape(-1).to(device=q.device, dtype=torch.long) if (torch.is_tensor(pos) and pos.numel() == T) else None

    def quantize(self, rows, bits):
        w, s = TT.tq_write(rows, bits=bits)
        return w.view(torch.int32), s

    def write_rows(self, st, k_new, v_new, p):
        """raw rows at the device positions p in one launch -> the live length int32 [1]"""
        TA.write(st, k_new, v_new, p, st["tq_kw"].shape[1], st["tq_sk"].shape[-1])
        return (p[-1:] + 1).to(torch.int32)

    def decode(self, st, qh, scale, lens, bias=None):
        kb, vb, sink, window, nrm = st["_tqfmt"]
        return TA.attend(qh, (st["tq_kw"], st["tq_ks"]), (st["tq_vw"], st["tq_vs"]), (st["tq_sk"], st["tq_sv"]),
                         (st["tq_rk"], st["tq_rv"]) if nrm else None, lens, scale=scale, window=window, sink_n=sink, kbits=kb, vbits=vb, bias=bias)

    def fused_lse(self, q, k, v, scale, causal):
        """the accelerator's fused attention returns the log-sum-exp with the output; CPU / a refusal: the dense form"""
        if q.device.type == "cpu":
            return None
        try:
            r = torch.ops.aten._scaled_dot_product_efficient_attention(q[None], k[None], v[None], None, True, 0.0, causal, scale=scale)
        except Exception:
            return None
        return r[0][0].float(), r[1][0, :, :q.shape[1]].float()

    def warm(self, head_dim: int, bits: tuple, dev):
        """device constants made OUTSIDE any capture (lru-cached H2D copies)"""
        if torch.device(dev).type != "cpu":
            for b in bits:
                TT._cb(head_dim, b, torch.device(dev)), TT._mid(head_dim, b, torch.device(dev))
            TT.rot_matrix(head_dim, torch.device(dev))

    def ck_prefill(self, q, K, V, L, n_head, n_kv, head_dim):
        """attn_kernels.gqa_prompt on the decoded rows (None: the fused SDPA)"""
        if not caps.on_accel(q):
            return None
        from kyojin_core.backends.attn_kernels import gqa_prompt
        return gqa_prompt(q, K, V, L)

    def causal_sdpa(self, q, K, V, scale):
        return torch.nn.functional.scaled_dot_product_attention(q[None], K[None], V[None], is_causal=True, enable_gqa=True, scale=scale)[0]

    def masked_prefill(self, q, K, V, n0):
        from kyojin_core.backends.torch_sdpa_prefill import masked_prefill_sdpa
        return masked_prefill_sdpa(q, K, V, n0)


KIT = _Kit()
