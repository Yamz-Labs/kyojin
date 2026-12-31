# SPDX-License-Identifier: MIT
"""KYOJIN_TQ for the rel-bias + sink GQA op (attn_gqa_bias_sink, Inkling) on a GLOBAL layer.

The bias only reaches keys closer than `ext`; the TQ store keeps the last `window` rows (+ margin) in an fp16 ring, so with window >= ext every key past the
ring (pool, TurboQuant-coded) is a far key: bias 0, no mask. The decode / verify kernel (ext/csrc/kv/tq_attn.cu) adds the table to the near keys and folds the
sink logit (unscaled, zero value) into its first partial. Prefill rows (T > 8) dequantize the past to fp16 for one layer and run the backend's relbias kernel.
"""
from __future__ import annotations

import torch


def attend(be, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, glob, window, ext, state, prefill_fn):
    """-> fp32 [T, n_head*hd], or None = not a TQ case (the caller continues with its fp16 store). prefill_fn(q [T,nh,hd] fp16, K, V, tab, sinks, pos0, ext) -> fp32 [T,nh,hd]."""
    from kyojin_core.backends import caps
    from kyojin_core.kv import tq_static as TQ
    if not glob:
        return None
    on_dev = caps.on_accel(q)
    capturing = on_dev and caps.capturing()
    if not TQ.is_tq(state):
        if "kk" in state or capturing or head_dim != 128 or not on_dev:
            return None
        cfg = TQ.config()
        if not TQ.supported(n_head, n_kv, head_dim, cfg) or cfg[3] < (ext or 0) or cfg[3] <= 0:
            return None
        p0 = int(pos.reshape(-1)[0].item()) if torch.is_tensor(pos) else int(pos[0])
        if p0 != 0 or state.get("n", 0) != 0:
            return None
        TQ.alloc(state, TQ.initial_cap(q.shape[0]), n_kv, head_dim, cfg, q.device)
    T = q.shape[0]
    n0 = state.get("n", 0)
    if hasattr(tab, "materialize"):
        tab = tab.materialize()
    tabf = None if tab is None else tab.reshape(T, n_head, -1)
    snk = sinks.reshape(T, n_head)

    def _pf(qr, K, V, n0_):
        o = prefill_fn(qr.transpose(0, 1).contiguous(), K, V, tabf, snk, n0_, ext)          # [T, nh, hd] fp32
        return o.transpose(0, 1).half()

    a = TQ.attend(state, q.reshape(T, -1), k_new.reshape(T, -1), v_new.reshape(T, -1), n0, n_head=n_head, n_kv=n_kv, head_dim=head_dim,
                  op=be.attn_tq_decode, pos=pos if torch.is_tensor(pos) else None,
                  bias=(tabf, snk, int(ext or 0) if tabf is not None else 0), bias_pf=_pf)
    if not capturing:
        state["n"] = n0 + T
    return a
