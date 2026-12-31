# SPDX-License-Identifier: MIT
"""THE `gdn` / `gdn_batch` blocks of every backend `be`, by its state model: in-place state buffers (graph/gdn_serve) or functional (hist, S)
states on graph/rec_rows: the kernel set the backend has for these rows, else its fast delta rule between array ops, else the fp32 reference rows.

`be` supplies: gdn_inplace; functional states also gdn_kernels(x, states, T, **kw) -> kernel set or None, gdp_kernels, gdn_ops (OpTable),
gdn_fast_ok(n_k, n_v), fast_rule, capture(state, fn, arrays) and _linear(x, w)."""
from __future__ import annotations

from kyojin_core.graph import gdn_serve as _GS
from kyojin_core.graph import rec_rows as _RR


def _kernels(be, x, states, T, *, conv, A_log, dt_bias, norm, eps, gate_act, n_k, n_v, **kw):
    w = dict(conv=conv, A_log=A_log, dt_bias=dt_bias, norm=norm, eps=eps, gate_act=gate_act)
    ks = be.gdn_kernels(x, states, T, n_k=n_k, n_v=n_v, **w, **kw)
    if ks is None and be.gdn_fast_ok(n_k, n_v):
        ks = _RR.FastStages(be.gdn_ops, be.fast_rule, dtype=x.dtype, **w)
    return ks


def gdn(be, x, *, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o, gate_act="silu", n_hh=1, gate_first=False, lower_bound=None, state):
    """one session's gated-delta layer over x [T, D]"""
    geo, proj = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k), dict(qkv=qkv, z=z, a=a, b=b, o=o)
    w = dict(conv=conv, A_log=A_log, dt_bias=dt_bias, norm=norm, eps=eps)
    multi = int(n_hh) != 1 or gate_first
    if be.gdn_inplace:
        if gate_act != "silu" or multi or lower_bound is not None:
            raise NotImplementedError("gdn on in-place states: plain silu-gated delta with an unbounded decay only")
        return _GS.gdn(be, x, state=state, **geo, **proj, **w)
    if not multi and lower_bound is None:                         # the plain delta kernels take no bound: the reference rows apply it
        ks = _kernels(be, x, [state], x.shape[0], gate_act=gate_act, **geo, **proj, **w)
        if ks is not None:
            return _RR.kernel_layer(_RR.ValueKern(be, be.gdn_ops, _RR.StreamRec), ks, x, [state], x.shape[0], **proj, **geo)
    fused = multi and be.gdp_kernels(x, norm, dk=dk, dv=dv, conv_k=conv_k, n_hh=int(n_hh)) is not None
    kern = _RR.ValueKern(be, be.gdn_ops, _RR.StreamRec if fused else _RR.ValueRec)           # the reference rows keep an fp32 history and S [H, dk, dv]
    return _RR.gdn(kern, x, state=state, gate_act=gate_act, n_hh=n_hh, gate_first=gate_first, lower_bound=lower_bound, **geo, **proj, **w)


def gdn_batch(be, x, *, states, rows, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o, gate_act="silu", n_hh=1,
              gate_first=False, lower_bound=None):
    """gdn over N sessions x `rows` rows (session-major); None = the per-session gdn()"""
    geo, proj = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k), dict(qkv=qkv, z=z, a=a, b=b, o=o)
    w = dict(conv=conv, A_log=A_log, dt_bias=dt_bias, norm=norm, eps=eps)
    multi = int(n_hh) != 1 or gate_first
    if be.gdn_inplace:
        return None if gate_act != "silu" or multi or lower_bound is not None else _GS.gdn_batch(be, x, states=states, rows=rows, **geo, **proj, **w)
    kern = _RR.ValueKern(be, be.gdn_ops, _RR.StreamRec)
    if multi:
        return _RR.gdn_batch(kern, x, states=states, rows=rows, gate_act=gate_act, n_hh=n_hh, gate_first=gate_first, lower_bound=lower_bound, **geo, **proj, **w)
    if lower_bound is not None or len(states) < 2 or isinstance(rows, (list, tuple)) or x.shape[0] != len(states) * int(rows):
        return None
    T = int(rows)
    ks = _kernels(be, x, states, T, gate_act=gate_act, **geo, **proj, **w)
    return _RR.kernel_layer(kern, ks, x, states, T, **proj, **geo) if ks is not None else None


gdn_batch.arena = True                              # gdn_serve.gdn_arena (kernel state written in place)
gdn_batch.arena_verify = lambda be: True
gdn_batch.packs = lambda be: be.gdn_inplace and getattr(be.kernels(), "rule_sessions", None) is not None      # and its chain takes them together
gdn_batch.ragged = True                             # `rows` may be a list, one count per session (graph.batch.run_batch)
gdn_batch.compile_safe = True                       # shape-static branches, no host reads (the T=1 gdn() it shares is traced by the Stepper)
