# SPDX-License-Identifier: MIT
"""Served gdn / kda layers on IN-PLACE state buffers (conv window + recurrent S), over an OpTable `o`; stage order, gates and history policy come from
graph/gdn_block. The entry functions are bound as backend methods: `be` supplies
  kernels() -> S (conv, rule, ext.gated_delta_net_fused_op_2), glue (fused gate / cast kernels), linear, T, load, _t (weight cache), _half,
  _gated_norm, _kda_gate, state_zeros, fused_ok, fused_build, delta_kernels, capturing, _run_users, _taps_on, _chunk_ckpt."""
from __future__ import annotations

import functools

from kyojin_core.graph import gdn_ops as _G
from kyojin_core.graph.gdn_block import begin, kda_gates, live_window, mix
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import kda_rec
from kyojin_core.spec.state_iface import in_verify, tap_put, tap_take

CONV_SHORT_T = 32  # ext.gdn_fn.conv1d.MAX_CUDA_SEQLEN: up to this row count the GDN conv takes a contiguous bf16 [B, C, T] input


@functools.lru_cache(maxsize=None)
def _ops():
    return get_ops("torch")                                        # the in-place kernel sets are torch-hosted


# ---- kernel calls, one place each ----
def _conv(S, mixed, conv_state, slots, cw, *, hist=False, bias=None):
    return S.conv(mixed_qkv=mixed, conv_state=conv_state, recurrent_slots=slots, conv1d_weight=cw, conv1d_bias=bias, history=hist)


def _rule(S, mixed, beta, g, rec, slots, n_k, n_v, dk, dv, *, hist=False, params=None, channelwise=False, cumsum=False):
    return S.rule(mixed_qkv=mixed, beta=beta, g=g, recurrent_state=rec, recurrent_slots=slots, recurrent_base=None, history=hist,
                  save_state=rec is not None, num_k_heads=n_k, num_v_heads=n_v, k_dim=n_k * dk, v_dim=n_v * dv, k_head_dim=dk, v_head_dim=dv,
                  params={} if params is None else params, channelwise_g=channelwise, g_cumsum=cumsum)


def _conv_weight(o, be, conv):
    return be.T(conv).squeeze(1).contiguous()


def _slots(o, be, B, ref=None):
    """slot ids 0 (one sequence per call): a cached constant. ref=None: the HOST copy"""
    k = ("slots", B, str(None if ref is None else ref.device))
    z = be._t.get(k)
    if z is None:
        z = be._t[k] = o.zeros((B,), "int32", ref)
    return z


def _rule_params(o, be, B):
    """params of the delta rule under a graph capture: the chunk path (T >= heads, a captured prefill slice) reads the slot ids on the HOST
    (recurrent_slots_cpu.tolist(); without them it copies the device arange back = a sync, illegal while capturing). Same slots 0..B-1."""
    if not be.capturing():
        return {}
    k = ("rule_params", B)
    p = be._t.get(k)
    if p is None:
        p = be._t[k] = {"recurrent_slots": _slots(o, be, B)}
    return p


# ---- projections + gates ----
def _gate_op(o, be, b_o, a_o, dt_bias, a_log, lead, ref, scale):
    """beta (bf16) and log gamma (fp32) of fp32 b / a projections, shaped lead: the fused gate op"""
    beta, g = o.empty(lead, "bfloat16", ref), o.empty(lead, "float32", ref)
    be.kernels().ext.gated_delta_net_fused_op_2(b_o, a_o, o.cast(be.T(dt_bias), "bfloat16"), be.T(a_log), beta, g, scale)      # the op reads a bf16 dt_bias
    return beta, g


def _linear32(o, be, x, w):
    return o.contiguous(o.cast(be.linear(x, weight=w), "float32"))


def _joint_rows(o, be, x, qkv, z, a, b, dt_bias, a_log, lead, scale):
    """dense 16-bit weights under decode rows: the four projections in one launch, each stored in the type its reader takes (bf16 conv input and norm gate,
    fp32 b / a), then the gate op -> (qkv, z, beta, g), None outside the kernel's contract"""
    f = getattr(be, "rows_products", None)
    bf, f32 = o.dtype("bfloat16"), o.dtype("float32")
    r = None if f is None else f(x.reshape(-1, x.shape[-1]), [qkv, z, b, a], [bf, bf, f32, f32])
    return None if r is None else (r[0], r[1], *_gate_op(o, be, r[2].view(lead), r[3].view(lead), dt_bias, a_log, lead, x, scale))


def _is16(o, s, t):
    return o.is_dtype(s, "float16") and o.is_dtype(t, "float16")


def ba_refusal(b, a):
    """None when the b / a projections and the gate can share a launch (one fp16 [Wb; Wa]), else why not"""
    fb, fa = (getattr(w, "fmt", None) or f"as a loaded {w.dtype} tensor" for w in (b, a))
    return None if fb == "f16" and fa == "f16" else f"its two projections are stored {fb} / {fa}, the joint launch reads f16"


def joint_ba(o, be, b, a):
    """[Wb; Wa] fp16, built once per layer (the two small gdn projections as one gemv). ONE copy: when neither half is cached yet and both
    are stored fp16, T(b) / T(a) become row views of [Wb; Wa] (same dtype, shape and values as their own copies). A half already cached is
    never replaced (a captured graph may hold its pointer): then the halves stay next to the joint weight, as before."""
    k = ("ba", b.name)
    w = be._t.get(k)
    if w is None:
        kb, ka = (b.name, None), (a.name, None)
        cached = kb in be._t or ka in be._t or b.fmt != "f16" or a.fmt != "f16" or tuple(b.shape[1:]) != tuple(a.shape[1:])
        hb, ha = (be.T(b), be.T(a)) if cached else (be.load(b), be.load(a))
        w = be._t[k] = o.contiguous(o.cast(o.concat([hb, ha], 0), "float16"))
        if not cached:
            be._t[kb], be._t[ka] = w[:int(b.shape[0])], w[int(b.shape[0]):]
    return w


def project(o, be, x, *, qkv, z, a, b, dt_bias, a_log, hv, vd, beta_scale):
    """projections + gates of the gdn mixer, x [B, T, D] -> (beta, g, mixed conv input, z projection, norm gate or None): the b / a gemv + gate op
    fused where the shapes allow (one launch for single rows / spec verify rows), the casts of the conv input and the norm gate fused with them"""
    B, T, _ = x.shape
    ba_ok = ba_refusal(b, a) is None
    if ba_ok and ("ba", b.name) not in be._t:
        joint_ba(o, be, b, a)                                      # first call, before any T(b) / T(a): the halves are views of [Wb; Wa]
    if not ba_ok and (r := _joint_rows(o, be, x, qkv, z, a, b, dt_bias, a_log, (B, T, hv), beta_scale)) is not None:
        zb = r[1].view(B, T, hv, vd)
        return r[2], r[3], r[0].view(B, T, -1).transpose(1, 2), zb, zb
    qkv_o, z_o = be.linear(x, weight=qkv), be.linear(x, weight=z).view(B, T, hv, vd)
    zb = beta = g = None
    one = B * T == 1
    if ba_ok and x.shape[-1] % 1024 == 0 and (one or (B == 1 and T <= 16 and be.fused_ok(x))):        # one row, or spec verify rows: one launch
        cast = (qkv_o, z_o) if one and _is16(o, qkv_o, z_o) else None                                 # + the conv input / norm gate casts
        out = be.glue.gdn_ba_gate(x.reshape(T, -1).half(), joint_ba(o, be, b, a), hv, be.T(dt_bias), be.T(a_log), beta_scale, cast)
        beta, g = out[:2]
        if cast:
            qkv_o, zb = out[2:]
    elif ba_ok and be.fused_ok(x) and be.fused_build():
        beta, g = be.glue.gdn_gate_from_ba(x.half() @ joint_ba(o, be, b, a).T, hv, be.T(dt_bias), be.T(a_log), beta_scale)
    if beta is None:
        beta, g = _gate_op(o, be, _linear32(o, be, x, b), _linear32(o, be, x, a), dt_bias, a_log, (B, T, hv), x, beta_scale)
    else:
        beta, g = beta.view(B, T, hv), g.view(B, T, hv)
    mixed = None
    if zb is None and B * T == 1 and _is16(o, qkv_o, z_o):
        qkv_o, zb = be.glue.cast2_bf16(qkv_o, z_o)                           # the conv input and the norm gate cast in one launch (same RNE values)
    elif zb is None and 1 < T <= CONV_SHORT_T and be.fused_ok(qkv_o) and _is16(o, qkv_o, z_o):
        mixed, zb = be.glue.cast2t_bf16(qkv_o, z_o)                          # short rows (spec verify): the contiguous bf16 [B, C, T] conv input + the gate
    return beta, g, (qkv_o.transpose(1, 2) if mixed is None else mixed), z_o, zb


def project_rows(o, be, xh, *, qkv, z, a, b, dt_bias, a_log, n_v, dv):
    """projections + gates of N * rows rows at once (xh [1, NT, D]) -> (qkv conv input, beta, g, norm gate)"""
    NT = xh.shape[1]
    if ba_refusal(b, a) is not None and (r := _joint_rows(o, be, xh, qkv, z, a, b, dt_bias, a_log, (1, NT, n_v), 1.0)) is not None:
        return r[0].view(1, NT, -1), r[2], r[3], r[1].view(1, NT, n_v, dv)
    qkv_o, z_o = be.linear(xh, weight=qkv), be.linear(xh, weight=z).view(1, NT, n_v, dv)
    if NT <= 64 and ba_refusal(b, a) is None and xh.shape[-1] % 1024 == 0 and be.fused_ok(xh):
        ba = joint_ba(o, be, b, a)                                 # first call: before any T(b) / T(a)
        beta, g = be.glue.gdn_ba_gate(xh.reshape(NT, -1), ba, n_v, be.T(dt_bias), be.T(a_log), 1.0)   # the b / a linears + gates of all rows: ONE launch
        beta, g = beta.view(1, NT, n_v), g.view(1, NT, n_v)
    else:
        beta, g = _gate_op(o, be, _linear32(o, be, xh, b), _linear32(o, be, xh, a), dt_bias, a_log, (1, NT, n_v), xh, 1.0)
    if _is16(o, qkv_o, z_o):
        qkv_o, zb = be.glue.cast2_bf16(qkv_o, z_o)                           # conv input of every user + the norm gate: ONE launch, not N + 1 casts (same RNE values)
    else:
        zb = o.cast(z_o, "bfloat16")
    return qkv_o, beta, g, zb


def _norm_gate(o, be, z_o, zb):
    """the norm gate of the gdn mixer: the fused cast when there is one, else z (the norm kernels read contiguous fp16 as is) or its bf16 cast"""
    if zb is not None:
        return zb
    return z_o if _is16(o, z_o, z_o) and be.fused_ok(z_o) and z_o.is_contiguous() else o.cast(z_o, "bfloat16")


# ---- mark taps ----
def tap_windows(mixed, cstate, taps, conv_k):
    """the conv window after row r = the last conv_k conv inputs up to r -> [(mark, r, window)]"""
    o, Kc = _ops(), int(conv_k or cstate.shape[-1])
    c0 = cstate[..., :Kc]
    return [(m, r, (mixed[..., r - Kc:r] if r >= Kc else o.concat([c0[..., r:], mixed[..., :r]], -1)).to(cstate.dtype, copy=True)) for m, r in taps]


def rule_with_taps(rule, mixed, beta, g, rp, wins, rstate, T, *, split, hv, kd, vd, dev):
    """delta rule over T rows with recurrent-state taps at rows r of `wins`. split=False: the chunk kernel side-writes the state at r (ckpt list in rp);
    split=True: the rule alone runs in pieces cut at the tap rows (each piece starts from the state the previous one saved, the carry of a split prefill).
    -> (core, cks) where cks[i] = {"s": state after row r_i, ...}"""
    o = _ops()
    if not split:
        cks = [{"s": o.empty((1, hv, kd, vd), "float32", dev), "chunk": r // 64} for _, r, _ in wins]
        return rule(mixed, beta, g, {**rp, "kda_ckpt": cks}), cks
    ends = sorted({r for _, r, _ in wins})
    cuts = [e for e in ends if e < T] + [T]
    outs, snap, lo, planar = [], {}, 0, mixed.ndim == 4
    for e in cuts:
        part = mixed[:, :, lo:e] if planar else mixed[:, lo:e]
        outs.append(rule(part, beta[:, lo:e], g[:, lo:e], rp))
        if e in ends:
            snap[e] = o.cast(rstate[0, 0:1], "float32").clone()
        lo = e
    return (outs[0] if len(outs) == 1 else o.concat(outs, 1)), [{"s": snap[r], "ok": True} for _, r, _ in wins]


def _tapped(be, wins, taps, beta, g, rp, rstate, T, hv, kd, vd):
    """run(rule, mixed) of _stages with the marks of `wins`: `taps` becomes [(mark, conv window, recurrent state)]"""
    def run(rule, m):
        core, cks = rule_with_taps(rule, m, beta, g, rp, wins, rstate, T, split=not be._chunk_ckpt(), hv=hv, kd=kd, vd=vd, dev=beta.device)
        taps.clear()
        taps.extend((m, w, _ops().cast(ck["s"], rstate.dtype).reshape(1, 1, hv, kd, vd)) for (m, _, w), ck in zip(wins, cks) if ck.get("ok"))
        return core
    return run


def _packed_index(be, Ts, ref):
    """rows of N slices laid out [N, longest]: (row of the pass behind each cell, a short slice repeating its last one; 1 / 0 for a real / a padded cell; the
    real cells in pass order), kept for the layers of the pass; None = equal slices, a plain view does it"""
    if len(set(Ts)) == 1:
        return None
    held = be.__dict__.setdefault("_gdn_packed", {})
    key = (tuple(Ts), str(ref.device))
    if key not in held:
        held.clear()
        import numpy as np
        L, t, at = max(Ts), np.array(Ts)[:, None], np.concatenate([[0], np.cumsum(Ts)[:-1]])[:, None]
        cell = np.arange(L)[None]
        real = cell < t
        put = lambda a: _ops().put(a, ref.device, non_blocking=True)
        held[key] = put((at + np.minimum(cell, t - 1)).ravel()), put(real[..., None].astype("float32")), put(np.flatnonzero(real))
    return held[key]


def _packed(be, S, states, Ts, tks, p, cw, gn, *, n_k, n_v, dk, dv, conv_k):
    """prompt slices of several sessions through the conv window, the delta rule and the gated norm in one chain -> the o_proj input [1, rows, n_v * dv], or
    None: a kernel set with one sequence per rule, slices too short for its chunk kernels, or lengths so unequal that the padding costs more than it saves.
    p = (qkv, beta, g, gate) of these rows, [1, rows, ...]; tks = the marks asked of each session."""
    f, N, L = getattr(S, "rule_sessions", None), len(Ts), max(Ts, default=0)
    cuts = {r for tk in tks for _, r in tk or ()}
    if f is None or N < 2 or min(Ts) < n_v or N * L > 1.25 * sum(Ts) or len(cuts) > 3 or be.capturing():
        return None
    ops, (rows, beta, g, gate) = _ops(), p
    for st in states:
        kda_rec.settle(st)
    ix = _packed_index(be, Ts, rows)
    grid = lambda t: (t[0] if ix is None else t[0].index_select(0, ix[0])).view(N, L, *t.shape[2:])
    m, bt, gg = grid(rows), grid(beta), grid(g)
    if ix is not None:
        bt, gg = bt * ops.cast(ix[1], bt.dtype), gg * ix[1]
    k = ("slot_ids", N, str(rows.device))
    ids = be._t.get(k)
    if ids is None:
        ids = be._t[k] = ops.arange(0, N, rows.device, ops.dtype("int32"))
    cv = ops.concat([st["conv"][..., :conv_k] for st in states], 0)          # a copy: the padded rows go through it, the live windows are cut below
    out = _conv(S, ops.permute(m, 0, 2, 1), cv, ids, cw)
    o, _, after = f(out, bt, gg, ops.cast(ops.concat([st["rec"][:, 0] for st in states], 0), "float32"), cuts, n_k, dk, dv)
    for i, (st, T, tk) in enumerate(zip(states, Ts, tks)):
        mine = ops.permute(m[i:i + 1, :T], 0, 2, 1)
        *marks, (_, _, live) = tap_windows(mixed=mine, cstate=st["conv"], taps=[*(tk or ()), (None, T)], conv_k=conv_k)
        for mark, r, w in marks:
            tap_put(st, mark, {"conv": w, "rec": ops.cast(after[r if r < L else L][i:i + 1, None], st["rec"].dtype).clone()})
        st["conv"][..., :conv_k].copy_(live)
        st["rec"][:, 0].copy_(after[L][i:i + 1])
    o = o.reshape(1, N * L, n_v, dv)
    if ix is not None:
        o = o[0].index_select(0, ix[2])[None]
    return gn.forward(o, {}, gate=ops.contiguous(gate)).view(1, sum(Ts), n_v * dv)


def _asked(be, state, T, hist, dev):
    """the marks a prompt slice of T rows takes on its way (None: none, or a build without them)"""
    if state is None or hist or not be._taps_on(dev):
        return None
    state["_tap_ok"] = 64                                        # marks: the chunk kernel's state side-write, every 64 rows
    return [(m, r) for m, r in tap_take(state, T) if r % 64 == 0] or None


# ---- layers ----
def _stages(be, S, mixed, gate, beta, g, state, slots, cw, gn, *, n_k, n_v, dk, dv, hist=False, bias=None, params=None, run=None, channelwise=False, cumsum=False):
    """the stateful part of every layer below: conv window, delta rule, gated norm, one launch each over the slots of state = (conv, rec); mixed [B, C, T]
    -> the o_proj input [B, T, n_v * dv]. run(rule, mixed): how the rows go through rule(mixed, beta, g, params), default in one call"""
    conv, rec = state
    mixed = _conv(S, mixed, conv, slots, cw, hist=hist, bias=bias)
    rule = lambda m, bt, gg, prm: _rule(S, m, bt, gg, rec, slots, n_k, n_v, dk, dv, hist=hist, params=prm, channelwise=channelwise, cumsum=cumsum)
    core = run(rule, mixed) if run else rule(mixed, beta, g, params)
    return gn.forward(core, {}, gate=gate).view(core.shape[0], core.shape[1], n_v * dv)


def gdn_mixer(be, x, *, qkv, z, a, b, o, conv, a_log, dt_bias, norm, hk, hv, kd, vd, eps, conv_bias=None, beta_scale=1.0, state=None, history=False,
              flat=False, taps=None, conv_k=None):
    """gated-delta-net mixer, x [B, T, D] fp16 -> [B, T, D] ([B * T, D] when flat: the o_proj output itself, not a view of it). state = (conv_state,
    recurrent_state) or None (zero state, no write-back). history=True (speculative verify, T <= rec.shape[1]): the kernels keep the state after EACH row
    (rec[:, t + 1] after row t, the last row in rec[:, 0]; conv inputs end-aligned in the wide conv_state), so a rejected tail rewinds with one copy."""
    ops, S = _ops(), be.kernels()
    B, T, _ = x.shape

    def proj():
        return project(ops, be, x, qkv=qkv, z=z, a=a, b=b, dt_bias=dt_bias, a_log=a_log, hv=hv, vd=vd, beta_scale=beta_scale)

    def recur(p, i, sl):
        beta, g, mixed, z_o, zb = p
        cstate, rstate = (None, None) if state is None else state
        wins = tap_windows(mixed, cstate, taps, conv_k) if taps and state is not None and B == 1 and not history else None
        rp = _rule_params(ops, be, B) if state is not None else {}

        tapped = _tapped(be, wins, taps, beta, g, rp, rstate, T, hv, kd, vd) if wins else None
        core = _stages(be, S, mixed, _norm_gate(ops, be, z_o, zb), beta, g, (cstate, rstate), None if state is None else _slots(ops, be, B, x),
                       _conv_weight(ops, be, conv), be._gated_norm(norm, eps, False), n_k=hk, n_v=hv, dk=kd, dv=vd, hist=history,
                       bias=None if conv_bias is None else be.T(conv_bias), params=rp, run=tapped)
        return be.linear(core.view(B * T, hv * vd) if flat else core, weight=o)

    return mix(ops, proj, recur, lambda p, core: core)


def gdn(be, x, *, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o, state=None):
    """graph-convention gdn (x [T, D], state dict {conv, rec}, zero at start): arms the state on first touch, takes the history kernels in a verify pass,
    collects the mark taps, runs the mixer; fp16 o_proj output [T, D] (the linear's own output: no view, so no one-session cat copy downstream)"""
    T = x.shape[0]
    hist = False
    if state is not None:
        kda_rec.settle(state)
        hist = begin(state, T, in_verify(), n_k, n_v, dk, dv, conv_k, be.state_zeros(x.device, dk, dv))   # arms on first touch; _hT: eager rewinds read it
    st = None if state is None else (state["conv"], state["rec"])
    tk = _asked(be, state, T, hist, x.device)
    y = gdn_mixer(be, be._half(x)[None], qkv=qkv, z=z, a=a, b=b, o=o, conv=conv, a_log=A_log, dt_bias=dt_bias, norm=norm,
                  hk=n_k, hv=n_v, kd=dk, vd=dv, eps=eps, state=st, history=hist, flat=True, taps=tk, conv_k=conv_k)
    for m, w, s in tk or ():
        tap_put(state, m, {"conv": w, "rec": s})
    if hist:                                                     # the live window (cols [0, K)) := after all T rows; the history columns stay for a rewind
        live_window(state["conv"], conv_k)
    return y if y.ndim == 2 else y.reshape(T, -1)


def gdn_batch(be, x, *, states, rows, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o):
    """gdn over N sessions x `rows` rows (graph.batch.run_batch, rows session-major; a list: the rows of each session): the projections, gates and o_proj
    run ONCE over all rows (weights read once per step); only the conv window + delta rule + gated norm run per session on its own state (the same kernels and
    per-session layout as gdn(): verify history, conv window fix, prefix marks). None = not handled (per-row loop)."""
    from kyojin_core.graph.arena import ArenaStates
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, qkv=qkv, z=z, a=a, b=b, conv=conv, A_log=A_log, dt_bias=dt_bias, norm=norm, o=o)
    if isinstance(states, ArenaStates):
        return gdn_arena(be, x, states, rows, **kw)
    ops, S = _ops(), be.kernels()
    if getattr(S, "rule_sessions", None) is None and any(isinstance(s, dict) and s.get("_tap_rows") for s in states):
        return None                                              # marks, and a rule that takes one sequence: per session (gdn)
    NT, N = x.shape[0], len(states)
    Ts = [int(t) for t in rows] if isinstance(rows, (list, tuple)) else [int(rows)] * N
    at = [sum(Ts[:i]) for i in range(N + 1)]
    hists = [begin(st, t, in_verify(), n_k, n_v, dk, dv, conv_k, be.state_zeros(x.device, dk, dv)) for st, t in zip(states, Ts)]
    qkv_o, beta, g, zb = project_rows(ops, be, be._half(x)[None], qkv=qkv, z=z, a=a, b=b, dt_bias=dt_bias, a_log=A_log, n_v=n_v, dv=dv)
    cw, slots, gn, c = _conv_weight(ops, be, conv), _slots(ops, be, 1, x), be._gated_norm(norm, eps, False), ops.contiguous

    def one_launch(lo, hi):
        """a decode row of sessions lo..hi: conv window, delta rule, gated norm in ONE launch each (else one of each per session: 32 users, 24 layers = 1728)"""
        kt = be.delta_kernels(x, dk, dv) if hi - lo > 1 and conv_k == 4 and not any(hists[lo:hi]) else None
        if kt is None:
            return None
        from kyojin_core.graph.rec_rows import window_sessions
        sl = slice(at[lo], at[hi])
        return window_sessions(ops, kt, (qkv_o[0, sl], zb[0, sl], g[0, sl], beta[0, sl]), [(st["conv"], st["rec"]) for st in states[lo:hi]], conv=cw, norm=be.T(norm), eps=eps,
                               dtype=ops.dtype("float16"), sigmoid=False, owners=states[lo:hi], n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k)

    tks = [_asked(be, st, t, h, x.device) if t > 1 or st.get("_tap_rows") else None for st, t, h in zip(states, Ts, hists)]

    def recur(i):
        st, T, sl, tk = states[i], Ts[i], slice(at[i], at[i + 1]), tks[i]
        kda_rec.settle(st)
        mixed, bt, gg, rp = ops.permute(qkv_o[:, sl], 0, 2, 1), c(beta[:, sl]), c(g[:, sl]), _rule_params(ops, be, 1)      # gdn()'s layout: [1, C, T] view of contiguous rows
        wins = tap_windows(mixed, st["conv"], tk, conv_k) if tk else None
        core = _stages(be, S, mixed, c(zb[:, sl]), bt, gg, (st["conv"], st["rec"]), slots, cw, gn, n_k=n_k, n_v=n_v, dk=dk, dv=dv, hist=hists[i], params=rp,
                       run=_tapped(be, wins, tk, bt, gg, rp, st["rec"], T, n_v, dk, dv) if wins else None)
        for m, w, s in tk or ():
            tap_put(st, m, {"conv": w, "rec": s})
        if hists[i]:
            live_window(st["conv"], conv_k)
        return core

    lo = next((i for i, t in enumerate(Ts) if t == 1), N)              # the decoding sessions stand side by side in a pass
    hi = next((i for i in range(lo, N) if Ts[i] != 1), N)
    ones = one_launch(lo, hi)
    if ones is not None and hi - lo == N:
        return be.linear(ones[None], weight=o).reshape(NT, -1)
    rest = [i for i in range(N) if ones is None or not lo <= i < hi]
    if not any(hists[i] for i in rest) and (lo == N or lo == 0 or hi == N) and (ones is not None or lo == N):
        a0, a1 = (at[hi], NT) if lo == 0 and lo < N else (0, at[lo])                    # the prompt slices stand side by side, before or after the decode rows
        y = _packed(be, S, [states[i] for i in rest], [Ts[i] for i in rest], [tks[i] for i in rest], [t[:, a0:a1] for t in (qkv_o, beta, g, zb)], cw, gn,
                    n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k)
        if y is not None:
            if ones is not None:
                one = ops.cast(ones, y.dtype).reshape(1, hi - lo, -1)
                y = ops.concat([one, y] if lo == 0 else [y, one], 1)
            return be.linear(y, weight=o).reshape(NT, -1)
    cores = dict(zip(rest, be._run_users(len(rest), lambda j: recur(rest[j]))))
    if ones is not None:
        cores[lo] = ops.cast(ones, cores[rest[0]].dtype).reshape(1, hi - lo, -1)
    return be.linear(ops.concat([cores[i] for i in sorted(cores)], 1), weight=o).reshape(NT, -1)


def gdn_arena(be, x, A, rows, *, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o):
    """gdn_batch over the slot arena (graph/arena.py): the conv window + the delta rule of ALL sessions in ONE launch each, every session's state read
    through the device slot table A.slots. rows = 1: plain decode; rows = k + 1 inside a verify pass: the speculative verify of every session (history
    kernels: the state after each row stays in the arena slot for the rewind). x [B * rows, D]."""
    ops, S = _ops(), be.kernels()
    M, NT = int(rows), x.shape[0]
    B = NT // M
    hist = _G.verify_hist(in_verify(), M, int(A.t["rec"].shape[1]))
    if M > 1 and not hist:
        return None                                                    # a multi-row step that is not a verify: the per-row path

    def proj():
        xh = be._half(x)[None]
        r = _joint_rows(ops, be, xh, qkv, z, a, b, dt_bias, A_log, (1, NT, n_v), 1.0)
        if r is not None:
            return r
        qkv_o, z_o = be.linear(xh, weight=qkv), be.linear(xh, weight=z).view(1, NT, n_v, dv)
        beta, g = _gate_op(ops, be, _linear32(ops, be, xh, b), _linear32(ops, be, xh, a), dt_bias, A_log, (1, NT, n_v), x, 1.0)
        return qkv_o, z_o, beta, g

    def recur(p, i, sl):
        qkv_o, z_o, beta, g = p
        core = _stages(be, S, ops.permute(qkv_o.view(B, M, -1), 0, 2, 1), ops.contiguous(ops.cast(z_o, "bfloat16").view(B, M, n_v, dv)), beta.view(B, M, n_v),
                       g.view(B, M, n_v), (A.t["conv"], A.t["rec"]), A.slots, _conv_weight(ops, be, conv), be._gated_norm(norm, eps, False),
                       n_k=n_k, n_v=n_v, dk=dk, dv=dv, hist=hist)
        if hist:                                                           # the live window (cols [0, K)) := after all M rows; the history columns stay for the rewind
            cv, ids = A.t["conv"], A.slots.long()
            rw = cv.index_select(0, ids)
            live_window(rw, conv_k)
            cv.index_copy_(0, ids, rw)                                     # padding rows share the dummy slot: any winner is fine
        return core.view(1, NT, n_v * dv)

    return mix(ops, proj, recur, lambda p, core: be.linear(core, weight=o).reshape(NT, -1))


def kda_mixer(be, x, *, qkv, b, f_a, f_b, g_a, g_b, o, conv, a_log, dt_bias, norm, heads, hd, eps, lower_bound, beta_scale=1.0, state=None):
    """Kimi-delta-attention mixer (per-channel decay), x [B, T, D] fp16 -> [B, T, D]; be._kda_gate = the fused chunk-cumsum gate kernel (T >= heads)"""
    ops, S = _ops(), be.kernels()
    B, T, _ = x.shape
    cum = T >= heads

    def pair(w_a, w_b):
        return be.linear(ops.cast(be.linear(x, weight=w_a), "float16"), weight=w_b)

    def proj():
        z = pair(g_a, g_b).view(B, T, heads, hd)
        b_o = be.linear(x, weight=b)
        f = pair(f_a, f_b)
        qkv_o = be.linear(x, weight=qkv)
        beta = ops.cast(ops.sigmoid(ops.cast(b_o, "float32") * beta_scale), "bfloat16")
        g = be._kda_gate(f, dt_bias, a_log, heads, hd, lower_bound) if cum else kda_gates(ops, f, be.T(dt_bias), be.T(a_log), lower_bound, heads, hd)
        return qkv_o, z, beta, g

    def recur(p, i, sl):
        qkv_o, z, beta, g = p
        return _stages(be, S, ops.permute(qkv_o, 0, 2, 1), ops.cast(z, "bfloat16"), beta, g, state or (None, None), None if state is None else ops.zeros((B,), "int32", x),
                       _conv_weight(ops, be, conv), be._gated_norm(norm, eps, True), n_k=heads, n_v=heads, dk=hd, dv=hd, channelwise=True, cumsum=cum)

    return mix(ops, proj, recur, lambda p, core: be.linear(core, weight=o))
