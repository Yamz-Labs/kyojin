# SPDX-License-Identifier: MIT
"""THE `gdn` / `kda` layers over a recurrent state (hist [conv_k - 1, C], S [H, dk, dv]), one and N sessions, with kernels or without.

Row-wise part once over all rows (projections, gates, o_proj), stateful part per session: decode / verify rows and long prompt chunks on the
backend's delta-rule kernels `kt`, else the fp32 reference rule (graph/gdn_block, block_math). `be` supplies: OPS, linear,
delta_kernels(x, dk, dv) -> kernel module | None, chunk_rows(...), chunk_marks(x, dk), gate_kernels(x) -> kernel module | None, is_array(w), rec = how the state is
held (InPlaceRec: buffers written in place; ValueRec / StreamRec: new arrays put back).

One-launch kernel sets (`ks`, a module or an object) all have one contract, run by kernel_rows / kernel_sessions:
  RECORDS                                   what an armed verify of an in-place state records: "rows" | "replay"
  rows(p, hist, S, rec, **kw)               one session's rows -> (o_proj input, hist, S); p = the row-wise inputs, rows first
  sessions(p, hists, Ss, T, **kw)           N sessions x T rows in one launch -> (o_proj input, hists, Ss), None = one launch per session
  batches(T, **kw)                          may the row-wise part run once over all sessions for calls of T rows?
`Stages` writes rows() once for the sets made of three launches (front, delta rule, gated norm)."""
from __future__ import annotations

import functools
import itertools

from kyojin_core.graph import block_math as _BM
from kyojin_core.graph import gdn_block as _GB
from kyojin_core.graph import gdn_ops as _G
from kyojin_core.graph.fixed_state import row
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.stored_linear import stream_linear
from kyojin_core.graph.weight_cache import held
from kyojin_core.spec import kda_rec
from kyojin_core.spec.state_iface import in_verify, tap_device, tap_put, tap_take


def _is(x, dtype: str) -> bool:
    return str(x.dtype).endswith(dtype)


def _new_state(o, state, rows_dtype, rows, C, n_v, dk, dv, conv_k):
    if "hist" not in state:
        state["hist"] = o.zeros((conv_k - 1, C), rows_dtype, rows)
        state["S"] = o.zeros((n_v, dk, dv), "float32", rows)


class InPlaceRec:
    """state dict of buffers with a fixed address; an armed verify records its rows in the state"""

    @staticmethod
    def open(o, state, rows, dtype, n_v, dk, dv, conv_k):
        """-> (rows as the reference rule reads them, hist, S), armed on first touch"""
        _new_state(o, state, dtype, rows, rows.shape[1], n_v, dk, dv, conv_k)
        kda_rec.settle(state)
        return rows, state["hist"], state["S"]

    @staticmethod
    def touch(o, state, rows, dtype, n_v, dk, dv, conv_k):
        """open() for a batched launch that takes a state with kept rows: made on first touch, not settled"""
        _new_state(o, state, dtype, rows, rows.shape[1], n_v, dk, dv, conv_k)

    @staticmethod
    def put(state, hist, S):
        for key, new in (("hist", hist), ("S", S)):
            if new is not state[key]:                                      # a kernel that wrote the buffers hands them back
                state[key].copy_(new)

    @staticmethod
    def capture(state, rewind, arrays):
        """the rows a rewind re-runs: none, the state kind restores its own records"""

    @staticmethod
    def pool(T):
        """the stacked state of all sessions of this node, None: each session holds its own"""
        return None

    @staticmethod
    def records(o, state, rows, how):
        """the record buffers of an armed verify, else None. "rows": (history, S) after every row (the rewind copies row keep - 1 back);
        "replay": the state itself, whose _hrec / _srec / _xrec take S0 and the input rows (spec/kda_rec)"""
        T = rows.shape[0]
        if how == "replay":
            return state if 1 < T <= 8 and state["hist"].shape[0] == 3 and kda_rec.armed(state, T) else None
        if "_gdp" not in state:
            state["_gdp"] = o.zeros((1,), "float32", rows)                 # marks the slot for state_iface.GdpRecurrent (spec rewind)
        hr, sr = state.get("_hrec"), state.get("_srec")
        ok = (T > 1 and hr is not None and sr is not None and hr.shape[0] >= T and sr.shape[0] >= T and hr.shape[1:] == state["hist"].shape
              and sr.shape[1:] == state["S"].shape)
        return (hr, sr) if ok else None

    @staticmethod
    def record(state, S, ext, k, g, v, beta, conv_k):
        """armed verify: replay records (spec/kda_rec), S = the state before the rows"""
        T = k.shape[0]
        if T >= 2 and kda_rec.armed(state, T) and state["_hrec"].shape[1:] == state["hist"].shape:
            kda_rec.record_torch(state, S, k[:, :, 0], g, v[:, :, 0], beta)
            for t in range(T - 1):
                state["_hrec"][t].copy_(ext[t + 1:t + conv_k])

    @staticmethod
    def kda_kernels(x, mixed, state, **kw):
        """the kernel set that takes the whole kda layer between qkv and o_proj, None = kda_proj + delta_rows"""
        return None

    @staticmethod
    def kda_decay(o, f, dt_bias, A_log, lower_bound, heads, dk):
        from kyojin_core.ext.portable_glue import kda_gates          # one portable core, array ops elsewhere
        return kda_gates(f, dt_bias, A_log, lower_bound, heads, dk)

    rule = staticmethod(_BM.delta_rule)


class ValueRec:
    """functional states (graph/gdn_ops.rec_get / rec_put), fp32 rows and history. be._rec_cap collects the rewind of a verify step (spec/kda_rec.capture)"""

    def __init__(self, be, ops):
        self.be, self.o = be, ops

    def s_shape(self, n_v, dk, dv):
        return n_v, dk, dv

    def pool(self, T):
        """one-row rounds over pooled states: the stacked {"hist" [N, conv_k - 1, C], "S" [N, ...]} of this node (inputs of the traced round)"""
        bp, cur = getattr(self.be, "_batch_pool", None), getattr(self.be, "_cur", None)
        return bp["rec"].get(cur.state) if bp is not None and cur is not None and T == 1 else None

    def open(self, o, state, rows, dtype, n_v, dk, dv, conv_k):
        C = rows.shape[1]
        hist, S = _G.rec_get(state, lambda: (o.zeros((max(conv_k - 1, 0), C), "float32", rows), o.zeros(self.s_shape(n_v, dk, dv), "float32", rows)))
        return o.cast(rows, "float32"), hist, S

    put = staticmethod(_G.rec_put)

    def capture(self, state, rewind, arrays):
        if arrays[0].shape[0] > 1:                                         # a one-row step has nothing to cut back
            kda_rec.capture(self.be, state, rewind, arrays)

    kda_kernels = staticmethod(InPlaceRec.kda_kernels)
    kda_decay = staticmethod(_GB.kda_gates)
    records = staticmethod(lambda o, state, rows, how: None)
    record = staticmethod(lambda *a: None)
    rule = staticmethod(_BM.delta_rule)


class StreamRec(ValueRec):
    """functional states of the fused kernels: rows and history in the stream dtype, S [1, H, dv, dk] fp32"""

    def s_shape(self, n_v, dk, dv):
        return 1, n_v, dv, dk

    def open(self, o, state, rows, dtype, n_v, dk, dv, conv_k):
        init = lambda: (o.zeros((conv_k - 1, rows.shape[1]), dtype, rows), o.zeros(self.s_shape(n_v, dk, dv), "float32", rows))
        return (rows, *_G.rec_get(state, init))


class ValueKern:
    """the `be` of the layers below for a backend with functional states"""
    delta_kernels = gate_kernels = staticmethod(lambda *a, **k: None)
    is_array = staticmethod(lambda w: False)

    def __init__(self, be, ops, rec=ValueRec):
        self.OPS, self._be, self.rec = ops, be, rec(be, ops)
        self.gdp_kernels = getattr(be, "gdp_kernels", self.gate_kernels)

    def linear(self, x, *, weight):
        return self._be._linear(x, weight)


def _geo(kw):
    return kw["n_v"], kw["dk"], kw["dv"], kw["conv_k"]


def _keep(rec, ks, state, p, hist, S, kw):
    """store one session's new state; functional states also declare the rewind of a verify step (the same kernel on the kept rows)"""
    rec.capture(state, functools.partial(_GB.replay, lambda *a: ks.rows(a[:-2], *a[-2:], None, **kw)[1:]), p)
    rec.put(state, hist, S)


def kernel_rows(be, ks, p, state, **kw):
    """one session's rows p through the one-launch kernels `ks` on its own state -> the o_proj input"""
    o, rec = be.OPS, be.rec
    _, hist, S = rec.open(o, state, p[0], p[0].dtype, *_geo(kw))
    y, hist, S = ks.rows(p, hist, S, rec.records(o, state, p[0], ks.RECORDS), **kw)
    _keep(rec, ks, state, p, hist, S, kw)
    return y


def one_launch(be, ks, p, states, T, **kw):
    """N sessions x T rows (p session-major) in one launch of `ks`, every row bitwise kernel_rows() of its session. None = one launch per session
    (records of verify rows `ks` does not write for several sessions, or the states do not share a layout)"""
    o, rec = be.OPS, be.rec
    pool = rec.pool(T)
    if pool is not None:
        y, pool["hist"], pool["S"] = ks.sessions(p, pool["hist"], pool["S"], T, **kw)
        return y
    late = ks.lazy(states, T)                                                 # their stores may be put off: nothing to settle
    hists, Ss = zip(*[(st["hist"], st["S"]) if late else rec.open(o, st, p[0], p[0].dtype, *_geo(kw))[1:] for st in states])
    rows = p[0][:T]
    recs = [rec.records(o, st, rows, ks.RECORDS) for st in states]
    if any(r is not None for r in recs):                                      # an armed verify: in one launch where the set writes every session's records
        out = None if any(r is None for r in recs) else ks.verify(p, hists, Ss, recs, T, **kw)
    else:
        out = ks.sessions(p, hists, Ss, T, **kw, **({"late": late} if late else {}))
    if out is None:
        return None
    y, new_h, new_S = out
    if new_S is not Ss:
        for i, st in enumerate(states):
            _keep(rec, ks, st, tuple(t[i * T:(i + 1) * T] for t in p), new_h[i], new_S[i], kw)
    return y


def kernel_sessions(be, ks, p, states, T, **kw):
    """one_launch, else kernel_rows per session on the shared row-wise inputs"""
    y = None if isinstance(T, list) else one_launch(be, ks, p, states, T, **kw)
    if y is not None:
        return y
    return _GB.mix(be.OPS, lambda: p, lambda p, i, sl: kernel_rows(be, ks, tuple(t[sl] for t in p), states[i], **kw), lambda p, y: y, n=len(states), rows=T)


class Stages:
    """a kernel set for T rows of N sessions (p: the row-wise inputs, session-major; p[1] the gate input), over a backend's launches:
      one(p, hist, S, T, N, **geo)          the whole step in one launch -> (o_proj input, hist, S), None = the stages
      front(p, hist, rec, T, N, **geo)      conv window + what the rule reads -> (rows for the rule, history)
      rule(rows, S, rec, T, N, **geo)       the recurrence -> (out, S)
      norm(out, z, T=T, **geo)              -> the o_proj input
      gather(p, hists, Ss, T, **geo)        N sessions' states as one (hist, S) of the launches, None = one launch per session
      scatter(hist, S, hists, Ss)           -> their new states
      verify(p, hists, Ss, recs, T, **geo)  `sessions` of an armed verify, each session's rewind records written; None = one launch per session"""
    RECORDS = "replay"

    @staticmethod
    def lazy(states, T):
        """the kept-row buffers of every session when this set's batched launch puts their stores off, else None"""
        return None

    @staticmethod
    def batches(T, **geo):
        return True

    def one(self, p, hist, S, T, N, **geo):
        return None

    def gather(self, p, hists, Ss, T, **geo):
        return None

    def scatter(self, hist, S, hists, Ss):
        return hists, Ss

    def verify(self, p, hists, Ss, recs, T, **geo):
        return None

    def _run(self, p, hist, S, rec, T, N, geo):
        done = self.one(p, hist, S, T, N, **geo)
        if done is not None:
            return done
        seq, hist = self.front(p, hist, rec, T, N, **geo)
        out, S = self.rule(seq, S, rec, T, N, **geo)
        return self.norm(out, p[1], T=T, **geo), hist, S

    def rows(self, p, hist, S, rec, **geo):
        return self._run(p, hist, S, rec, p[0].shape[0], 1, geo)

    def sessions(self, p, hists, Ss, T, **geo):
        st = self.gather(p, hists, Ss, T, **geo)
        if st is None:
            return None
        y, hist, S = self._run(p, *st, None, T, len(Ss), geo)
        return y, *self.scatter(hist, S, hists, Ss)

    def project(self, be, x, N, *, qkv, z, a, b):
        """x [N * T, D] -> p, the row-wise inputs"""
        with _GB.same_rows(be, x):
            return (*_GB.proj_multi(be, x, qkv, z), *self.gate_rows(be, x, N, a, b))

    def finish(self, be, y, w):
        return be.linear(y, weight=w)


class DeltaStages(Stages):
    """the delta-rule kernels `kt` over in-place states: a gdn (n_v heads over n_k keys, scalar decay) or kda (n_k = n_v, per-channel decay) layer,
    p = (mixed, z, g, beta)"""

    def __init__(self, o, kt, taps, *, norm, eps, dtype, sigmoid):
        self.o, self.kt, self.taps, self.out = o, kt, taps, (norm, eps, dtype)
        self.sigmoid = sigmoid

    def lazy(self, states, T):
        if T != 1 or not hasattr(self.kt, "kda_settle") or any(kda_rec.live(st) is None for st in states) or not self.kt.put_off([kda_rec.live(st) for st in states]):
            return None
        keeps = [kda_rec.keep_of(st) for st in states]
        return None if None in keeps else (keeps, states)

    def sessions(self, p, hists, Ss, T, late=None, **geo):
        st = self.gather(p, hists, Ss, T, **geo)
        if st is None:
            return None
        (S, table), keep = st[1], None
        if late:
            keep = tuple(self.kt.session_offsets(bufs) for bufs in zip(*late[0]))
            if None in keep:
                return None
            for s in late[1]:
                s[kda_rec.SCALAR] = p[2].ndim == 2
        y, _, _ = self._run(p, st[0], (S, table, keep), None, T, len(Ss), geo)
        return y, hists, Ss

    def gather(self, p, hists, Ss, T, *, conv_k, **_):
        """one row per session; the session dim is on the grid, each session's own hist / S is reached through an address table"""
        tabs = self.kt.session_tables(hists, Ss) if T == 1 and conv_k == 4 else None
        return tabs and ((hists[0], tabs[0]), (Ss[0], tabs[1]))

    def front(self, p, hist, rec, T, N, *, n_k, n_v, dk, dv, conv_k):
        mixed, _, g, beta = p
        (h0, table), C = hist if isinstance(hist, tuple) else (hist, None), mixed.shape[1]
        fixed = conv_k == 4 and tuple(h0.shape) == (3, C)
        if fixed and T <= 8:
            if isinstance(rec, dict) and isinstance(rec.get("_hrec"), tuple):
                h_rec, h_tab = rec["_hrec"]
                q, k, v = self.kt.kda_conv_norm_step(mixed, h0, self.taps, n_k, n_v, dk, dv, h_rec=h_rec, table=table, h_rec_table=h_tab)
            else:
                q, k, v = self.kt.kda_conv_norm_step(mixed, h0, self.taps, n_k, n_v, dk, dv, h_rec=rec["_hrec"] if rec else None, table=table)
        elif fixed and n_v % n_k == 0 and C == 2 * n_k * dk + n_v * dv:
            q, k, v = self.kt.kda_conv_norm_prefill(mixed, h0, self.taps, n_k, dk, dv, n_v=n_v)      # one kernel instead of ~15 elementwise ops
        else:
            _, nh, q, k, v = _GB.ref_front(self.o, h0, mixed, self.taps, conv_k, n_k, n_v, dk, dv, flat=True)
            h0.copy_(nh)
        return (q, k, v, g, beta), hist

    def rule(self, seq, S, rec, T, N, **_):
        S0, table, keep = S if isinstance(S, tuple) else (S, None, None)
        if isinstance(rec, dict) and isinstance(rec.get("_srec"), tuple):
            s_rec, sr_tab = rec["_srec"]
            x_rec, xr_tab = rec["_xrec"]
            out = self.kt.kda_recurrence(S0, *seq, s_rec=s_rec, x_rec=x_rec, table=table, keep=keep, rec_tables=(sr_tab, xr_tab))
        else:
            out = self.kt.kda_recurrence(S0, *seq, s_rec=rec["_srec"] if rec else None, x_rec=rec["_xrec"] if rec else None, table=table, keep=keep)
            if rec:
                rec["_xg"], rec["_xk"] = seq[3].ndim == 2, "triton"
        return out, S

    def norm(self, out, z, T=None, **_):
        return self.kt.kda_gated_rmsnorm(out, z.reshape(out.shape), *self.out, gate_sigmoid=self.sigmoid, rows_of=T)


class ProductStages(Stages):
    """the gated DeltaProduct layer, p = (mixed, z, a, b); besides the launches of Stages:
      portable(h, z, w, eps, ...)            graph/glue_ops.gated_norm on the backend's launcher, None = not this call
      norm_launch(out, z, w, eps, dtype, ..) the backend's own norm for the dtype pairs the portable core does not take, None = the array form"""
    RECORDS, ops = "rows", ""

    @functools.cached_property
    def o(self):
        return get_ops(self.ops)

    def norm_launch(self, out, z, w, eps, dtype, **kw):
        return None

    def norm(self, out, z, *, n_v, dv, norm, eps, gate_act, gate_first, dtype, **_):
        o, w = self.o, self.o.contiguous(norm.reshape(-1))
        kw = dict(wmod=n_v if w.shape[0] == n_v * dv else 0, sigmoid_gate=gate_act == "sigmoid", gate_first=bool(gate_first))
        out, z = o.contiguous(out).reshape(-1, dv), o.contiguous(z).reshape(-1, dv)
        y = self.portable(out, z, o.cast(w, "float32"), eps, **kw) if z.dtype == dtype else None
        if y is None:
            y = self.norm_launch(out, z, w, eps, dtype, **kw)
        if y is None:
            y = o.cast(_BM.gated_rmsnorm(o, o.cast(out, "float32").reshape(-1, n_v, dv), z, norm, eps, gate_act, gate_first), dtype)
        return y.reshape(-1, n_v * dv)


class FastStages(Stages):
    """a backend's own delta rule fast(q, k, v, gamma, beta, S) in the stream dtype over functional states, between array ops: one conv front end and
    one norm for all sessions. p = (mixed, z, gamma, beta)"""

    def __init__(self, o, fast, *, conv, A_log, dt_bias, norm, eps, gate_act, dtype):
        self.o, self.fast, self.conv, self.gate = o, fast, conv, (A_log, dt_bias)
        self.out, self.dt = (norm, eps, gate_act), dtype

    def gate_rows(self, be, x, N, a, b):
        beta, g = _GB.gates(self.o, be.linear(x, weight=b), be.linear(x, weight=a), *self.gate)
        return self.o.exp(g), self.o.cast(beta, self.dt)

    def rows(self, p, hist, S, rec, **geo):
        y, hists, Ss = self.sessions(p, [hist], [S], p[0].shape[0], **geo)
        return y, hists[0], Ss[0]

    def sessions(self, p, hists, Ss, T, *, n_k, n_v, dk, dv, conv_k):
        o, (mixed, z, g, beta), N = self.o, p, len(Ss)
        lists = isinstance(Ss, (list, tuple))                               # else the stacked arrays of a pooled round
        ext = o.concat([o.stack(hists, 0) if lists else hists, mixed.reshape(N, T, -1)], 1)          # [N, conv_k - 1 + T, C]
        seq = (*_GB.front(o, ext, self.conv, T, conv_k, n_k, n_v, dk, dv, self.dt), g, beta)
        outs, new = zip(*[self.fast(*(t[i * T:(i + 1) * T] for t in seq), Ss[i] if lists else Ss[i:i + 1]) for i in range(N)])
        core = outs[0] if N == 1 else o.concat(outs, 0)
        y = _BM.gated_rmsnorm(o, o.cast(core, "float32"), z, *self.out)
        nh = _G.hist_tail(ext, conv_k)
        return o.cast(y.reshape(N * T, n_v * dv), self.dt), hists if nh is None else nh, new if lists else o.concat(new, 0)


def kernel_layer(be, ks, x, states, T, *, qkv, z, a, b, o, **geo):
    """one gdn layer on the kernel set `ks` over len(states) sessions x T rows: projections and o_proj once over all rows"""
    N = len(states)
    p = ks.project(be, x, N, qkv=qkv, z=z, a=a, b=b)
    return ks.finish(be, kernel_rows(be, ks, p, states[0], **geo) if N == 1 else kernel_sessions(be, ks, p, states, T, **geo), o)


def take_marks(state, rows, step=1, most=None):
    """the prefix-cache marks inside this call's rows, [(mark, row)]: the path can save the state at every multiple of `step`, `most` times a call"""
    if not tap_device(rows.device):
        return []
    state["_tap_ok"] = step
    return [(mk, r) for mk, r in tap_take(state, rows.shape[0]) if r % step == 0][:most]


def put_mark(state, mk, r, S, rows):
    """save (S, the conv window) after row r of the call, r past one window"""
    tap_put(state, mk, {"S": S, "hist": rows[r - state["hist"].shape[0]:r].to(state["hist"].dtype, copy=True)})


def prompt_rows(kt, mixed, g, beta, state, taps, heads, dk, dv):
    """long prompt rows of a kda layer: fused conv + norm kernel, then the recurrence"""
    q, k, v = kt.kda_conv_norm_prefill(mixed, state["hist"], taps, heads, dk, dv)
    return kt.kda_recurrence(state["S"], q, k, v, g, beta)


def delta_sessions(be, p, states, *, conv, norm, eps, dtype, sigmoid, **geo):
    """one decode row per session in one launch per stage. None = no kernels, or the states do not share a layout: the per-session loop runs"""
    mixed = p[0]
    kt = be.delta_kernels(mixed, geo["dk"], geo["dv"])
    if kt is None:
        return None
    ks = DeltaStages(be.OPS, kt, conv.reshape(mixed.shape[1], geo["conv_k"]), norm=norm, eps=eps, dtype=dtype, sigmoid=sigmoid)
    return one_launch(be, ks, p, states, 1, **geo)


def window_sessions(o, kt, p, windows, *, conv, norm, eps, dtype, sigmoid, owners=(), **geo):
    """delta_sessions for states held as (conv window [1, C, W >= conv_k] with the newest row in column conv_k - 1, S [1, R, n_v, dk, dv]) buffers of the
    served kernels (graph/gdn_serve): the same launches on views of them. None = one launch per session.
    owners: the sessions' state dicts, when the store of S may be put off (kda_rec.keep_of)"""
    k = geo["conv_k"]
    states = [{"hist": c[0, :, 1:k].transpose(0, 1), "S": r[0, 0]} for c, r in windows]
    ks = DeltaStages(o, kt, conv.reshape(p[0].shape[1], k), norm=norm, eps=eps, dtype=dtype, sigmoid=sigmoid)
    late = ks.lazy(owners, 1) if owners else None
    if late is None:
        for st in owners:
            kda_rec.settle(st)
    y = ks.sessions(p, [s["hist"] for s in states], [s["S"] for s in states], 1, late=late, **geo)
    return None if y is None else y[0]


# ---- gdn ----
def gdn_proj(be, x, n_v, qkv, z, a, b, A_log, dt_bias, lower_bound=None):
    """gdn row-wise part: mixed qkv [T, C], gate input zz [T, n_v dv], decay g and beta [T, n_v]"""
    kt = be.gate_kernels(x)
    if kt is not None and lower_bound is None and kt.gdn_gates_proj_ok(x, a, b, A_log, dt_bias):
        return *_GB.proj_multi(be, x, qkv, z), *kt.gdn_gates_proj(x, a, b, A_log, dt_bias)      # step rows, one session or many: a / b projections + gates, one launch (was 5)
    mixed, zz, a_raw, b_raw = _GB.proj_multi(be, x, qkv, z, a, b)
    if kt is not None and lower_bound is None and a_raw.shape == b_raw.shape and len(A_log) == a_raw.shape[1] == len(dt_bias):
        g, beta = kt.gdn_gates(a_raw, b_raw, A_log, dt_bias)                  # one launch (was ~8 elementwise)
    else:
        beta, g = _GB.gates(be.OPS, b_raw, a_raw, A_log, dt_bias, lower_bound)
    return mixed, zz, g, beta


def gdp_rows(be, mixed, zz, g, beta, state, *, n_k, n_v, dk, dv, conv_k, eps, conv, norm, gate_act, n_hh, gate_first, dtype):
    """gated DeltaProduct, one session's T rows (graph/gdn_block.gdp_rows, fp32 state)"""
    o = be.OPS
    mixed, hist, S = be.rec.open(o, state, mixed, mixed.dtype, n_v, dk, dv, conv_k)
    recs = be.rec.records(o, state, mixed, "rows")

    def record(t, ext, S):
        recs[0][t].copy_(ext[t + 1:t + conv_k])
        recs[1][t].copy_(S)
    out, nh, S_new = _GB.gdp_rows(o, mixed, zz, g, beta, hist, S, conv, conv_k=conv_k, n_k=n_k, n_v=n_v, dk=dk, dv=dv,
                                  n_hh=n_hh, eps=eps, norm=norm, gate_act=gate_act, gate_first=gate_first, record=record if recs else None)
    be.rec.put(state, nh, S_new)
    return o.cast(out, dtype)


def delta_rows(be, p, state, y16=False, **kw):
    """_delta_rows, cut at the prefix-cache marks when its kernels write no state inside a call: only this stage runs in pieces, the projections around it read
    their weights once (else the whole forward is cut: Qwen 27B EXL3, 4 prompts of 213 rows: 19 passes instead of 2)"""
    mixed, g, dk = p[0], p[2], kw["dk"]
    T = mixed.shape[0]
    if T == 1 or be.delta_kernels(mixed, dk, kw["dv"]) is None or (g.ndim == 2 and be.chunk_marks(mixed, dk)):
        return _delta_rows(be, p, state, y16=y16, **kw)
    state["_tap_ok"] = 1
    marks = {r: mk for mk, r in tap_take(state, T)}
    if not marks:
        return _delta_rows(be, p, state, y16=y16, **kw)
    ys, a = [], 0
    for r in sorted({*marks, T}):
        ys.append(_delta_rows(be, tuple(t[a:r] for t in p), state, **kw))
        if r in marks:
            kda_rec.settle(state)                                  # a one-row piece may have put its store off
            tap_put(state, marks[r], {n: state[n].clone() for n in ("S", "hist")})
        a = r
    return be.OPS.concat(ys, 0)


def _delta_rows(be, p, state, *, n_k, n_v, dk, dv, conv_k, eps, conv, norm, gate_act, dtype, wide=False, y16=False):
    """gdn / kda stateful part for one session's T rows p = (mixed, z, g, beta), g [T, n_v] or per key channel [T, n_v, dk]: conv window + delta rule +
    gated rmsnorm -> the o_proj input [T, n_v * dv].
    wide: mixed / z are kept fp16 projections of `dtype` rows (the decode kernels widen on load, the other paths widen them here);
    y16: the T <= 8 decode paths write the o_proj input in fp16 (the EXL3 o_proj rounds its input to fp16 the same way)"""
    o, (mixed, z, g, beta) = be.OPS, p
    T, C = mixed.shape
    if T == 1 and conv_k == 4 and isinstance(state, dict) and "S" in state:    # a decode row of an armed state: the batched launch, whose store may be put off
        kt = be.delta_kernels(state["S"], dk, dv)
        if kt is not None:
            ks = DeltaStages(o, kt, conv.reshape(C, conv_k), norm=norm, eps=eps, dtype=o.dtype("float16") if y16 else dtype, sigmoid=gate_act == "sigmoid")
            if ks.lazy([state], 1):                                        # asked before open(), which stores the kept rows
                y = one_launch(be, ks, p, [state], 1, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k)
                if y is not None:
                    return y
    rows, hist, S = be.rec.open(o, state, mixed, dtype if wide else mixed.dtype, n_v, dk, dv, conv_k)
    taps, geo = conv.reshape(C, conv_k), dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k)
    kt = be.delta_kernels(S, dk, dv)
    few = kt is not None and conv_k == 4 and T <= 8
    if wide and not few:
        rows = mixed = o.cast(mixed, dtype)
        z = o.cast(z, dtype)
    if kt is not None:
        ks, out = DeltaStages(o, kt, taps, norm=norm, eps=eps, dtype=o.dtype("float16") if y16 and few else dtype, sigmoid=gate_act == "sigmoid"), None
        if T > 8 and conv_k == 4 and dk == dv and n_v % n_k == 0 and C == 2 * n_k * dk + n_v * dv:            # a long prompt chunk
            if g.ndim == 3:
                out = prompt_rows(kt, mixed, g, beta, state, taps, n_v, dk, dv)
            else:
                out = be.chunk_rows(mixed, state, taps, g, beta, n_k, n_v, dk, dv)
        return ks.norm(out, z) if out is not None else kernel_rows(be, ks, (mixed, z, g, beta), state, **geo)
    b32 = o.cast(beta, "float32")[:, :, None]
    out, nh, S_new, q, k, v, ext = _GB.ref_step(o, rows, z, g, b32, hist, S, taps, eps=eps, norm=norm, gate_act=gate_act, rule=be.rec.rule, **geo)
    be.rec.record(state, S, ext, k, g, v, beta, conv_k)
    be.rec.capture(state, functools.partial(_GB.rewind, o, conv_k, functools.partial(be.rec.rule, o)), (rows, q, k, v, g, b32))
    be.rec.put(state, nh, S_new)
    return o.cast(out.reshape(T, n_v * dv), dtype)


def delta_slices(be, p, states, Ts, *, n_k, n_v, dk, dv, conv_k, eps, conv, norm, gate_act, dtype, wide=False):
    """prompt slices of several sessions, Ts rows each, in one launch per stage, the prefix-cache marks inside them saved on the way; None = session by session"""
    o, (mixed, z, g, beta), f = be.OPS, p, getattr(be, "chunk_sessions", None)
    kt, C = None if f is None else be.delta_kernels(mixed, dk, dv), mixed.shape[1]
    if kt is None or conv_k != 4 or g.ndim != 2 or in_verify() or C != 2 * n_k * dk + n_v * dv or not f.takes(mixed, Ts, n_k, n_v, dk, dv):
        return None
    for st in states:
        be.rec.open(o, st, mixed, dtype if wide else mixed.dtype, n_v, dk, dv, conv_k)
        st["_tap_ok"] = 1
    asked = [dict((r, mk) for mk, r in tap_take(st, t)) for st, t in zip(states, Ts)]
    done = f(mixed, states, Ts, [tuple(sorted(a)) for a in asked], conv.reshape(C, conv_k), g, beta, n_k, n_v, dk, dv)
    for (s, r), (S, hist) in done[1].items():
        tap_put(states[s], asked[s][r], {"S": S, "hist": hist})
    ks = DeltaStages(o, kt, None, norm=norm, eps=eps, dtype=dtype, sigmoid=gate_act == "sigmoid")
    return ks.norm(done[0], o.cast(z, dtype) if wide else z)


def delta_batch(be, p, states, T, *, wide=False, **kw):
    """delta_rows over N sessions x T rows, p session-major: one decode row each in one launch per stage where the kernels take it, else session by session.
    T a list, the rows of each session: its runs of decode rows, and its runs of prompt slices (delta_slices), each in one launch per stage"""
    if isinstance(T, list) and len(set(t == 1 for t in T)) == 2:
        ys, i, a = [], 0, 0
        for one, run in itertools.groupby(T, lambda t: t == 1):
            run = list(run)
            j, b = i + len(run), a + sum(run)
            ys.append(delta_batch(be, tuple(t[a:b] for t in p), states[i:j], 1 if one else run, wide=wide, **kw))
            i, a = j, b
        return be.OPS.concat(ys, 0)
    if isinstance(T, list) and len(T) > 1 and (y := delta_slices(be, p, states, T, wide=wide, **kw)) is not None:
        return y
    if T == 1:
        touch = getattr(be.rec, "touch", be.rec.open)
        for st in states:
            touch(be.OPS, st, p[0], kw["dtype"] if wide else p[0].dtype, *_geo(kw))
        sig = {k: v for k, v in kw.items() if k != "gate_act"}
        y = delta_sessions(be, p, states, sigmoid=kw["gate_act"] == "sigmoid", **sig)
        if y is not None:
            return y
    return _GB.mix(be.OPS, lambda: p, lambda p, i, sl: delta_rows(be, tuple(t[sl] for t in p), states[i], wide=wide, **kw), lambda p, y: y, n=len(states), rows=T)


def _k16in(be, x, w) -> bool:
    """the backend keeps this gdn projection's output fp16 for fp32 rows (plan_graph _k16i): delta_rows widens it off the decode kernels"""
    return _is(x, "float32") and getattr(w, "name", None) in getattr(getattr(be, "owner", None), "_k16i", ())


def _gdp_fused(be, x, norm, dk, dv, conv_k, n_hh):
    """the backend's one-launch gated DeltaProduct kernels for these rows, else None"""
    return be.gdp_kernels(x, norm, dk=dk, dv=dv, conv_k=conv_k, n_hh=int(n_hh))


def _gdp_proj(be, gp, x, qkv, z, a, b, rows, kw):
    """-> (the row-wise inputs p, the kernel set's extra arguments). A set that can compute the gate projections inside its step
    (takes_gates, for every row count of the call) gets x in their two places and the weights as `gates`"""
    takes = getattr(gp, "takes_gates", None)
    if takes is not None and all(takes(x, a, b, t, **kw) for t in rows):
        return (*_GB.proj_multi(be, x, qkv, z), x, x), {"gates": (a, b)}
    return tuple(_GB.proj_multi(be, x, qkv, z, a, b)), {}


def gdn(be, x, *, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o, gate_act="silu", n_hh=1, gate_first=False, lower_bound=None, state):
    """Qwen3.5 / Qwen4Exp gated delta-net layer. n_hh > 1 / gate_first: the gated DeltaProduct form (spec gdn doc), reference rows."""
    if int(n_hh) != 1 or gate_first:
        gp = _gdp_fused(be, x, norm, dk, dv, conv_k, n_hh)
        if gp is not None:                              # conv + scan + gated norm in static launches (capture-safe)
            kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm, A_log=A_log, dt_bias=dt_bias, gate_act=gate_act,
                      n_hh=int(n_hh), gate_first=bool(gate_first), lower_bound=lower_bound, dtype=x.dtype)
            p, gates = _gdp_proj(be, gp, x, qkv, z, a, b, [x.shape[0]], kw)
            y = kernel_rows(be, gp, p, state, **kw, **gates)
            return stream_linear(be, y, o, x)
        mixed, zz, g, beta = gdn_proj(be, x, n_v, qkv, z, a, b, A_log, dt_bias, lower_bound)
        y = gdp_rows(be, mixed, zz, g, beta, state, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm, gate_act=gate_act,
                     n_hh=int(n_hh), gate_first=bool(gate_first), dtype=x.dtype)
        return stream_linear(be, y, o, x)
    mixed, zz, g, beta = gdn_proj(be, x, n_v, qkv, z, a, b, A_log, dt_bias, lower_bound)
    own = getattr(be, "owner", None)
    y16 = _is(x, "float32") and getattr(o, "name", None) in getattr(own, "_k16", ())           # o output kept fp16 for its add (exl3_kernels._keep16)
    y = delta_rows(be, (mixed, zz, g, beta), state, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm, gate_act=gate_act,
                 dtype=x.dtype, wide=_k16in(be, x, qkv), y16=y16)
    out = be.linear(y, weight=o)
    if y16 and _is(y, "float16") and _is(out, "float16"):
        import weakref
        own._k16_out = weakref.ref(out)                                                        # as _keep16 marks it for an fp32 input
    return out


def _rows_of(rows):
    """the `rows` of a batch hook: one count for every session, or a list with each session's own"""
    return [int(r) for r in rows] if isinstance(rows, (list, tuple)) else int(rows)


def gdn_batch(be, x, *, states, rows, n_k, n_v, dk, dv, conv_k, eps, qkv, z, a, b, conv, A_log, dt_bias, norm, o, gate_act="silu", n_hh=1,
              gate_first=False, lower_bound=None):
    """gdn over N sessions x `rows` rows (graph.batch.run_batch, rows session-major): the qkv / z / a / b projections, the gates and o_proj run ONCE
    over all N * rows rows; only the conv window + delta rule run per session on its own state. `rows` a list: the rows of each session (prompt slices of a mixed
    pass; 16 prompts of 138..169 rows on gfx1151: whole pass 1970 -> 1484 ms). None = not handled (per-session loop)."""
    from kyojin_core.graph.arena import ArenaStates
    if isinstance(states, ArenaStates):                 # functional states as slot-arena rows
        if int(n_hh) != 1 or gate_first:
            gp = _gdp_fused(be, x, norm, dk, dv, conv_k, n_hh)
            if gp is None:
                return None
            kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm, A_log=A_log, dt_bias=dt_bias, gate_act=gate_act,
                      n_hh=int(n_hh), gate_first=bool(gate_first), lower_bound=lower_bound, dtype=x.dtype)
            p, gates = _gdp_proj(be, gp, x, qkv, z, a, b, [int(rows)], kw)
            tabs = gp.arena_tables(p, states) if rows == 1 else None
            if tabs is None:                            # a verify, or a history dtype the one launch does not read
                y = arena_session_rows(states, p, int(rows), be, lambda p, st: kernel_rows(be, gp, p, st, **kw, **gates))
            else:
                y = gp._run(p, *tabs, None, 1, len(states), {**kw, **gates})[0]
            return stream_linear(be, y, o, x)
        kt = be.delta_kernels(x, dk, dv)
        if kt is None:
            return None
        p = gdn_proj(be, x, n_v, qkv, z, a, b, A_log, dt_bias, lower_bound)
        ks = DeltaStages(be.OPS, kt, conv.reshape(p[0].shape[1], conv_k), norm=norm, eps=eps, dtype=x.dtype, sigmoid=gate_act == "sigmoid")
        hist, S = (states.t["hist"][0], states.addresses("hist")), (states.t["S"][0], states.addresses("S"), None)
        if rows != 1:                                   # a verify: in-place address-table launches when the records fit (zero copy); else per-slot fallback
            r_int = int(rows)
            C = p[0].shape[1]
            rkeys = ("hist", "S", "_hrec", "_srec", "_xrec")
            if (1 < r_int <= 8 and conv_k == 4 and getattr(kt, "SESS_VERIFY", False) and all(k in states.t for k in rkeys)
                    and tuple(states.t["hist"].shape[1:]) == (3, C) and tuple(states.t["S"].shape[1:]) == (n_v, dk, dv)
                    and tuple(states.t["_hrec"].shape[2:]) == (3, C) and tuple(states.t["_srec"].shape[2:]) == (n_v, dk, dv)
                    and int(states.t["_xrec"].shape[2]) == kda_rec.xrec_width(n_v, dk, dv)
                    and states.t["S"].dtype == p[2].dtype and states.t["_srec"].dtype == p[2].dtype and states.t["_xrec"].dtype == p[2].dtype
                    and states.t["_hrec"].shape[1] >= r_int and states.t["_srec"].shape[1] >= 1 and states.t["_xrec"].shape[1] >= r_int
                    and all(states.t[k].is_contiguous() and states.t[k].data_ptr() % 64 == 0
                            and (states.t[k].stride(0) * states.t[k].element_size()) % 64 == 0 for k in rkeys)):
                rec = {k: (states.t[k][0], states.addresses(k)) for k in ("_hrec", "_srec", "_xrec")}
                states.t["_marks"] = {"_xg": p[2].ndim == 2, "_xk": "triton"}
                y = ks._run(p, hist, S, rec, r_int, len(states), dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k))[0]
                return be.linear(y, weight=o)
            y = arena_delta_rows(be, p, states, r_int, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm, gate_act=gate_act, dtype=x.dtype,
                                 wide=_k16in(be, x, qkv))
            return be.linear(y, weight=o)
        y = ks._run(p, hist, S, None, 1, len(states), dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k))[0]
        return be.linear(y, weight=o)
    N, T = len(states), _rows_of(rows)
    if N < 2 or x.shape[0] != (sum(T) if isinstance(T, list) else N * T):
        return None
    if int(n_hh) != 1 or gate_first:                    # gated DeltaProduct: only its kernels batch the sessions
        gp = _gdp_fused(be, x, norm, dk, dv, conv_k, n_hh)
        kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm, A_log=A_log, dt_bias=dt_bias, gate_act=gate_act,
                  n_hh=int(n_hh), gate_first=bool(gate_first), lower_bound=lower_bound, dtype=x.dtype)
        if gp is None or not all(gp.batches(t, **kw) for t in (T if isinstance(T, list) else [T])):
            return None
        p, gates = _gdp_proj(be, gp, x, qkv, z, a, b, T if isinstance(T, list) else [T], kw)
        return stream_linear(be, kernel_sessions(be, gp, p, states, T, **kw, **gates), o, x)
    y = delta_batch(be, gdn_proj(be, x, n_v, qkv, z, a, b, A_log, dt_bias, lower_bound), states, T, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=norm,
                    gate_act=gate_act, dtype=x.dtype, wide=_k16in(be, x, qkv))
    return be.linear(y, weight=o)


# ---- kda (GLM-5 Kimi delta attention) ----
def kda_proj(be, x, heads, dk, dv, f_a, f_b, g_a, g_b, b, A_log, dt_bias, lower_bound):
    """kda row-wise part after qkv: output gate z [T, heads, dv], decay g [T, heads, dk] fp32 (or what the delta rule of `be.rec`
    reads), beta [T, heads] fp32"""
    o = be.OPS
    T = x.shape[0]
    ws = (f_a, g_a, b)
    fused = (T <= 8 and be.gate_kernels(x) is not None and all(be.is_array(w) and w.ndim == 2 and w.device == x.device for w in ws)
             and f_a.shape[1] == g_a.shape[1] == b.shape[1] and f_a.dtype == g_a.dtype == b.dtype)
    if fused:                                       # decode rows: the three gate inputs through one product over the concatenated weights
        fgb = be.linear(x, weight=held(be.__dict__.setdefault("_kda_fgb", {}), ws, "fgb", lambda: o.contiguous(o.concat(ws, 0))))
        nf, ng = f_a.shape[0], g_a.shape[0]
        fa_o, ga_o, b_o = fgb[:, :nf], fgb[:, nf:nf + ng], fgb[:, nf + ng:]
    else:
        ga_o, b_o, fa_o = be.linear(x, weight=g_a), be.linear(x, weight=b), be.linear(x, weight=f_a)
    z = be.linear(ga_o, weight=g_b).reshape(T, heads, dv)
    beta = o.sigmoid(o.cast(b_o, "float32"))                                                   # [T, heads]
    f = be.linear(fa_o, weight=f_b)
    return z, be.rec.kda_decay(o, f, dt_bias, A_log, lower_bound, heads, dk), beta


def kda(be, x, *, heads, dk, dv, conv_k, eps, qkv, f_a, f_b, g_a, g_b, b, conv, A_log, dt_bias, o_norm, o, state, lower_bound=-5.0):
    mixed = be.linear(x, weight=qkv)
    ks = be.rec.kda_kernels(x, mixed, state, heads=heads, dk=dk, dv=dv, conv_k=conv_k, eps=eps, f_a=f_a, f_b=f_b, g_a=g_a, g_b=g_b, b=b, conv=conv, A_log=A_log,
                            dt_bias=dt_bias, o_norm=o_norm, lower_bound=lower_bound)
    if ks is not None:
        y = kernel_rows(be, ks, ks.project(be, x, mixed), state, n_k=heads, n_v=heads, dk=dk, dv=dv, conv_k=conv_k)
    else:
        p = mixed, *kda_proj(be, x, heads, dk, dv, f_a, f_b, g_a, g_b, b, A_log, dt_bias, lower_bound)
        y = delta_rows(be, p, state, n_k=heads, n_v=heads, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=o_norm, gate_act="sigmoid", dtype=x.dtype)
    return be.linear(y, weight=o)


def kda_batch(be, x, *, states, rows, heads, dk, dv, conv_k, eps, qkv, f_a, f_b, g_a, g_b, b, conv, A_log, dt_bias, o_norm, o, lower_bound=-5.0):
    """kda over N sessions x `rows` rows (session-major), laid out as gdn_batch. Without it every projection ran as N one-row GEMVs per layer
    (GLM-5.3 decode_batch n=4: 36% of the step in single-row EXL3 GEMVs). None = not handled (per-session loop)."""
    N, T = len(states), _rows_of(rows)
    if N < 2 or x.shape[0] != (sum(T) if isinstance(T, list) else N * T):
        return None
    if isinstance(T, list) and be.rec.kda_kernels is not InPlaceRec.kda_kernels:
        return None                                     # this backend's kernel sets take one row count per call: per-session loop
    pool = be.rec.pool(T)
    if pool is not None:                                # packed states: every session's part, read by whatever path takes the rows
        states = [{"hist": row(pool["hist"], i), "S": pool["S"][i:i + 1]} for i in range(N)]
    mixed = be.linear(x, weight=qkv)
    ks = be.rec.kda_kernels(x, mixed, states[0], rows=T, heads=heads, dk=dk, dv=dv, conv_k=conv_k, eps=eps, f_a=f_a, f_b=f_b, g_a=g_a, g_b=g_b, b=b, conv=conv,
                            A_log=A_log, dt_bias=dt_bias, o_norm=o_norm, lower_bound=lower_bound)
    if ks is not None:
        return be.linear(kernel_sessions(be, ks, ks.project(be, x, mixed), states, T, n_k=heads, n_v=heads, dk=dk, dv=dv, conv_k=conv_k), weight=o)
    p = mixed, *kda_proj(be, x, heads, dk, dv, f_a, f_b, g_a, g_b, b, A_log, dt_bias, lower_bound)
    y = delta_batch(be, p, states, T, n_k=heads, n_v=heads, dk=dk, dv=dv, conv_k=conv_k, eps=eps, conv=conv, norm=o_norm, gate_act="sigmoid", dtype=x.dtype)
    if pool is not None:
        pool["hist"], pool["S"] = be.OPS.stack([st["hist"] for st in states], 0), be.OPS.concat([st["S"] for st in states], 0)
    return be.linear(y, weight=o)


gdn_batch.packs = lambda be: not in_verify()        # its projections run once over the decode rows and the prompt slices of a pass; so does its chain where `chunk_sessions` is there
gdn_batch.ragged = kda_batch.ragged = True          # `rows` may be a list, one count per session (graph.batch.run_batch)


def arena_delta_rows(be, p, A, T, **kw):
    """delta_rows of T rows a session over slot-arena functional states: the address tables of the delta kernels take one row (arena_session_rows)"""
    return arena_session_rows(A, p, T, be, lambda p, st: delta_rows(be, p, st, **kw))


def arena_session_rows(A, p, T, be, call):
    """call(p, state) as each bucket row's own T-row call over slot-arena functional states (A: graph/arena.ArenaStates): its buffers (and rewind records)
    are gathered, run and written back. p session-major [B * T, ...]"""
    keys = [k for k in A.t if k != "_marks"]
    got = {k: A.take(k) for k in keys}
    seen = [None] * len(A)

    def recur(p, i, sl):
        st = {k: got[k][i] for k in keys}
        y = call(tuple(t[sl] for t in p), st)
        for k in keys:
            if st[k].data_ptr() != got[k][i].data_ptr():          # a state model that replaces its arrays
                got[k][i].copy_(st[k])
        seen[i] = {k: st[k] for k in ("_xg", "_xk", "_xd") if k in st}
        return y

    y = _GB.mix(be.OPS, lambda: p, recur, lambda p, y: y, n=len(A), rows=T)
    if A.at is None:
        for k in keys:
            A.put(k, got[k])
    if seen[0]:
        A.t["_marks"] = seen[0]
    return y


def _gdn_gated(p) -> bool:
    return int(p.get("n_hh", 1)) != 1 or bool(p.get("gate_first"))


def _gdn_arena_kernels(be, probe, p) -> bool:
    """the functional path needs the delta (or DeltaProduct) kernels: none for a tensor of the arena's device / a head shape = refused up front"""
    if be.gdn_inplace:
        return True
    dk, dv = int(p["dk"]), int(p["dv"])
    if not _gdn_gated(p):
        return be.delta_kernels(probe, dk, dv) is not None
    return hasattr(_gdp_fused(be, probe, probe, dk, dv, int(p["conv_k"]), int(p.get("n_hh", 1))), "arena_tables")


def _gdn_arena_refusal(be, p):
    """what the arena path of functional gdn states does not take"""
    if be.gdn_inplace:
        return None
    if _gdn_gated(p):                                   # DeltaProduct: its kernels reach every slot through address tables (64-byte aligned rows)
        nk, nv, dk, dv, nh, ck = (int(p.get(k, 1)) for k in ("n_k", "n_v", "dk", "dv", "n_hh", "conv_k"))
        C = nk * dk * (1 + nh) + nv * nh * dv
        return None if (ck - 1) * C * 2 % 64 == 0 and nv * dk * dv * 4 % 64 == 0 else "gated gdn states the address tables do not take"
    if p.get("lower_bound") is not None or p.get("gate_act", "silu") not in ("silu", "sigmoid"):
        return "functional gdn states other than the plain delta rule"
    nk, nv, dk, dv = (int(p[k]) for k in ("n_k", "n_v", "dk", "dv"))
    if p["conv_k"] != 4 or nv % nk or dk & (dk - 1) or max(dk, dv) > 256 or (2 * nk * dk + nv * dv) % 32 or (dk * dv) % 16:
        return "functional gdn states the delta kernels' address tables do not take"
    return None


gdn_batch.arena = True
gdn_batch.arena_verify = lambda be: True                     # in place: the slot's own rec (gdn_serve.gdn_arena); functional: arena_delta_rows
gdn_batch.arena_node = _gdn_arena_refusal
gdn_batch.arena_fixed = lambda be: None if be.gdn_inplace else ("hist", "S")
gdn_batch.arena_kernels = _gdn_arena_kernels
