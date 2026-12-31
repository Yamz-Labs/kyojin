# SPDX-License-Identifier: MIT
"""Span walkers of the fused step patterns (graph/program.py), written once over a device: which nodes of a span share one launch (mix + norm
epilogue, multi-stream control / norm, short conv + clip / rms / residual epilogue, q / rel clips, concatenated or segmented
projections).

`xp` = the array library, `kern(name)` = the device kernel module. `ctrl(w)` = the stored dtype of controller weights. Every fn gives the outputs of running
the span's nodes one by one; outside a kernel contract (T > 8 rows, host arrays, non-fp32, unsupported shapes) a node runs per block.

Conv state: the kernels keep history as a ring indexed by position (state['ring'] [16, channels]); a reference reader keeps state['hist']
[k-1, channels]. A span owns the state while it runs (graph/conv_ring converts both ways).
"""
from __future__ import annotations

from kyojin_core.backends import caps
from kyojin_core.ext.portable_glue import try_qr_clip
from kyojin_core.graph import conv_ring as CR, pattern_plan as PP, span_rules as SR
from kyojin_core.graph.exec import Lanes, node_ins, node_kwargs, run_node as _run_node, run_nodes as _run_nodes
from kyojin_core.graph.pattern_plan import plain_rms
from kyojin_core.graph.poshint import host_pos0


class SpanWalker:
    def __init__(self, xp, kern, *, ctrl=None, weights=None, tau=None):
        self.xp, self.kern, self.ctrl = xp, kern, ctrl
        self.tau = tau                   # tau(pos, alpha=, floor=): the position temperature in one launch (None: the array library's ops)
        self.weights = {} if weights is None else weights       # derived weights (flipped taps, stacked / concatenated rows), each kept alive with its
        #                                                         source; a backend passes one dict to all its walkers: one copy per weight
        self.fires = {}                  # kernel name -> calls (tests assert the fused path really ran)
        self.cache = {}                  # what belongs to ONE program: launch segments (they own their output buffers), the last position temperature

    def fire(self, k):
        self.fires[k] = self.fires.get(k, 0) + 1

    def _is_t(self, x):
        return self.xp.is_tensor(x)

    def _ok(self, x):
        return self._is_t(x) and caps.on_accel(x) and x.dtype == self.xp.float32 and x.dim() == 2 and x.shape[0] <= 8 and x.stride(1) == 1

    def _w(self, n, weight, role):
        t = weight(n.weights[role])
        return t if self._is_t(t) else None

    def _cat(self, key, tensors):
        """cached stack / cat of weights (kept alive with the key so a pointer is never reused)"""
        k = (key, tuple(t.data_ptr() for t in tensors))
        e = self.weights.get(k)
        if e is None:
            e = self.weights[k] = (self.xp.stack(tensors, 0) if key == "stack" else self.xp.cat(tensors, 0), tensors)
        return e[0]

    def _derived(self, key, src, make):
        """make() once per key (built on the source's data pointer); the source is kept alive so the pointer cannot be reused"""
        e = self.weights.get(key)
        if e is None:
            e = self.weights[key] = (make(), src)
        return e[0]

    def _tau(self, pos, alpha, floor):
        """1 + alpha ln(max(1, (pos + 1) / floor)) [T] fp32, as the pos_scale block; reused while the same position tensor is unchanged"""
        def make():
            if self.tau is not None and caps.on_accel(pos) and pos.dim() == 1:
                return self.tau(pos, alpha=alpha, floor=floor)
            return (1.0 + alpha * self.xp.log(((pos + 1).float() / floor).clamp(min=1.0))).contiguous()
        if caps.on_accel(pos) and caps.capturing():
            return make()
        hit = self.cache.get(("tau", alpha, floor))
        if hit is None or hit[0] is not pos or hit[1] != pos._version:
            hit = self.cache[("tau", alpha, floor)] = (pos, pos._version, make())
        return hit[2]

    def _qr(self, w, i, n):
        """scale_l2clip q node i + the pending rel clip (+ their position temperature and the rel-bias table r @ table) as ONE launch"""
        nodes, loc, weight, done = w.nodes, w.loc, w.weight, w.done
        pair = PP.clip_pair(nodes, i, done, w.outs)
        if pair is None:
            return False
        r, qt, rt, tbl = nodes[pair["r"]], pair["qt"], pair["rt"], pair["table"]
        hd, nh, nrel = n.params["dim"], n.params["heads"], r.params["dim"]
        xq, xr = loc.get(n.ins[0]), loc.get(r.ins[0])
        sq, sr = self._w(n, weight, "scale"), self._w(r, weight, "scale")
        if not (self._ok(xq) and self._ok(xr) and sq is not None and sr is not None and sq.numel() in (hd, nh * hd) and sr.numel() in (nrel, nh * nrel)):
            return False
        tau = None if qt is None else self._tau(loc[nodes[qt].ins[1]], nodes[qt].params["alpha"], nodes[qt].params["floor"])
        kw = {}
        if tbl is not None:
            tb, ext = self._w(nodes[tbl], weight, "table"), nodes[tbl].params["extent"]
            if tb is not None and tb.dim() == 2 and tuple(tb.shape) in ((nrel, ext), (ext, nrel)):
                kw = dict(table=tb)
        res = try_qr_clip(xq.contiguous(), xr.contiguous(), sq.float().contiguous(), sr.float().contiguous(), n.params["clip"], r.params["clip"], nh,
                          tau, kw.get("table"))
        if res is None:
            return False
        self.fire("qr_clip")
        if kw:
            loc[nodes[tbl].outs[0]] = res[2]
            done.add(tbl)
        loc[(n if qt is None else nodes[qt]).outs[0]], loc[(r if rt is None else nodes[rt]).outs[0]] = res[0], res[1]
        done.update(j for j in (i, qt, rt, pair["r"]) if j is not None)
        return True

    # ---- the mix kit of graph/span_rules
    def array(self, w):
        return w if self._is_t(w) and caps.on_accel(w) else None

    def derived(self, key, srcs, make):
        return self._derived((*key, *(t.data_ptr() for t in srcs)), srcs, make)

    def rows32(self, qs):
        return (qs[0] if len(qs) == 1 else self.xp.cat(qs, 0)).float().contiguous()

    def norm_rows(self, ws):
        return ws[0].float().contiguous() if len(ws) == 1 else self.xp.stack([w.float() for w in ws]).contiguous()

    def mix_takes(self, states, queries: int, eps) -> bool:
        cur = states[-1]
        return (all(self._is_t(x) and x.dim() == 2 and x.shape == cur.shape for x in states) and caps.on_accel(cur) and 0 < cur.shape[0] <= 8
                and cur.shape[1] % 32 == 0)

    def mix(self, states, q, eps, nw, eps_n, pair):
        """block states are read in place (fp16 / fp32) where the kernel can (direct_ok), else through fp32 copies. pair: only what the block's own
        launch computes bit for bit (fp32 states read in place, its default eps)"""
        kern = self.kern("glue_depth_mix")
        (T, D), fp32 = states[-1].shape, all(self._ok(x) for x in states)
        direct = kern.direct_ok(states, q)
        if not direct and (pair or len(states) < 2 or not fp32) or pair and not (fp32 and eps == 1e-6 and D % 128 == 0 and len(states) <= 10):
            return None
        out = self.xp.empty(q.shape[0], T, D, dtype=self.xp.float32, device=states[-1].device)
        self.fire("mix_pair" if pair else "mix" if nw is None else "mix_norm")
        kern.mix(states, q, eps=eps, out=out, nw=nw, eps_n=eps_n, decode=direct)
        return out

    def _mix(self, w, i, n):
        return SR.mix_rule(self, w, i, n)

    def _hbatch(self, w, i, n):
        """horizontal batching: node i (loop_control / rmsnorm) and the later span nodes of the same block whose inputs are already computed (so
        mutually independent: the q / k / v input streams of an attention) run as ONE multi-stream launch set (glue_loop_control *_multi: a controller
        stream is bit-identical to its single launch, a norm stream equals it to fp32 rounding). False = fewer than 2 such nodes or outside the kernel contract: the caller runs node i alone."""
        nodes, loc, weight, done = w.nodes, w.loc, w.weight, w.done
        lc = self.kern("glue_loop_control")
        if not hasattr(lc, "control_fused_multi"):
            return False
        b = n.block
        grp = PP.ready_group(n, i, nodes, done, loc, lc.SMAX)
        if len(grp) < 2 or grp[0] != i:
            return False
        xs = [loc[nodes[k].ins[0]] for k in grp]
        if not all(self._ok(x) for x in xs):
            return False
        T, D = xs[0].shape
        if b == "loop_control":
            if self.ctrl is not None:          # the multi-stream launch is the fp32-weight kernel
                return False
            msgs = [loc[nodes[k].ins[1]] for k in grp]
            ws = [[self._w(nodes[k], weight, r) for k in grp] for r in ("down", "gain", "forget")]
            if not all(self._ok(m) for m in msgs) or any(w is None or not caps.on_accel(w) or w.dtype != self.xp.float32 for wl in ws for w in wl) or ws[0][0].shape[0] != 64:
                return False
            if len({float(nodes[k].params["eps"]) for k in grp}) != 1 or not lc.control_multi_ok(xs, msgs, *ws):
                return False
            out = self.xp.empty(len(grp), T, D, dtype=self.xp.float32, device=xs[0].device)
            self.fire("control_multi")
            lc.control_fused_multi(xs, msgs, *ws, out, eps=float(n.params["eps"]))
        else:
            ws = [self._w(nodes[k], weight, "weight") if plain_rms(nodes[k]) else None for k in grp]
            if any(w is None or not caps.on_accel(w) or w.dim() != 1 or w.dtype != self.xp.float32 or not w.is_contiguous() for w in ws) or not lc.rms_w_multi_ok(xs, ws):
                return False
            out = self.xp.empty(len(grp), T, D, dtype=self.xp.float32, device=xs[0].device)
            self.fire("rms_w_multi")
            lc.rms_w_multi(xs, ws, out, float(n.params["eps"]))
        for j, k in enumerate(grp):
            loc[nodes[k].outs[0]] = out[j]
            done.add(k)
        return True

    def _conv_job(self, w, n, pos):
        """short_conv node n as fused-conv arguments (+ the clip / rms / add node its epilogue absorbs), None when the kernel does not apply"""
        loc, be = w.loc, w.be
        x = loc[n.ins[0]]
        C = x.shape[1] if x.dim() == 2 else 0
        taps = self._w(n, w.weight, "taps")
        if taps is not None:                     # [C, k] layout, a flipped copy made once per weight (the source kept alive with it)
            src = taps
            taps = self._derived(("taps", src.data_ptr(), C), src, lambda: CR.conv_taps(src, 4, C))
        dyn = loc[n.ins[1]] if n.params["dynamic"] else None
        dev_pos = self._is_t(pos) and caps.on_accel(pos) and pos.numel() > 0
        if not (self._ok(x) and dev_pos and taps is not None and taps.dtype == self.xp.float32 and tuple(taps.shape) == (C, 4) and n.params["k"] == 4
                and C % 128 == 0 and (dyn is None or (self._ok(dyn) and dyn.shape[1] == n.params["heads"] * 4))):
            return None
        conv, s = self.kern("glue_short_conv"), None if isinstance(w.state, Lanes) else w.state[n.state]
        if s is not None and "ring" not in s:
            CR.ring_from_history(self.xp, s, host_pos0(be, pos), x.device)
        off = int(n.params["off"])
        epi, thr, eps, res, shape, tail = conv.EPI_NONE, 0.0, 0.0, None, None, None
        k = w.sole(n.outs[0])
        if k is not None:
            c = w.nodes[k]
            if PP.clip_absorbable(c, C):
                epi = conv.EPI_L2CLIP if c.params["mode"] == "l2clip" else conv.EPI_RMS
                thr, eps = (float(c.params["clip"]), 0.0) if epi == conv.EPI_L2CLIP else (0.0, float(c.params["clip"]))
                shape, tail = (x.shape[0], c.params["heads"], 128), k
            elif c.block == "add" and len(c.ins) == 2:
                r = loc.get(PP.residual_operand(c, n.outs[0]))
                if self._ok(r) and r.shape == x.shape:
                    epi, res, tail = conv.EPI_ADD, r, k
        d = None if dyn is None else dyn.reshape(x.shape[0], n.params["heads"], 4)
        return dict(x=x, state=s, off=off, ring=None if s is None else s["ring"][:, off:off + C], w=taps.contiguous(), dyn=d, res=res, epi=epi, thr=thr, eps=eps, shape=shape,
                    tail=tail)

    def _conv(self, w, i, n):
        pos = w.loc.get("pos", getattr(w.be, "_cur_pos", None))
        jb = self._conv_job(w, n, pos)
        if isinstance(w.state, Lanes):
            return self._conv_lanes(w, n, jb)
        if jb is None:
            if "ring" in w.state[n.state] and self._is_t(pos) and pos.numel() and not getattr(w.be, "conv_ring_native", False):   # a reference reader needs the hist layout
                CR.history_from_ring(self.xp, w.state[n.state], int(pos.reshape(-1)[0]))
            return False
        # the rows are reserved in the stream first (host mirror for the per-node readers)
        x = jb["x"]
        pos0 = CR.claim_rows(self.xp, jb["state"], jb["off"], x.shape[0], pos, x.device, device_pos=True, capturing=caps.capturing())[1]
        out = self.xp.empty(x.shape, dtype=self.xp.float32, device=x.device)
        self.fire({0: "conv", 1: "conv_add", 2: "conv_l2clip", 3: "conv_rms"}[jb["epi"]])
        self.kern("glue_short_conv").conv_fused(x, jb["ring"], jb["w"], pos0, out, **{k: jb[k] for k in ("dyn", "res", "epi", "thr", "eps")})
        if jb["tail"] is None:
            w.loc[n.outs[0]] = out
        else:
            w.loc[w.nodes[jb["tail"]].outs[0]] = out.reshape(jb["shape"]) if jb["shape"] else out
            w.done.add(jb["tail"])
        return True

    def _conv_lanes(self, w, n, jb):
        """the conv of N sessions with the epilogue it absorbs, on the block's N-session hook"""
        if jb is None or jb["tail"] is None:
            return False
        out = w.state.call(n, node_ins(n, w.loc), node_kwargs(n, w.weight), {k: jb[k] for k in ("res", "epi", "thr", "eps")})
        if out is None:
            return False
        self.fire("conv_lanes")
        w.loc[w.nodes[jb["tail"]].outs[0]] = out.reshape(jb["shape"]) if jb["shape"] else out
        w.done.add(jb["tail"])
        return True

    def _control(self, w, i, n):
        if self._hbatch(w, i, n):
            return True
        cur, msg = w.loc[n.ins[0]], w.loc[n.ins[1]]
        ws = [self._w(n, w.weight, role) for role in ("down", "gain", "forget")]
        dn = ws[0]
        if not (self._ok(cur) and self._ok(msg) and all(t is not None for t in ws) and caps.on_accel(dn) and dn.dtype == self.xp.float32
                and dn.shape == (64, 2 * cur.shape[1])):
            return False
        if self.ctrl is not None:
            ws = [self._derived(("ctl", t.data_ptr()), t, lambda t=t: self.ctrl(t)) for t in ws]
        out = w.loc[n.outs[0]] = self.xp.empty_like(cur)
        self.fire("control")
        self.kern("glue_loop_control").control_fused(cur, msg, *(t.contiguous() for t in ws), out, eps=float(n.params["eps"]))
        return True

    def _norm(self, w, i, n):
        if self._hbatch(w, i, n):
            return True
        x, nw = w.loc[n.ins[0]], self._w(n, w.weight, "weight") if "weight" in n.weights else None
        if not (self._ok(x) and nw is not None and caps.on_accel(nw) and nw.dim() == 1 and plain_rms(n)):
            return False
        from kyojin_core.ext.portable_glue import try_portable_rmsnorm
        out = try_portable_rmsnorm(x, nw.float(), float(n.params["eps"]))
        if out is None:                              # no ext: the reference node
            return False
        self.fire("rms_w")
        w.loc[n.outs[0]] = out
        return True

    def run_span(self, be, span, vals, weight, state):
        return SR.walk(be, span, vals, weight, state, dict(depth_mix=self._mix, loop_control=self._control, rmsnorm=self._norm,
                                                          head_norm_clip=self._qr, short_conv=self._conv))
    run_span.lanes = True

    def run_proj(self, be, span, vals, weight, state):
        """q k v r (dk dv): linears that read the same value become ONE matmul over the row-concatenated weights (cached); the rest per node"""
        loc = dict(vals)
        for xin, ns in PP.by_input(span.nodes).items():
            ws = [weight(n.weights["weight"]) for n in ns]
            x = loc[xin]
            if len(ns) > 1 and self._is_t(x) and x.dtype == self.xp.float32 and all(self._is_t(w) and w.dim() == 2 and w.dtype == self.xp.float32 for w in ws) \
                    and all("bias" not in n.weights for n in ns):
                self.fire("proj_cat")
                y = x @ self._cat("cat", ws).T
                for n, w, yy in zip(ns, ws, y.split([w.shape[0] for w in ws], -1)):
                    loc[n.outs[0]] = yy.contiguous()
            else:
                for n in ns:
                    _run_node(be, n, loc, weight, state)
        return {o: loc[o] for o in span.outs}

    def run_mix_pair(self, be, span, vals, weight, state):
        return SR.mix_pair(self, span, vals, weight) or _run_nodes(be, span, vals, weight, state)

    def run_segments(self, be, span, vals, weight, state, kern, plane, launch):
        """the linears of the span as segmented launches of <= kern.MAXSEG matrices read in their stored format. `plane(be, name, w, device)` =
        the device's view of one weight ((w, scale | None, fmt id, gs, N, K) or None). The span's own run is all-or-nothing; a HOISTED linear
        (span.hoisted) joins when the kernel reads it, else it runs per node after the launch."""
        nodes = span.nodes
        x0 = vals[span.ins[0]]
        if not (self._is_t(x0) and caps.on_accel(x0) and 1 <= x0.shape[0] <= 8 and len(span.ins) <= 3):
            return _run_nodes(be, span, vals, weight, state)
        ws = [weight(n.weights["weight"]) for n in nodes]
        hit = self.cache.get(("segs", nodes[0].id))
        if hit is None or any(a is not b for a, b in zip(hit[0], ws)):
            by_id = {n.id: w for n, w in zip(nodes, ws)}

            def read(n):
                pl = None if "bias" in n.weights else plane(be, n.weights["weight"], by_id[n.id], x0.device)
                if pl is None or n.ins[0] not in span.ins or pl[5] != vals[n.ins[0]].shape[1]:
                    return None
                return kern.Seg(pl[0], pl[1], pl[4], pl[5], span.ins.index(n.ins[0]), pl[2], pl[3], n.outs[0])

            segs, rest = PP.joint_linears(nodes, set(getattr(span, "hoisted", ())), read, kern.MAXSEG)
            hit = self.cache[("segs", nodes[0].id)] = (ws, segs, rest)
        segs, rest = hit[1], hit[2]
        if not segs:
            return _run_nodes(be, span, vals, weight, state)
        xs = [None] * 3
        for i, v in enumerate(span.ins):
            x = vals[v]
            xs[i] = x if x.is_contiguous() and x.dtype in (self.xp.float32, self.xp.float16, self.xp.bfloat16) else x.float().contiguous()
        for i in range(0, len(segs), kern.MAXSEG):
            self.fire("segments")
            launch(be, segs[i:i + kern.MAXSEG], xs, x0.shape[0])
        loc = dict(vals)
        loc.update({g.name: g.out for g in segs})
        for n in rest:
            _run_node(be, n, loc, weight, state)
        return {o: loc[o] for o in span.outs if o in loc}

    def table(self, fns):
        """[(name, block sequence, fn)] of the shared table: `fns` = the spans a device runs itself, every other one is walked here"""
        return [(name, blocks, fns.get(name, self.run_span)) for name, blocks in PP.PATTERNS]
