# SPDX-License-Identifier: MIT
"""Block draft head bound by the pack's own `dspark.*` / mtp entries (no model name here): one causal-context graph + one block graph + a low-rank Markov logit bias.

"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from kyojin_core.backends import caps
from kyojin_core.graph import swa_ring as SR
from kyojin_core.graph.ops import get_ops, traces
from kyojin_core.spec.heads.context_drafter import ContextHead


def tap_names(cfg) -> tuple:
    """node outputs of the target graph the head reads: output of layer i, ids from the config"""
    ids = cfg.get("dspark_target_layer_ids") or cfg.get("dspark_layers") or ()
    return tuple(f"l{int(i)}.out" for i in ids)


def has_head(cfg) -> bool:
    return bool(cfg.get("dspark_block_size")) and bool(tap_names(cfg))


@dataclass
class BlockState:
    states: Dict[str, Any]                      # window states of the stages (name -> state object of the backend), shared by both graphs
    n_ctx: int = 0                              # positions whose target features are absorbed (= position of the next anchor when in sync)
    stats: Dict[str, float] = field(default_factory=lambda: {"steps": 0, "ctx_rows": 0})


def _snap(states):
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in states.items()}


def _restore(states, snap):
    for k, v in snap.items():
        if isinstance(v, dict):
            states[k].clear(); states[k].update(v)


_RING_SCALARS = ("n", "np", "_rec")
_TRUNK_FLAGS = ("_graph_ok", "_graph_why", "_graph_multi_ok", "_hip_uses_kpool", "_hip_uses_qsa", "_hip_uses_kda", "prefill_chunk")


def _all_ring_slack_ok(states, block: int, window: int) -> bool:
    """True when every state slot is a ratio=0 circular ring_buf whose slack past `window` holds all `block` draft rows (<= DEVICE_ROWS)."""
    return bool(states) and int(block) <= SR.DEVICE_ROWS and all(
        isinstance(v, dict) and "ring_buf" in v and "kv" not in v
        and not int(v.get("_ratio") or 0)
        and int(v["ring_buf"].shape[0]) - int(v.get("_W", window)) >= block
        for v in states.values()
    )


def _snap_draft(states, ops: str, block: int, window: int):
    if _all_ring_slack_ok(states, block, window):
        return ("scalars", {k: {f: v[f] for f in _RING_SCALARS if f in v} for k, v in states.items()})
    kind = SR.RingPoolKind(ops)
    out = {}
    for k, v in states.items():
        if not isinstance(v, dict):
            continue
        if "ring_buf" in v:
            out[k] = ("ring", kind.snapshot(v))
        else:
            out[k] = ("dict", dict(v))
    return ("mixed", out)


def _restore_draft(states, snap, ops: str):
    tag, data = snap
    if tag == "scalars":
        for k, saved in data.items():
            states[k].update(saved)
        return
    kind = SR.RingPoolKind(ops)
    for k, (sk, sv) in data.items():
        if sk == "ring":
            kind.restore(states[k], sv)
        else:
            states[k].clear()
            states[k].update(sv)


class BlockHead(ContextHead):
    """Block draft head over graph Executors (ctx_ex, draft_ex, window snapshot / restore, Markov chain), one body for every OpTable."""
    drafter_name = "mtp"
    strict_feed = True
    MAX_GRAPHS = 6

    def __init__(self, ctx_ex, draft_ex, new_state: Callable, w1, w2, *, block: int, noise_id: int, device=None, window: int = 0, kind: str = "torch",
                 conf_w=None, conf_threshold: Optional[float] = None, depth: Optional[int] = None):
        self.OPS = kind
        lazy = traces(kind)                   # a traced table has no devices: nothing here loads the array library
        self.ctx, self.dr, self._slot = ctx_ex, draft_ex, new_state
        self.be = getattr(ctx_ex, "be", None)
        self.w1, self.w2 = w1, w2
        self.conf_w = conf_w
        # Unverified against live packs (MhcDsparkHead feeds pre-norm x, not post-norm hn): keep gating off unless explicitly opted in.
        self.conf_threshold = 0.0 if conf_threshold is None else float(conf_threshold)
        self.block = self.max_draft = int(block)
        self.depth = min(int(depth), self.block) if depth is not None else min(4, self.block)
        self.noise, self.window = int(noise_id), int(window)
        self.dev = device or (None if lazy else get_ops(kind).device_of(w1))
        self.fresh_clear = lazy
        self.specs = dict(ctx_ex.g.states)
        self.specs.update(draft_ex.g.states)

    def graph_cap(self) -> int:
        """allow obs(1), obs(DEVICE_ROWS), and draft per live drafter without LRU thrashing"""
        return max(self.MAX_GRAPHS, min(3 * len(self._users or ()), self.MAX_GRAPHS_CEIL))

    def _graph_ok(self) -> bool:
        if self._capt is None:
            ok = (not get_ops(self.OPS).TRACES and self.dev is not None
                  and caps.on_accel(self.dev) and caps.current().accel and caps.expandable_active())
            if ok:
                for ex in (self.ctx, self.dr):
                    if getattr(ex, "_wplan", None) is not None:
                        ex._plan_weights()
                safe_for = getattr(self.be, "capture_safe_for", None)
                if callable(safe_for):
                    ok = bool(safe_for(self.ctx.g)) and bool(safe_for(self.dr.g))
                else:
                    safe = getattr(self.be, "capture_safe", None)
                    ok = bool(safe()) if callable(safe) else True
            self._capt = bool(ok)
        return self._capt

    def _store(self, st: BlockState):
        """flat tuple of persistent device tensors for capture keying; None if any slot is not a capture-safe ring_buf with room for `self.block`."""
        if not _all_ring_slack_ok(st.states, self.block, self.window):
            return None
        o = get_ops(self.OPS)
        return tuple(s[nm] for _, s in sorted(st.states.items()) for nm in ("ring_buf", "pool") if nm in s and o.is_tensor(s[nm]))

    def new_state(self) -> BlockState:
        return BlockState({k: self._slot(k, sp) for k, sp in self.specs.items()})

    def clear(self, st: BlockState) -> None:
        """reset for a new request (ring_buf keeps its pointer in place so captured graphs remain valid)."""
        if self.fresh_clear:
            st.states, st.n_ctx = self.new_state().states, 0
            return
        for k, s in list(st.states.items()):
            if isinstance(s, dict) and "ring_buf" in s:
                s["n"] = s["np"] = 0
                s["_rec"] = None
                s["ring_buf"].zero_()
                if "kvc_buf" in s:
                    s["kvc_buf"].zero_()
                    s["sc_buf"].zero_()
            elif k in self.specs:
                st.states[k] = self._slot(k, self.specs[k])
        st.n_ctx = 0

    def can_truncate(self, st: BlockState, c: int) -> bool:
        """True when all window rows [max(0, c - W), c) are intact in every stage slot (never exposes evicted or zero-filled slots)."""
        c = int(c)
        old_ctx = int(st.n_ctx)
        if c < 0 or c > old_ctx:
            return False
        if c == 0 or c == old_ctx:
            return True
        o = get_ops(self.OPS)
        for s in st.states.values():
            if not isinstance(s, dict):
                continue
            if "ring_buf" in s:
                w_cap = int(s["ring_buf"].shape[0])
                w = int(s.get("_W", self.window))
                old_n = int(s.get("n", old_ctx))
                safe_lo = max(0, old_n + self.block - w_cap)
                if max(0, c - w) < safe_lo:
                    return False
            elif "wk" in s and "wpos" in s:
                wpos = s["wpos"]
                need_lo = max(0, c - int(s["wk"].shape[0]))
                if int(o.cast((wpos >= need_lo) & (wpos < c), "int32").sum()) < c - need_lo:
                    return False
            elif "kv" in s and "pos" in s:
                pos = s["pos"]
                need_lo = max(0, c - (self.window or max(c, 0)))
                if int(o.cast((pos >= need_lo) & (pos < c), "int32").sum()) < c - need_lo:
                    return False
        return True

    def truncate(self, st: BlockState, c: int) -> bool:
        """drop context rows at positions >= c; returns False (leaving state untouched) if the window [max(0, c - W), c) is not intact."""
        c = int(c)
        if not self.can_truncate(st, c):
            return False
        if c >= int(st.n_ctx):
            return True
        if c == 0:
            self.clear(st)
            return True
        o = get_ops(self.OPS)
        for s in st.states.values():
            if not isinstance(s, dict):
                continue
            if "ring_buf" in s:
                s["n"], s["_rec"] = c, None
                if not int(s.get("_ratio") or 0):
                    s["np"] = 0
            elif "wk" in s and "wpos" in s:
                wpos = s["wpos"]
                s["wpos"] = o.where(wpos >= c, -1, wpos)
            elif "kv" in s and "pos" in s:
                pos = s["pos"]
                if int(pos.shape[0]) > 0:
                    keep_n = int((pos < c).sum())
                    s["kv"], s["pos"] = s["kv"][:keep_n], pos[:keep_n]
                if "n" in s:
                    s["n"] = int(s["pos"].shape[0])
        st.n_ctx = c
        return True

    def _bind(self, st: BlockState):
        self.ctx.state = self.dr.state = st.states

    def _markov_chain(self, o, base, prev, depth: int, hn=None, want_conf: bool | None = None):
        """on-device Markov greedy chain over `depth` rows (zero host syncs, no aten._local_scalar_dense); `prev` is a 0-d integer tensor."""
        use_conf = bool((hn is not None if want_conf is None else want_conf) and self.conf_w is not None)
        if use_conf and (hn is None or int(hn.shape[-1]) + int(self.w1.shape[0]) != int(self.conf_w.shape[-1])):
            raise ValueError(f"BlockHead conf_w shape mismatch: hn={None if hn is None else tuple(hn.shape)}, "
                             f"w1={tuple(self.w1.shape)}, conf_w={tuple(self.conf_w.shape)}")
        out, embs = [], []
        for k in range(depth):
            if use_conf:
                embs.append(o.cast(o.gather(self.w1, prev.reshape(1), axis=1)[:, 0], "float32"))
            prev = o.argmax(base[k] + o.markov(self.w1, self.w2, prev), -1)
            out.append(prev)
        toks_t = o.stack(out, 0)
        if use_conf:
            cin = o.concat([o.cast(hn[:depth], "float32"), o.stack(embs, 0)], -1)
            conf_t = o.sigmoid((cin @ o.cast(self.conf_w, "float32").T)[..., 0])
            return toks_t, conf_t
        return toks_t, None

    def _draft_device(self, st: BlockState, toks, pos_t, depth: int, want_conf: bool):
        self._bind(st)
        o = get_ops(self.OPS)
        snap = _snap_draft(st.states, self.OPS, self.block, self.window)
        try:
            with o.nograd():
                res = self.dr.run(tokens=toks, pos=pos_t, head_rows=depth)
                base = o.cast(res["logits"], "float32")
                hn = res.get("hn") if want_conf else None
                return self._markov_chain(o, base, toks[0], depth, hn, want_conf=want_conf)
        finally:
            _restore_draft(st.states, snap, self.OPS)

    def _launch_draft(self, st: BlockState, anchor: int, pos: int, depth: int, want_conf: bool):
        depth = min(int(depth), self.block)
        if depth <= 0 or pos != st.n_ctx:
            return None
        o = get_ops(self.OPS)
        outs = getattr(getattr(self.dr, "g", None), "outputs", ())
        want_conf = want_conf and self.conf_w is not None and (not outs or "hn" in outs)
        store = self._store(st) if self._graph_ok() else None
        if store is not None:
            def _make(toks_b, pos_b):
                toks_t, conf_t = self._draft_device(st, toks_b, pos_b, depth, want_conf)
                return (toks_t, conf_t) if want_conf else toks_t
            g, (toks_buf, pos_buf) = self._captured(
                ("draft", depth, want_conf),
                _make,
                lambda: (o.zeros((self.block,), "int64", self.dev), o.zeros((self.block,), "int64", self.dev)),
                store,
            )
            toks_buf.copy_(o.as_long([int(anchor)] + [self.noise] * (self.block - 1), None))
            pos_buf.copy_(o.as_long(list(range(pos, pos + self.block)), None))
            self._bind(st)
            got = g.run()
            return got if want_conf else (got, None)
        toks = o.as_long([int(anchor)] + [self.noise] * (self.block - 1), self.dev)
        pos_t = o.arange(pos, pos + self.block, self.dev)
        return self._draft_device(st, toks, pos_t, depth, want_conf)

    def _read_draft(self, st: BlockState, toks_t, conf_t):
        o = get_ops(self.OPS)
        if conf_t is not None:
            o.eval(toks_t, conf_t)
            out_toks = [int(t) for t in toks_t.tolist()]
            out_conf = [float(c) for c in conf_t.tolist()]
        else:
            o.eval(toks_t)
            out_toks = [int(t) for t in toks_t.tolist()]
            out_conf = [1.0] * len(out_toks)
        st.stats["steps"] += 1
        return out_toks, out_conf

    def _run_draft(self, st: BlockState, anchor: int, pos: int, depth: int, want_conf: bool):
        launched = self._launch_draft(st, anchor, pos, depth, want_conf)
        if launched is None:
            return [], []
        return self._read_draft(st, launched[0], launched[1])

    def observe(self, st: BlockState, taps, pos0: Optional[int] = None):
        """taps [T, F]: target features of positions pos0 .. pos0+T-1 (committed rows). pos0 must continue st.n_ctx."""
        T = int(taps.shape[0])
        pos0 = self.feed_start(st, pos0)
        if not T:
            return
        st.n_ctx = pos0
        a = max(0, T - self.window) if self.window > 0 else 0
        self._bind(st)
        o = get_ops(self.OPS)
        rows = o.cast(taps[a:], "float32") if o.TRACES else taps[a:]
        n_rows = T - a
        store = self._store(st) if (self._graph_ok() and 1 <= n_rows <= SR.DEVICE_ROWS) else None
        if store is not None:
            R = 1 if n_rows == 1 else SR.DEVICE_ROWS
            hid_dt = o.dtype_of(rows)

            def _make_obs(hid_b, pos_b):
                self._bind(st)
                with o.nograd():
                    self.ctx.run(hid=hid_b, pos=pos_b)
                return ()
            g, (hid_buf, pos_buf) = self._captured(
                ("obs", R, hid_dt),
                _make_obs,
                lambda: (o.zeros((R, int(rows.shape[1])), hid_dt, self.dev), o.zeros((R,), "int64", self.dev)),
                store,
            )
            hid_buf[:n_rows].copy_(rows)
            if n_rows < R:
                hid_buf[n_rows:].copy_(rows[n_rows - 1:])
            pos_buf.copy_(o.as_long([pos0 + a + min(i, n_rows - 1) for i in range(R)], None))
            self._bind(st)
            g.run()
            for s in st.states.values():
                if isinstance(s, dict) and "ring_buf" in s:
                    s["n"], s["_rec"] = pos0 + T, None
        else:
            with o.nograd():
                out = self.ctx.run(hid=rows, pos=o.arange(pos0 + a, pos0 + T, o.device_of(taps)))
            o.eval(list(out.values()), st.states)
        st.n_ctx += T
        st.stats["ctx_rows"] += T

    def draft_conf(self, st: BlockState, anchor: int, pos: int, depth: int):
        """pos = position of the anchor = st.n_ctx when in sync; returns (tokens, confidences) up to min(depth, block)."""
        return self._run_draft(st, anchor, pos, depth, want_conf=True)

    def draft_conf_many(self, sts, anchors, poss, depth: int):
        """(tokens, confidences) per session over the shared head: launches all distinct live slots before a single stacked eval/host read."""
        if len(sts) <= 1 or len({id(st) for st in sts}) != len(sts):
            toks, ps = [], []
            for st, anc, pos in zip(sts, anchors, poss):
                t, p = self.draft_conf(st, int(anc), int(pos), depth)
                toks.append(t)
                ps.append(p)
            return toks, ps
        toks = [[] for _ in sts]
        ps = [[] for _ in sts]
        live = []
        for i, (st, anc, pos) in enumerate(zip(sts, anchors, poss)):
            launched = self._launch_draft(st, int(anc), int(pos), depth, want_conf=True)
            if launched is not None:
                live.append((i, st, launched[0], launched[1]))
        if not live:
            return toks, ps
        if len(live) == 1:
            i, st, tt, ct = live[0]
            toks[i], ps[i] = self._read_draft(st, tt, ct)
            return toks, ps
        o = get_ops(self.OPS)
        all_conf = all(ct is not None for _, _, _, ct in live)
        no_conf = all(ct is None for _, _, _, ct in live)
        if all_conf or no_conf:
            tok_mat = o.stack([tt for _, _, tt, _ in live], 0)
            if all_conf:
                conf_mat = o.stack([ct for _, _, _, ct in live], 0)
                o.eval(tok_mat, conf_mat)
                tok_rows = tok_mat.tolist()
                conf_rows = conf_mat.tolist()
                for (i, st, _, _), tr, cr in zip(live, tok_rows, conf_rows):
                    toks[i] = [int(t) for t in tr]
                    ps[i] = [float(c) for c in cr]
                    st.stats["steps"] += 1
            else:
                o.eval(tok_mat)
                tok_rows = tok_mat.tolist()
                for (i, st, _, _), tr in zip(live, tok_rows):
                    toks[i] = [int(t) for t in tr]
                    ps[i] = [1.0] * len(toks[i])
                    st.stats["steps"] += 1
            return toks, ps
        for i, st, tt, ct in live:
            toks[i], ps[i] = self._read_draft(st, tt, ct)
        return toks, ps

    def draft(self, st: BlockState, anchor: int, pos: int, depth: int) -> List[int]:
        """pos = position of the anchor = st.n_ctx when in sync; returns up to min(depth, block) greedy tokens ([] when out of sync).
        Confidence gating applies only when conf_w is explicitly bound AND conf_threshold > 0."""
        if self.conf_w is None or self.conf_threshold <= 0:
            return self._run_draft(st, anchor, pos, depth, want_conf=False)[0]
        toks, confs = self.draft_conf(st, anchor, pos, depth)
        n_ok = 0
        while n_ok < len(confs) and confs[n_ok] >= self.conf_threshold:
            n_ok += 1
        return toks[:n_ok]


def bind_block_head(cfg: dict, graphs, backend, weights: Callable[[str], Any], new_state: Callable, *, kind: str = "torch") -> Optional[BlockHead]:
    """Bind the head to a pack: None unless the pack carries the head (config dspark_block_size + markov entries).
    dspark.conf.weight is intentionally left unbound until its live equation is verified (pass conf_w explicitly to BlockHead to opt in)."""
    lazy = traces(kind)
    if not (has_head(cfg) if lazy else cfg.get("dspark_block_size")):
        return None
    w1, w2 = weights("dspark.markov_w1"), weights("dspark.markov_w2")
    if w1 is None or w2 is None:
        return None
    from kyojin_core.graph.exec import Executor
    ctx_g, dr_g = graphs
    window = 128 if lazy else 0
    saved = {k: backend.__dict__[k] for k in _TRUNK_FLAGS if hasattr(backend, "__dict__") and k in backend.__dict__}
    try:
        ctx_ex = Executor(ctx_g, backend, weights, new_state)
        dr_ex = Executor(dr_g, backend, weights, new_state)
    finally:
        if hasattr(backend, "__dict__"):
            for k in _TRUNK_FLAGS:
                if k in saved:
                    backend.__dict__[k] = saved[k]
                else:
                    backend.__dict__.pop(k, None)
    return BlockHead(ctx_ex, dr_ex, new_state, w1, w2,
                     block=cfg["dspark_block_size"], noise_id=cfg.get("dspark_noise_token_id", 0),
                     window=int(cfg.get("sliding_window", window) or window), kind=kind)
