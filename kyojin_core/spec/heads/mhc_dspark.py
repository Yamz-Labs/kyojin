# SPDX-License-Identifier: MIT
"""mHC DSpark block head (`mtp.0..K-1` stages + main_proj / markov / confidence), written ONCE over a backend's block ops.

Context: taps [T, n_taps * H] -> main_proj -> main_norm -> each stage's kv -> kv_norm -> rotary -> fp8, kept in a `window`-row ring.
Draft: one non-causal block pass over [anchor, noise * (block - 1)] (window + sink attention), Markov bigram bias, confidence per position.
A sampled request's draft is ranked with the noise its target rows will be drawn with (spec/draft_rank): the pass then also reports the best
CANDIDATES of every position and the Markov bigram law between those of neighbouring positions; the chain and its probabilities come from that table.

Kernels of the OpTable: fq8 / fq8_linear (fp8 fake-quant), norm_kernel, pair_rope, sink_attend; a traced table compiles the two passes."""
from __future__ import annotations

import contextlib
import functools
import os

import numpy as np

from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import head_ops as HO
from kyojin_core.spec.heads.context_drafter import ContextHead
from kyojin_core.spec.heads.mtp_meta import find_mtp_key, mtp_stage_count

# stage key -> pack name under mtp.{s}.
_STAGE = {"attn_norm": "attn_norm.weight", "ffn_norm": "ffn_norm.weight", "hc_a_fn": "hc.attn.fn", "hc_a_base": "hc.attn.base",
          "hc_a_scale": "hc.attn.scale", "hc_f_fn": "hc.ffn.fn", "hc_f_base": "hc.ffn.base", "hc_f_scale": "hc.ffn.scale", "sinks": "attn.sinks",
          "q_a": "attn.q_a.weight", "q_a_norm": "attn.q_a_norm.weight", "q_b": "attn.q_b.weight", "kv": "attn.kv.weight",
          "kv_a_norm": "attn.kv_a_norm.weight", "o_a": "attn.o_a.weight", "o_b": "attn.o_b.weight", "router": "moe.router.weight",
          "router_bias": "moe.router.bias", "exp_gate": "moe.experts.gate.weight", "exp_up": "moe.experts.up.weight",
          "exp_down": "moe.experts.down.weight", "sh_gate": "moe.shared.gate.weight", "sh_up": "moe.shared.up.weight",
          "sh_down": "moe.shared.down.weight"}


CANDIDATES = 8        # tokens of each position a ranked draft chooses among


class _State:
    """per-request ring: rows = one [1, window, D] array per stage, newest last (None = empty); valid = its rows a draft reads"""
    __slots__ = ("rows", "n_ctx", "valid")


class MhcDsparkHead(ContextHead):
    """shared weights, ring append and block pass of the head, one body for every OpTable (`kind`)"""

    OPS = "torch"
    drafter_name, strict_feed = "mtp", True

    def __init__(self, kind: str, cfg: dict, be, W, *, conf_threshold: float | None = None):
        self.OPS = kind
        if conf_threshold is None:
            conf_threshold = float(os.environ.get("KYOJIN_DSPARK_CONF", "0.4") or 0.4)
        tc = cfg.get("text_config", cfg)
        self.cfg, self.be = tc, be
        self.block = self.max_draft = int(tc["dspark_block_size"])
        self.depth = min(3, self.block)
        self.noise_id = int(tc.get("dspark_noise_token_id", 0))
        self.window = int(tc.get("sliding_window", 128))
        self.hc = int(tc.get("hc_mult", 4))
        self.eps = float(tc.get("rms_norm_eps", 1e-6))
        self.hc_eps = float(tc.get("hc_eps", 1e-6))
        self.iters = int(tc.get("hc_sinkhorn_iters", 20))
        self.n_head = int(tc.get("num_attention_heads", 64))
        self.head_dim = int(tc.get("head_dim", 512))
        self.rope_dim = int(tc.get("qk_rope_head_dim", 64))
        self.rope_theta = float(tc.get("rope_theta", 10000.0))
        self.o_groups = int(tc.get("o_groups", 8))
        self.scale = self.head_dim ** -0.5
        self.vocab = int(tc.get("vocab_size", 129280))
        self.n_experts = int(tc.get("dspark_n_routed_experts", tc.get("n_routed_experts", 128)))
        self.top_k = int(tc.get("dspark_num_experts_per_tok", 3))
        self.routed_scale = float(tc.get("routed_scaling_factor", 1.0))
        self.swiglu_limit = float(tc.get("swiglu_limit", 10.0))
        self.conf_threshold = float(conf_threshold)

        ns = mtp_stage_count(W)
        if ns <= 0:
            raise ValueError("mHC DSpark head: no mtp.{s}.attn.q_a.weight stages found in pack")

        def req(suffix: str):
            k = find_mtp_key(W, suffix, ns)
            if k is None:
                raise KeyError(f"mHC DSpark head: missing mtp.*.{suffix} across {ns} stages")
            return W(k)

        self.embed_w = W("embed.weight")
        self.head_w = W("head.weight")
        self.main_proj = req("main_proj.weight")
        self.main_norm = req("main_norm.weight")
        self.norm_w = req("norm.weight")
        self.markov_embed = req("markov_head.embed.weight")
        self.markov_head = req("markov_head.head.weight")
        self.conf_w = req("confidence_head.proj.weight")
        self.stages = [{k: W(f"mtp.{s}.{name}") for k, name in _STAGE.items()} for s in range(ns)]
        self.n_stages = ns
        self._bind_kernels()

    def _bind_kernels(self):
        o = get_ops(self.OPS)
        self.dev = getattr(self.be, "dev", None) or o.device_of(self.embed_w)
        self.rope = o.pair_rope(self.rope_dim, self.rope_theta, self.dev)
        self._c_append = o.compile(self._append_rows_fn)
        self._c_drafts: dict = {}                                # (sessions of a pass, ranked) -> its compiled program
        # a ranked draft gathers the Markov head's rows of the candidates: possible where that head is a plain matrix
        self.candidates = min(CANDIDATES, self.vocab) if o.is_tensor(self.markov_head) else 0
        # batched drafting needs linears whose rows keep their bits whatever the pass holds: then one body drafts any number of sessions, and a
        # session gets the same drafts alone or with others. KYOJIN_DSPARK_BATCH=0: one pass a session on the default kernels.
        ok = getattr(o, "row_invariant_ok", None)
        lins = [self.head_w] + [stg[k] for stg in self.stages for k in ("q_a", "q_b", "kv", "o_b")]
        self.row_invariant = bool(ok and os.environ.get("KYOJIN_DSPARK_BATCH", "1") != "0" and all(ok(w) for w in lins))
        self.draft_conf_many = self._draft_conf_many if self.row_invariant else None

    # ---- kernels ----
    def _fq8(self, x):
        return get_ops(self.OPS).fq8(x)

    def _lin(self, x, w):
        return get_ops(self.OPS).fq8_linear(x, w, self.be)

    def _norm(self, x, w):
        return get_ops(self.OPS).norm_kernel(x, w, self.eps, self.be)

    def _mm(self, x, w):
        o = get_ops(self.OPS)
        return o.cast(o.linear(o.cast_like(x, w), w), "float32")

    def _zero_rows(self):
        return get_ops(self.OPS).zeros((1, self.window, self.head_dim), "float16", self.dev)

    def _experts(self, x, sel, w, **kw):
        """the routed experts (kw act carries the clamp: swiglu_clamp@L)"""
        return self.be.moe_experts(x, sel, w, n_expert=self.n_experts, **kw)

    # ---- context ----
    def _append_rows_fn(self, start, taps, *prev_rows):
        o = get_ops(self.OPS)
        S = int(taps.shape[0])
        main_x = self._norm(self._lin(o.cast(taps, "float16"), self.main_proj), self.main_norm)
        out = []
        for stg, prev in zip(self.stages, prev_rows):
            kv = self._norm(self._lin(main_x, stg["kv"]), stg["kv_a_norm"])
            kv = self._fq8(self.rope(kv[None, None], start).reshape(1, S, self.head_dim))
            rows = kv if prev is None else o.concat([prev, kv], 1)
            out.append(rows[:, -self.window:])
        return tuple(out)

    def _ensure_rows(self, rows: list) -> list:
        return [r if (r is not None and int(r.shape[1]) == self.window) else self._zero_rows() for r in rows]

    def new_state(self) -> _State:
        st = _State()
        self.clear(st)
        return st

    def clear(self, st: _State) -> None:
        st.rows, st.n_ctx, st.valid = [None] * self.n_stages, 0, 0

    def truncate(self, st: _State, c: int) -> None:
        """drop the context of positions >= c: the ring's last rows leave, the older ones it no longer holds stay masked"""
        o, d = get_ops(self.OPS), int(st.n_ctx) - int(c)
        if d >= self.window:
            self.clear(st)
        elif d > 0:
            st.rows = [o.concat([o.zeros_like(r[:, :d]), r[:, :-d]], 1) for r in self._ensure_rows(st.rows)]
            st.valid = max(0, st.valid - d)
        st.n_ctx = int(c)

    def observe(self, st: _State, taps, pos0: int | None = None) -> None:
        T, n_ctx = int(taps.shape[0]), int(st.n_ctx)
        p0 = self.feed_start(st, pos0)
        if T <= 0:
            return
        a = max(0, T - self.window)
        t_slice, start, rows = taps[a:], p0 + a, self._ensure_rows(st.rows)
        with get_ops(self.OPS).nograd():
            if T - a <= self.block + 1:
                st.rows = list(self._c_append(self._at(start), t_slice, *rows))
            else:
                st.rows = list(self._append_rows_fn(start, t_slice, *rows))
        st.valid = min(self.window, (st.valid if n_ctx else p0) + T)             # a prompt first seen at p0 > 0 counts its cut rows
        st.n_ctx = p0 + T

    def warm(self, n_taps: int, depth: int) -> None:
        """compile the block pass over a full ring and the appends of 1 .. depth + 1 verified rows"""
        o, st, depth = get_ops(self.OPS), self.new_state(), min(depth, self.block)
        st.n_ctx = st.valid = self.window
        for _ in range(2):
            self.draft(st, 1, st.n_ctx, depth)
        for rows in range(1, depth + 2):
            for _ in range(2):
                self.observe(st, o.zeros((rows, n_taps * int(self.cfg.get("hidden_size", 5120))), "float16", self.dev))

    # ---- one draft block of N sessions ----
    # Batched across the sessions: the attention linears, the output head, the Markov bias. Per session: attention, o_a, the MoE and the shared MLP
    # (their kernels change their bits with the row count, or read the session's own ring).
    def _draft_attn(self, stg: dict, cur, lanes: list, s: int):
        """cur [N * L, H] -> the attention output rows; lanes[i] = (p0, valid_len, ring rows per stage)"""
        o = get_ops(self.OPS)
        n, L, hd = len(lanes), int(cur.shape[0]) // len(lanes), self.head_dim
        x16 = o.cast(cur, "float16")[None]
        qr = self._norm(self._lin(x16, stg["q_a"]), stg["q_a_norm"])
        q = o.permute(self._lin(qr, stg["q_b"]).reshape(1, n * L, self.n_head, hd), 0, 2, 1, 3)
        kv = self._norm(self._lin(x16, stg["kv"]), stg["kv_a_norm"])
        outs = []
        for i, (p0, valid_len, rows) in enumerate(lanes):
            prev = rows[s]
            qi = self.rope(q[:, :, i * L:(i + 1) * L], p0)
            own = self._fq8(self.rope(kv[:, i * L:(i + 1) * L][:, None], p0).reshape(1, L, hd))
            S_prev = int(prev.shape[1])
            full = o.cast_like(o.concat([prev, own], 1)[:, None], qi)
            valid = o.arange_like(S_prev + L, qi) >= (S_prev - valid_len)
            m1d = o.cast_like(o.where(valid, 0.0, -1e9), qi)
            mask = o.broadcast(m1d[None, None, None, :], (1, 1, L, S_prev + L))
            out = o.sink_attend(qi, full, mask, o.cast_like(stg["sinks"], qi), self.scale)
            out = self.rope(out, p0, inverse=True)
            out = o.permute(out.reshape(1, self.o_groups, -1, L, hd), 0, 1, 3, 2, 4).flatten(-2)
            outs.append(stg["o_a"](out))
        out = outs[0] if n == 1 else o.concat(outs, 2)
        out = o.permute(out, 0, 2, 1, 3).flatten(-2)
        return self._lin(out, stg["o_b"])[0]

    def _markov_bias(self, e):
        """e [N, rank] -> [N, V]. A batched head pads one row to two: the vector and the matrix product round differently"""
        o = get_ops(self.OPS)
        if self.row_invariant and int(e.shape[0]) == 1:
            return self._mm(o.concat([e, e], 0), self.markov_head)[:1]
        return self._mm(e, self.markov_head)

    def _draft_fn(self, ids, *args, ranked: bool = False):
        """ids [N * block]; args = per session (p0, valid_len, one ring per stage) -> (block drafts [N, block], their confidences [N, block]);
        ranked: + the candidate table of every session (_candidate_table)"""
        o = get_ops(self.OPS)
        with o.row_invariant() if self.row_invariant else contextlib.nullcontext():
            return self._draft_body(ids, args, ranked)

    def _candidate_table(self, logits, scores, anchors):
        """logits [N, B, V], scores: the same with each position biased by the greedy draft before it, anchors [N] -> [N, B, K + K * K] fp32, the table
        of head_ops.select_edges: the K best candidates of every position, then the probability of each after each candidate of the position before
        (position 0: after the anchor, K equal rows)"""
        o = get_ops(self.OPS)
        cand = o.top_any(scores, self.candidates)                                                # [N, B, K], one selection over every position
        n, B, K = cand.shape
        first = o.zeros((n, 1, K), cand.dtype, o.device_of(cand)) + o.cast_like(anchors, cand).reshape(n, 1, 1)
        emb = o.cast(self.markov_embed[o.concat([first, cand[:, :-1]], 1)], "float32")           # [N, B, K, rank]
        pairs = emb @ o.cast(self.markov_head[cand], "float32").swapaxes(-1, -2)                 # [N, B, K, K]
        probs = o.softmax(o.take_last(logits, cand)[:, :, None] + pairs, -1)
        return o.concat([o.cast(cand, "float32"), probs.reshape(n, B, K * K)], -1)

    def _draft_body(self, ids, args, ranked: bool = False):
        o, be, k = get_ops(self.OPS), self.be, 2 + self.n_stages
        lanes = [(args[i], args[i + 1], args[i + 2:i + k]) for i in range(0, len(args), k)]
        n, B = len(lanes), self.block

        def per_lane(f, *xs):
            if n == 1:
                return f(*xs)
            return o.concat([f(*[x[i * B:(i + 1) * B] for x in xs]) for i in range(n)], 0)

        h = be.expand_streams(be.embed(ids, norm_eps=0.0, table=self.embed_w), hc=self.hc)
        hcw = dict(hc=self.hc, eps=self.eps, hc_eps=self.hc_eps, magnitude=2.0, iters=self.iters)
        act = f"swiglu_clamp@{self.swiglu_limit}" if self.swiglu_limit else "swiglu"
        pre_prev = None
        for s, stg in enumerate(self.stages):
            pre_a, post_a, comb_a = be.hc_gates(h, fn=stg["hc_a_fn"], base=stg["hc_a_base"], scale=stg["hc_a_scale"], **hcw)
            cur = be.rmsnorm(be.hc_collapse(h, pre_prev, hc=self.hc), eps=self.eps, weight=stg["attn_norm"])
            y = self._draft_attn(stg, cur, lanes, s)
            s1 = be.hc_residual(h, post_a, o.cast_like(y, h), comb_a)
            pre_f, post_f, comb_f = be.hc_gates(s1, fn=stg["hc_f_fn"], base=stg["hc_f_base"], scale=stg["hc_f_scale"], **hcw)
            cur2 = be.rmsnorm(be.hc_collapse(s1, pre_a, hc=self.hc), eps=self.eps, weight=stg["ffn_norm"])
            sel, rw = be.moe_route(cur2, top_k=self.top_k, score="sqrtsoftplus", norm=True, scale=self.routed_scale,
                                   router=stg["router"], bias=stg["router_bias"])
            routed = per_lane(lambda x, i, w: self._experts(x, i, w, act=act, gate=stg["exp_gate"], up=stg["exp_up"], down=stg["exp_down"]), cur2, sel, rw)
            shared = per_lane(lambda x: be.dense_mlp(x, act="swiglu", limit=self.swiglu_limit, gate=stg["sh_gate"], up=stg["sh_up"], down=stg["sh_down"]), cur2)
            h = be.hc_residual(s1, post_f, o.cast_like(routed + shared, s1), comb_f)
            pre_prev = pre_f
        x = be.hc_collapse(h, pre_prev, hc=self.hc)
        hn = be.rmsnorm(x, eps=self.eps, weight=self.norm_w)
        logits = o.cast(be.lm_head(hn, vocab=self.vocab, softcap=0.0, weight=self.head_w), "float32")
        logits = logits.reshape(n, B, -1)
        anchors = ids.reshape(n, B)[:, 0]
        prev, toks, embs, scores = anchors, [], [], []
        for i in range(B):
            e = self.markov_embed[prev]
            embs.append(e)
            sc = logits[:, i] + self._markov_bias(e)
            prev = sc.argmax(-1)
            toks.append(prev)
            if ranked:
                scores.append(sc)
        emb = o.permute(o.stack(embs), 1, 0, 2).reshape(n * B, -1)
        cin = o.concat([o.cast(x, "float32"), o.cast(emb, "float32")], -1)
        w = o.cast(self.conf_w, "float32").T
        conf = o.sigmoid(per_lane(lambda c: c @ w, cin)[..., 0])        # per session: a plain matrix product may round by the rows of its launch
        out = o.permute(o.stack(toks), 1, 0), conf.reshape(n, B)
        return (*out, self._candidate_table(logits, o.permute(o.stack(scores), 1, 0, 2), anchors)) if ranked else out

    def _launch_draft(self, lanes: list, ranked: bool = False):
        """lanes = [(state, anchor, pos)], each at its anchor -> ([drafts [N, block], confidences [N, block], + the candidate tables if ranked], the rings read)"""
        o, n = get_ops(self.OPS), len(lanes)
        ids = o.as_long([t for _, anchor, _ in lanes for t in [int(anchor)] + [self.noise_id] * (self.block - 1)], self.dev)
        args, rings = [], []
        for st, _, pos in lanes:
            rows = self._ensure_rows(st.rows)
            rings += rows
            args += [self._at(pos), self._at(st.valid), *rows]
        fn = self._c_drafts.get((n, ranked))
        if fn is None:
            fn = self._c_drafts[n, ranked] = o.compile(functools.partial(self._draft_fn, ranked=True) if ranked else self._draft_fn)
        with o.nograd():
            out = fn(ids, *args)
        return out, rings

    def _draft_conf_many(self, sts, anchors, poss, depth: int | None = None) -> tuple[list, list]:
        """draft_conf of N sessions in ONE block pass (the head's shared weights are read once however many there are), one device eval ->
        (drafts per session, confidences per session)"""
        o = get_ops(self.OPS)
        toks, ps = [[] for _ in sts], [[] for _ in sts]
        live = [i for i, st in enumerate(sts) if poss[i] == st.n_ctx]
        picks = self.picks if len(self.picks) == len(sts) else ()                     # one a session: whose noise ranks its draft (None: greedy)
        ranked = bool(self.candidates and picks) and any(getattr(picks[i], "foresee", None) is not None for i in live)
        shown = [None] * len(sts)
        if live:
            out, rings = self._launch_draft([(sts[i], anchors[i], poss[i]) for i in live], ranked)
            o.eval(*out, *rings)
            for i, tr, cr in zip(live, out[0].tolist(), out[1].tolist()):
                toks[i], ps[i] = [int(v) for v in tr][:depth], [float(v) for v in cr][:depth]
            if ranked:                  # a lane whose noise is known takes the chain of its re-ranked table; the others keep the head's draft
                got = self._read_ranked(out[2], [picks[i] for i in live], self.candidates)
                chains = HO.chains(np.stack([t for t, _ in got]))
                for j, i in enumerate(live):
                    shown[i] = got[j][1]
                    if shown[i] is not None:
                        toks[i], ps[i] = chains[0][j][:depth], chains[1][j][:depth]
        if ranked:
            self._shown = shown
        return toks, ps

    def draft_conf(self, st: _State, anchor: int, pos: int, depth: int | None = None) -> tuple[list, list]:
        """the block in one pass -> (its first `depth` drafts, their confidences); ([], []) when the context is not at the anchor"""
        toks, ps = self._draft_conf_many([st], [anchor], [pos], depth)
        return toks[0], ps[0]

    def cut(self, conf: list) -> int:
        """fixed-depth rule: the number of leading drafts whose confidence is >= conf_threshold"""
        n = 0
        while n < len(conf) and conf[n] >= self.conf_threshold:
            n += 1
        return n

    def draft(self, st: _State, anchor: int, pos: int, depth: int) -> list[int]:
        """fixed-depth rule: the leading drafts (<= depth) whose confidence is >= conf_threshold"""
        if depth <= 0:
            return []
        toks, conf = self.draft_conf(st, anchor, pos, int(depth))
        return toks[:self.cut(conf)]
