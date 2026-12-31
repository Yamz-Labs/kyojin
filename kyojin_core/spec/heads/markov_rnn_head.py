# SPDX-License-Identifier: MIT
"""DSpark / DFlare Markov RNN block drafter: the head, its per-request state, the drafters and the binder, for every backend.
"""
from __future__ import annotations

from operator import itemgetter
from types import SimpleNamespace

from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import head_ops as HO
from kyojin_core.spec.heads.block_drafter import load_draft_gguf
from kyojin_core.spec.heads.context_drafter import ContextHead
from kyojin_core.spec.heads.rnn_head_cfg import mtp_cfg, mtp_file, tap_names  # noqa: F401


def _be_dev(x) -> bool:
    """the backend's linear serves device rows (CUDA / ROCm); a CPU pack keeps F.linear (same maths, bit-identical drafts)"""
    return bool(getattr(x, "is_cuda", False))


class _State:
    __slots__ = ("n_ctx", "k", "v", "kpos", "rnn", "cap")


class DsparkRnnHead(ContextHead):
    """the DSpark / DFlare rnn_hidden draft head (shared weights, one per pack; per-request caches live in _State), written ONCE: weights,
    context observe, block pass, Markov token chain, for both OpTables. The target's embedding / lm_head come from its graph nodes
    (`graph`), else from the weights by name (quantized 8-bit vocab products where the table has them). An OpTable that TRACES runs the
    draft as one compiled function over the live rows of the caches; the others run it eagerly and write the block into the cache in place."""

    OPS = "torch"
    drafter_name = "dspark"
    head_q = M_q = None
    MAX_GRAPHS = 8                  # sessions draft one by one: each has its store, so its own graph
    _first = 0                      # drafts of the captured first stage
    cap = 8192                      # rows of a new state (an eager one grows from it)

    def __init__(self, kind: str, cfg: dict, be, W, mtp_path: str, *, graph=None, cap: int = 8192):
        m = mtp_cfg(cfg)
        if m is None or mtp_path is None:
            raise ValueError("DsparkRnnHead: needs a rnn_hidden mtp_config and mtp.safetensors")
        self.OPS, self.be, self.W = kind, be, W
        o = get_ops(kind)
        self.strict_feed = self.use_depth_gate = o.TRACES   # a compiled draft has no open chain: the per-request RateDepth gate picks its depth
        tc = cfg.get("text_config", cfg)
        self._init_dims(m)
        self.cap = int(cap)                                 # traced drafts want caches of one fixed size; eager ones grow from it
        self.vocab = int(tc.get("unpadded_vocab_size", tc.get("vocab_size", cfg.get("vocab_size_unpadded", cfg.get("vocab_size", 201024)))))
        self.head_w = self.embed_w = self.embed_norm = None
        if graph is not None:
            self.n_embed = next(n for n in graph.nodes if n.block == "embed")
            self.n_head = next(n for n in graph.nodes if n.block == "lm_head")
            tw = W(self.n_embed.weights["table"])
        else:
            tw = self.embed_w = W("embed.weight")
            self.embed_norm, self.head_w = W("embed_norm.weight"), W("head.weight")
            self.target_eps = float(tc.get("rms_norm_eps", cfg.get("attention.layer_norm_rms_epsilon", 1e-6)))
        self.dev = o.device_of(tw) if o.is_tensor(tw) else (None if o.TRACES else "cuda")
        raw = load_draft_gguf(o, mtp_path, self.dev, packed=False) if mtp_path.endswith(".gguf") else o.load_file(mtp_path, self.dev)
        self.wts = o.softmax(o.cast(raw["fuse_weight"], "float32"), -1)                   # [L + 1, n_taps]
        self.wo, self.bo = self._init_layers(raw)
        del raw
        with o.nograd():
            self._vocab_products()
        self.depth = int(_flags.value("spec_depth") or min(4, self.block - 1))
        o.eval(self.wts, self.mask_embed, self.norm_w, self.mnorm, self.w1, self.wj, self.bj, self.wo, self.bo,
               *(x for x in (self.M, self.c0, *(self.M_q or ()), *(self.head_q or ())) if x is not None),
               *(v for ly in self.layers for k, v in ly.items() if k != "local"))
        o.release_cache()                                    # the load / M peak leaves GBs cached: give them back before the target sizes its KV

    def _init_dims(self, m: dict) -> None:
        self.H, self.L = int(m["hidden_size"]), int(m["num_hidden_layers"])
        self.NH, self.NKV, self.HD = int(m["num_attention_heads"]), int(m["num_key_value_heads"]), int(m["head_dim"])
        self.ff, self.eps = int(m["intermediate_size"]), float(m.get("rms_norm_eps", 1e-6))
        self.theta = float(m.get("rope_theta", 1e6))
        self.local = {int(i) for i in (m.get("local_layer_ids") or ())}
        self.window, self.block, self.rank = int(m.get("sliding_window_size", 1024)), int(m.get("block_size", 8)), int(m.get("markov_rank", 256))
        self.n_taps = len(m.get("target_layer_ids") or ())
        self.scale = self.HD ** -0.5

    def _init_layers(self, raw: dict):
        o = get_ops(self.OPS)

        def f32(w): return o.cast(w, "float32")
        def bf(*names): return o.contiguous(o.cast(o.concat([raw[n] for n in names], 0), "bfloat16"))
        self.mask_embed, self.norm_w = f32(raw["mask_embed"]), f32(raw["norm.weight"])
        self.layers = []
        for l in range(self.L):
            p, a = f"layers.{l}.", f"layers.{l}.self_attn."
            self.layers.append(dict(
                dn=f32(raw[p + "dflare_norm.weight"]), inn=f32(raw[p + "input_layernorm.weight"]), post=f32(raw[p + "post_attention_layernorm.weight"]),
                qn=f32(raw[a + "q_norm.weight"]), kn=f32(raw[a + "k_norm.weight"]), knc=f32(raw[a + "k_norm_ctx.weight"]),
                wqkv=bf(a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"),
                wkvc=bf(a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"), wo=bf(a + "o_proj.weight"),
                wgu=bf(p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"), wd=bf(p + "mlp.down_proj.weight"), local=l in self.local))
        mh = "markov_head."
        self.mnorm = f32(raw[mh + "dflare_norm.weight"])
        self.w1 = o.contiguous(raw[mh + "markov_w1.weight"])
        self.wj, self.bj = bf(mh + "rnn_proj.weight"), f32(raw[mh + "rnn_proj.bias"])
        return f32(raw[mh + "hidden_out.weight"]), f32(raw[mh + "hidden_out.bias"])

    def _vocab_products(self) -> None:
        """M = W_head[:vocab] @ hidden_out ([V, rank] bf16) and c0 = W_head[:vocab] @ hidden_out_bias ([V] fp32); quantized 8-bit where the
        table has it (M ~55 MB under the SLC, the head 2x less bandwidth)"""
        o = get_ops(self.OPS)
        self.M = self.c0 = None
        if self.head_w is None:                                              # through the target's lm_head node
            cols = [self._head_raw(o.contiguous(self.wo.T[i:i + 32])) for i in range(0, self.wo.shape[1], 32)]
            self.M = o.cast(o.contiguous(o.concat(cols, 0).T), "bfloat16")
            self.c0 = o.contiguous(self._head_raw(self.bo[None])[0])
        elif o.is_tensor(self.head_w):
            wh = self.head_w[:self.vocab]
            wo, bo = o.cast_like(self.wo, wh), o.cast_like(self.bo, wh)
            parts = [(wh[a:a + 32768] @ wo, wh[a:a + 32768] @ bo) for a in range(0, self.vocab, 32768)]   # chunked: tiny peak temporaries
            self.M = o.concat([o.cast(m, "bfloat16") for m, _ in parts], 0)
            self.c0 = o.concat([o.cast(c, "float32") for _, c in parts], 0)
            if self.rank % 64 == 0 and self.H % 64 == 0:
                self.M_q, self.head_q, self.M = o.quantize(self.M), o.quantize(wh), None

    # ---- kernels ----
    def _lin(self, x, w):
        """x @ w.T in w's dtype: through the pack backend's linear when it has one and x is on its device, else the table's"""
        o = get_ops(self.OPS)
        x = o.cast(x, o.dtype_of(w))
        be = getattr(self, "be", None)
        if be is not None and _be_dev(x) and hasattr(be, "linear"):
            return be.linear(x, weight=w)
        return o.linear(x, w)

    def _mm(self, x, w):
        return get_ops(self.OPS).cast(self._lin(x, w), "float32")

    def _head_raw(self, x):
        """[.., V] fp32 logits of the target's unembedding"""
        o = get_ops(self.OPS)
        if self.head_w is None:
            return o.cast(self._node(self.n_head, x, softcap=0.0)[..., :self.vocab], "float32")
        if self.head_q is not None:
            return o.cast(o.quantized_mm(x, self.head_q), "float32")
        if o.is_tensor(self.head_w):
            wh = self.head_w[:self.vocab]
            return o.cast(o.linear(o.cast_like(x, wh), wh), "float32")
        return o.cast(self.be._linear(x, self.head_w)[..., :self.vocab], "float32")

    def _embed(self, ids):
        o = get_ops(self.OPS)
        if self.embed_w is None:
            return o.cast(self._node(self.n_embed, ids), "float32").reshape(-1, self.H)
        e = self.embed_w[ids] if o.is_tensor(self.embed_w) else self.be.embed(ids, norm_eps=0.0, table=self.embed_w)
        e = o.cast(e, "float32")
        return o.rms32(e, o.cast(self.embed_norm, "float32"), self.target_eps) if self.embed_norm is not None else e

    def _markov(self, lat):
        """[V] fp32 correction of the vocab base from the chain's latent"""
        o = get_ops(self.OPS)
        if self.M_q is not None:
            return o.cast(o.quantized_mm(lat[None], self.M_q)[0], "float32")
        if self.M is not None:
            return o.cast(self._lin(lat[None], self.M)[0], "float32")
        return self._head_raw((self._mm(lat[None], self.wo)[0] + self.bo)[None])[0]

    _weights = staticmethod(itemgetter("inn", "wqkv", "wo", "post", "wgu", "wd"))

    def _w1(self, prev):
        return get_ops(self.OPS).cast(self.w1[prev], "float32")[0]

    # ---- per-request state ----
    def _zeros_kv(self, rows: int):
        return get_ops(self.OPS).zeros((rows, self.NKV, self.HD), "bfloat16", self.dev)

    def _unwritten(self, rows: int):
        return get_ops(self.OPS).zeros((rows,), "float32", self.dev) + 1e9

    def new_state(self, cap: int = 0) -> _State:
        s = _State()
        s.cap = max(int(cap) or self.cap, self.window)
        s.k, s.v, s.kpos = [], [], []
        for ly in self.layers:
            sz = self.window if ly["local"] else s.cap
            s.k.append(self._zeros_kv(sz))
            s.v.append(self._zeros_kv(sz))
            s.kpos.append(self._unwritten(sz))
        s.rnn, s.n_ctx = get_ops(self.OPS).zeros((self.H,), "float32", self.dev), 0
        return s

    def clear(self, s: _State) -> None:
        """in place where the table writes in place: a captured draft holds these buffers"""
        o = get_ops(self.OPS)
        s.kpos = [o.set_rows(kp, 0, self._unwritten(kp.shape[0])) for kp in s.kpos]
        s.rnn = o.set_rows(s.rnn, 0, o.zeros_like(s.rnn))
        s.n_ctx = 0

    def truncate(self, s: _State, c: int) -> None:
        """drop the context of positions >= c"""
        o = get_ops(self.OPS)
        s.kpos = [o.drop_from(kp, c, 1e9) for kp in s.kpos]
        s.n_ctx = c

    def grow(self, s: _State, need: int) -> None:
        """the global layers' caches to at least `need` rows (doubling; the local rings keep their window)"""
        if need <= s.cap:
            return
        o, cap = get_ops(self.OPS), max(need, 2 * s.cap)
        for l, ly in enumerate(self.layers):
            if not ly["local"]:
                s.k[l] = o.set_rows(self._zeros_kv(cap), 0, s.k[l])
                s.v[l] = o.set_rows(self._zeros_kv(cap), 0, s.v[l])
                s.kpos[l] = o.set_rows(self._unwritten(cap), 0, s.kpos[l])
        s.cap = cap

    # ---- context ----
    def observe(self, s: _State, taps, pos0: int | None = None) -> None:
        with get_ops(self.OPS).nograd():
            self._observe(s, taps, pos0)

    def _observe(self, s: _State, taps, pos0) -> None:
        o = get_ops(self.OPS)
        T_all = int(taps.shape[0])
        start = self.feed_start(s, pos0)
        if T_all <= 0:
            return
        if not o.TRACES:                                                             # fixed caches otherwise
            self.grow(s, start + T_all + self.block)
        for a0 in range(0, T_all, 1024):
            sub = taps[a0:a0 + 1024]
            T, p0 = int(sub.shape[0]), start + a0
            mixed = o.einsum("tih,ri->rth", o.cast(sub.reshape(T, self.n_taps, self.H), "float32"), self.wts)   # [L + 1, T, H]
            pos = o.cast(o.arange_like(T, sub) + p0, "float32")
            for l, ly in enumerate(self.layers):
                k, v = HO.rnn_context_kv(o, self, mixed[l], ly["dn"], ly["wkvc"], ly["knc"], p0)
                n, at, rows = T, p0, (k, v, pos)
                if ly["local"]:                                                      # ring of `window` rows: the last ones, split at the wrap
                    n = min(T, self.window)
                    at = (p0 + T - n) % self.window
                    rows = (k[-n:], v[-n:], pos[-n:])
                head = min(n, self.window - at) if ly["local"] else n
                for buf, x in zip((s.k, s.v, s.kpos), rows):
                    buf[l] = o.set_rows(buf[l], at, x[:head])
                    if head < n:
                        buf[l] = o.set_rows(buf[l], 0, x[head:])
            if a0 + T >= T_all:
                s.rnn = o.set_rows(s.rnn, 0, o.rms32(mixed[self.L, T - 1], self.mnorm, self.eps))
            if T_all > 1024:
                o.eval(*s.k, *s.v, *s.kpos, s.rnn)
        s.n_ctx = start + T_all

    # ---- one draft block ----
    def _rotary(self, pos):
        """-> rotate(x [B, heads, HD]) at positions pos .. pos + B - 1; eager: ONE cos / sin table per block, shared by q and k of every layer.
        BACKEND-ONLY (with _norm_rot): the traced variant on torch gives the same bits but a 1.153x draft (RTX 3090, ctx 1024: 4.19 against 3.63 ms; Strix 1.035x);
        the eager one on MLX is refused (rms_norm takes a 1-d weight) and its table is 2.7e-3 off fast.rope at position 60000"""
        o = get_ops(self.OPS)
        if o.TRACES:
            return lambda x: o.rope_tnh(x, self.theta, pos)
        ref, inv = self.mask_embed, getattr(self, "_inv", None)
        if inv is None:                                                     # the inverse frequencies, once per head
            inv = self._inv = self.theta ** (-o.cast(o.arange_like(self.HD // 2, ref) * 2, "float32") / self.HD)
        ang = o.cast(o.arange_like(self.block, ref) + pos, "float32")[:, None] * inv[None]
        c, sn = o.cos(ang)[:, None], o.sin(ang)[:, None]
        return lambda x: o._rope_rot(x, c, sn, self.HD)

    def _norm_rot(self, ly, q, k, rot):
        o = get_ops(self.OPS)
        if o.TRACES:
            return rot(o.rms32(q, ly["qn"], self.eps)), rot(o.rms32(k, ly["kn"], self.eps))
        w = ly.get("qkn")                                                            # eager: one norm + one rotary over q and k together
        if w is None:
            w = ly["qkn"] = o.contiguous(o.concat([o.broadcast(ly["qn"][None], (self.NH, self.HD)), o.broadcast(ly["kn"][None], (self.NKV, self.HD))], 0))
        qk = rot(o.rms32(o.concat([q, k], 1), w, self.eps))
        return qk[:, :self.NH], qk[:, self.NH:]

    def _cache_reader(self, s: _State, pos):
        """the block's attention over (context, block) -> attend(l, layer, q, k, v, b_pos). A global layer of an eager table writes the block's
        K / V at their own slots pos .. pos + B - 1 (free: past n_ctx, observe() overwrites them) and attends over the cache in place
        (8K: 2 x 16 MB per layer not copied); a traced table and a local ring concatenate. A row past the block (never written) is masked;
        a local layer also masks rows older than its window. One mask per layer kind."""
        o = get_ops(self.OPS)
        B, masks = self.block, {}

        def read(l, ly, q, k, v, b_pos):
            local = ly["local"]
            if local or o.TRACES:
                kk, vv, kp = o.concat([s.k[l], k], 0), o.concat([s.v[l], v], 0), o.concat([s.kpos[l], b_pos], 0)
            else:
                if o.is_tensor(pos):                                               # a captured draft: the live rows of the store, the block's slots by index
                    at = o.arange_like(B, q) + pos
                    kk, vv, kp = (o.ring_write(x[l], at, y, 0) for x, y in ((s.k, k), (s.v, v), (s.kpos, b_pos)))
                    return mask_attend(local, q, kk, vv, kp)
                if s.k[l].shape[0] < pos + B:
                    self.grow(s, pos + B)
                s.k[l][pos:pos + B], s.v[l][pos:pos + B], s.kpos[l][pos:pos + B] = k, v, b_pos
                kk, vv, kp = s.k[l][:pos + B], s.v[l][:pos + B], s.kpos[l][:pos + B]      # slot i = position i
            return mask_attend(local, q, kk, vv, kp)

        def mask_attend(local, q, kk, vv, kp):
            if local not in masks:
                bad = kp > pos + (B - 1)
                if local:
                    bad = bad | ((kp < pos) & ((pos - kp) > self.window))
                masks[local] = o.cast(o.where(bad, -1e9, 0.0), "bfloat16")
            return o.cast(o.block_attend(q, kk, vv, masks[local], self.scale), "float32")

        return read

    def _hidden_rows(self, anchor_ids, pos, cache):
        """the block pass [anchor, mask * (B - 1)] at positions pos .. -> final hidden rows [B, H]; cache = the backend's attention reader"""
        o = get_ops(self.OPS)
        B, NH, NKV, HD = self.block, self.NH, self.NKV, self.HD
        qd, kvd = NH * HD, NKV * HD
        x = o.concat([self._embed(anchor_ids), o.broadcast(self.mask_embed[None], (B - 1, self.H))], 0)
        b_pos = o.cast(o.arange_like(B, x) + pos, "float32")
        rot = self._rotary(pos)

        def attend(l, ly, qkv):
            q, k = self._norm_rot(ly, qkv[:, :qd].reshape(B, NH, HD), qkv[:, qd:qd + kvd].reshape(B, NKV, HD), rot)
            v = qkv[:, qd + kvd:].reshape(B, NKV, HD)
            return cache(l, ly, o.cast(q, "bfloat16"), o.cast(k, "bfloat16"), o.cast(v, "bfloat16"), b_pos)

        return HO.rnn_block(o, self, x, attend)

    def _start_chain(self, hid, anchor_ids, rows: int) -> dict:
        """the chain continuation after the block pass: hidden rows, vocab base of the first `rows` drafted positions, zero latent"""
        o = get_ops(self.OPS)
        base = self._head_raw(hid[1:rows + 1])
        if self.c0 is not None:
            base = base + self.c0
        return {"hid": hid, "base": base, "state": o.zeros_like(self._w1(anchor_ids.reshape(1))), "prev": anchor_ids[0], "i": 0}

    def _block(self, s: _State, anchor, pos: int, rows: int) -> dict:
        """anchor: a host int or a device [1] array (a captured draft: no host-to-device copy inside the pass)"""
        o = get_ops(self.OPS)
        with o.nograd():
            ids = anchor.reshape(1) if o.is_tensor(anchor) else o.as_long([int(anchor)], self.dev)
            return self._start_chain(self._hidden_rows(ids, pos, self._cache_reader(s, pos)), ids, rows)

    def _chain(self, s: _State, c: dict, n: int):
        """n more steps of the low-rank token chain (device arrays, no host read): ([token], [probability of that token]).
        prev indexes with a 1-d array (a 0-d index reads it back to the host: not capturable in a CUDA / HIP graph)"""
        o = get_ops(self.OPS)
        with o.nograd():
            toks, ps, c["state"], c["prev"] = HO.rnn_chain(o, self, c["hid"], c["base"], s.rnn, c["state"], c["prev"].reshape(1), c["i"], n)
        c["i"] += n
        return toks, ps

    def _read(self, toks, ps):
        o = get_ops(self.OPS)
        t = o.stack([o.cast(o.stack(toks), "float32"), o.stack(ps)]).tolist()
        return [int(v) for v in t[0]], [float(v) for v in t[1]]

    def draft(self, s: _State, anchor: int, pos: int, depth: int) -> list:
        """block + n chain steps as ONE function of (anchor, position, context vector, the caches' live rows), compiled where the table traces"""
        n, none = HO.gate(depth, self.block - 1, pos, s.n_ctx)
        if not n:
            return none[0]
        o, L = get_ops(self.OPS), self.L
        if o.TRACES:
            live = min(self.cap, max(512, ((int(pos) + 511) // 512) * 512))  # 512-row buckets: no attention over the whole cache at short ctx
        else:
            live = int(pos) + self.block                                    # the block's own slots included: written in place
            self.grow(s, live)
        flat = tuple(x[l] if ly["local"] else x[l][:live] for x in (s.k, s.v, s.kpos) for l, ly in enumerate(self.layers))

        def run(a, p, rnn, *kv):
            st = SimpleNamespace(k=list(kv[:L]), v=list(kv[L:2 * L]), kpos=list(kv[2 * L:]), rnn=rnn)
            return o.stack(self._chain(st, self._block(st, a, p, n), n)[0])

        fn = run
        if o.TRACES and (self.embed_w is None or o.is_tensor(self.embed_w) or getattr(self.embed_w, "traces", False)):  # a backend embed kernel is not traceable
            fn = self.compiled((n, live), run)
        toks = fn(o.as_long([int(anchor)], self.dev), self._at(pos), s.rnn, *flat)
        o.eval(toks, s.rnn, *s.k, *s.v, *s.kpos)
        return toks.tolist()

    def draft_conf(self, s: _State, anchor: int, pos: int, depth: int):
        """-> (up to depth drafts, their probabilities, continuation for draft_more); ONE host read."""
        n, none = HO.gate(depth, self.block - 1, pos, s.n_ctx)
        if not n:
            return (*none, None)
        if self._graph_ok():
            return self._captured_conf(s, anchor, pos, n)
        c = self._block(s, anchor, pos, self.block - 1)
        return self._read(*self._chain(s, c, n)) + (c,)

    def _captured_conf(self, s: _State, anchor: int, pos: int, n: int):
        """draft_conf as one device graph over the store's live rows (a power of two: one capture per doubling); it runs the longest first stage
        asked so far, so a shorter one (the end of a reply) is served by the same graph and gets its extra drafts too"""
        o = get_ops(self.OPS)
        n = self._first = max(n, self._first)
        self.grow(s, int(pos) + self.block)
        live = min(s.cap, max(1024, 1 << (int(pos) + self.block - 1).bit_length()))
        kv = [[x if ly["local"] else x[:live] for ly, x in zip(self.layers, xs)] for xs in (s.k, s.v, s.kpos)]

        def run(tok, at):
            st = SimpleNamespace(k=kv[0], v=kv[1], kpos=kv[2], rnn=s_rnn)
            c = self._block(st, tok, at, self.block - 1)
            toks, ps = self._chain(st, c, n)
            return o.stack([o.cast(o.stack(toks), "float32"), o.stack(ps)]), c

        s_rnn = s.rnn
        out, c = self._replay(n, run, anchor, pos, (*kv[0], *kv[1], *kv[2], s_rnn))
        t, p = out.tolist()
        return [int(v) for v in t], p, dict(c)                      # the open chain: a copy, the graph's own record stays at step n

    def draft_more(self, s: _State, c, n: int):
        """the next n drafts of the chain begun by draft_conf (continuation c): (tokens, probabilities)"""
        n = min(int(n), int(c["base"].shape[0]) - c["i"]) if c is not None else 0
        if n <= 0:
            return [], []
        return self._read(*self._chain(s, c, n))
