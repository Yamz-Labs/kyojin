# SPDX-License-Identifier: MIT
"""Block (DFlash-family) speculative drafter, written ONCE for every backend: the compute side of an external drafter pack (formats, tap
convention, depth and env in kyojin_core/spec/block_draft.py). Config- and weight-driven, no model names.
  context  h_ctx = hidden_norm(fc(concat(taps))) per committed row; every layer's K / V of it kept in a ring of the layer's reach (W - 1 rows for a
           sliding layer, the state cap otherwise; slot = position % R, a position per slot, -1e9 = empty)
  block    x = embed([anchor, mask, ...]) * input scale at positions a .. a + B - 1; pre-norm attention over [context rows | block rows], SwiGLU MLP,
           optional grouped dynamic 2-tap convolutions around attention / MLP (weights attention_conv / mlp_conv)
  mask     context rows strictly before the anchor; causal layers clip each query row to its own window and see block rows j <= i, bidirectional
           layers see the anchor's ring and every block row
  head     logits rows -> tokens: argmax | candidate selector (top-k + codebook edge scores) | vanilla Markov bias chain; each draft carries its
           probability under its row's scores (propose_conf / extend_conf for the measured-depth policy, spec/policy.py)
Embedding / lm_head: the pack's own when present, else the target graph's `embed` / `lm_head` nodes through the backend (any weight format), as the
published drafters read them: the table's rows with its scale / learned norm, without the weightless norm the target's own forward adds, and the head's
raw logits (no softcap, no output multiplier: the drafter's config carries its own out_mult).
The per-session drafter over it is spec/heads/context_drafter.ContextDrafter.

`BlockDraftHead(kind, ...)` is the one head of every backend; its kernels are OpTable primitives (draft_*, ring_write, drop_from).
_mm / _norm / _proj / _ctx / _glu / _topk / _attend, _embed, _logits and _pick(sts, anchors, poss, n) (the block pass, one host read)."""
from __future__ import annotations

import functools
import os
from types import SimpleNamespace

import numpy as np

from kyojin_core import settings
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.verify_ahead import DraftBehindMany
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import block_draft as BD, draft_rank, head_ops as HO, tree
from kyojin_core.spec.heads.context_drafter import ContextHead
from kyojin_core.weights.pack_ops import join_rows
from kyojin_core.weights.tensor import Tensor

EMPTY = -1e9
tap_names = BD.tap_names                                  # one copy (spec/block_draft): the stream-target mix included


def _packed(w) -> bool:
    """a stored weight handle (materialize_draft_weights): served packed by the shared foreign-quant kernels"""
    return isinstance(w, Tensor) or callable(w)            # callable: OpTable.stored_weight made it the backend's linear


def df2p_weights(pk, put):
    """a DF2P `.pack` (open DFlash2Pack) -> (config for BD.describe, raw weights of a block drafter head). put(fp32 numpy, is_f32) -> the
    backend's array. Generic by pack header; no model names."""
    from kyojin_core.spec.heads.dflash2 import DFlash2Config
    c = DFlash2Config.from_pack(pk)
    bb = {"hidden_size": c.hidden, "num_attention_heads": c.heads, "num_key_value_heads": c.kv_heads, "head_dim": c.head_dim,
          "rms_norm_eps": c.eps, "rope_parameters": {"rope_theta": c.rope_theta}, "num_hidden_layers": c.layers,
          "layer_types": ["sliding_attention"] * c.layers, "sliding_window": c.window, "vocab_size": c.vocab}
    dc = {"target_layer_ids": list(c.taps), "block_size": c.block, "mask_token_id": c.mask_token, "causal": bool(c.causal),
          "sample_from_anchor": False, "input_embedding_scale": 1.0, "output_multiplier": 1.0, "selector_top_k": c.top_k,
          "conv_group_size": c.conv_group}
    raw = {}
    for name, info in pk.tensors.items():
        arr = np.asarray(pk.tensor(name), dtype=np.float32).reshape(info.shape)
        if name.endswith("_conv.base_kernel"):
            arr = arr.reshape(2, c.conv_kernel, c.hidden)
        elif len(info.shape) == 2 and (info.quant == "f32" and info.shape[1] == 1 or name.endswith("norm.weight") and info.shape[0] == 1):
            arr = arr.reshape(-1)                                             # norm vector stored as (n, 1) or (1, n): MLX rms_norm takes 1-D
        raw[name.removeprefix("model.")] = put(np.ascontiguousarray(arr), info.quant == "f32")
    return {**bb, "model_type": "dflash2", "dflash_config": dc}, raw


def materialize_draft_weights(raw: dict, ops, packed: bool, **kw) -> dict:
    """a drafter directory's stored tensors as the head reads them: FQ4 and NVFP4 kept packed (packed=True) or expanded"""
    from kyojin_core.weights.fq4 import GROUP
    from kyojin_core.weights.pack_ops import fq4_blocks, fq4_materialize, nvfp4_composites, nvfp4_materialize
    raw = {k.removeprefix("model."): v for k, v in raw.items()}
    raw = fq4_blocks(ops, raw) if packed else fq4_materialize(ops, raw, group=GROUP)
    # the tables read by rows (embedding, lm_head) are no linears: always expanded. kw: a lazy backend's settle
    raw = nvfp4_composites(ops, raw) if packed else raw
    stored = {k: v for k, v in raw.items() if isinstance(v, Tensor)}
    return {**stored, **nvfp4_materialize(ops, {k: v for k, v in raw.items() if k not in stored}, **kw)}


def load_draft_gguf(o, path: str, dev, packed=None) -> dict:
    """the tensors of a .gguf drafter under the directory format's names: block-quantized matrices kept packed where the device serves them, the rest
    (norms, kernels, the codebooks and tables read by rows) in bf16 as the directory packs store it. packed=False: all of them"""
    from kyojin_core.weights.ggml_dequant import dequant
    from kyojin_core.weights.gguf import GgufFile
    from kyojin_core.weights.source import _gguf_tensor
    g, packed, raw = GgufFile(path), o.draft_packed(dev) if packed is None else packed, {}
    for name, ti in g.tensors.items():
        n, t = BD.gguf_name(name), _gguf_tensor(g, ti)
        if n is None:
            continue
        if packed and ti.blk[0] > 1 and not n.endswith(("codebook.weight", "embed_tokens.weight")):
            raw[n] = t
        else:
            raw[n] = o.to(o.cast(o.asarray(dequant(ti.tname, t.view(), ti.shape[-1]).reshape(ti.shape)), "bfloat16"), dev)
    return raw


def load_draft_dir(o, ddir: str, dev) -> dict:
    """every safetensors file of a drafter pack, packed 4-bit weights kept packed where the device serves them; or its one .gguf file"""
    if ddir.endswith(".gguf"):
        return load_draft_gguf(o, ddir, dev)
    raw = {}
    for f in sorted(os.listdir(ddir)):
        if f.endswith(".safetensors"):
            raw.update(o.load_file(os.path.join(ddir, f), "cpu"))
    raw = materialize_draft_weights(raw, o, packed=o.draft_packed(dev), settle=o.eval)
    return {k: (v if _packed(v) else o.to(v, dev)) for k, v in raw.items()}


class BlockDraftHead(HO.DraftTokens, ContextHead):
    """shared weights of one external block drafter (one per engine); per-session context lives in the state (new_state):
    n_ctx + per layer a ring k / v [NKV, R, HD] and the position of each ring slot p [R] (EMPTY = none)"""

    OPS = "torch"
    ctx_window = 0                  # > 0: every row reads the context positions >= anchor - ctx_window (DF2P), whatever its own window
    softcap = 0.0                   # candidate selector score cap (0: none)
    CUT_ROWS = True
    _many = None                    # the next batched round's draft, launched behind its verify pass (engine/verify_ahead.DraftBehindMany)
    _many_shape = None              # (top, head rows) of the last batched draft pass
    _many_written = True            # the ring writes of that feed are served on this device
    _tap_sig = None                 # (width, dtype) of the context rows the batched draft graph takes
    _fold_in = None                 # those graphs' context rows [rows, width] and positions [rows]: one pair for all, they replay one at a time
    FEED_JOINT_ROWS = 64            # most context rows of several sessions in one feed pass: the products' few-row route, in the weights' own precision
    drafter_name = property(lambda self: f"block:{self.kind}")
    depth = property(lambda self: BD.depth(self.desc))

    def __init__(self, kind: str, ddir: str, g, be, W, cap: int, dev=None, log=print, loaded=None, taps=None):
        self.OPS = kind
        o = get_ops(kind)
        self.strict_feed = o.TRACES
        cfg, raw = loaded or (None, None)                 # loaded: a DF2P pack (df2p_head.df2p_setup), its context rule set by its own head
        cfg = BD.load_config(ddir) if cfg is None else cfg
        d = self._init_meta(ddir, cfg, g, be, W, cap, taps)
        self.dev = o.draft_device(W(self.n_embed.weights["table"]) if self.n_embed is not None else None, dev)
        raw = load_draft_dir(o, ddir, self.dev) if raw is None else raw
        fc = raw["fc.weight"]
        self.dt = fc.dtype if o.is_tensor(fc) else o.dtype("bfloat16")
        nl = self._init_weights(raw, cfg, d)
        del raw
        self._hold_stored(o)
        keep = [v for ly in self.layers for v in (ly.inn, ly.post, ly.qn, ly.kn, ly.wq, ly.wo, ly.wgu, ly.wd)]
        o.eval(*(x for x in (*keep, self.w_ctx, self.fc, self.hnorm, self.norm, self.embed_w, self.head_w) if o.is_tensor(x)))
        o.release_cache()
        self.compile_on = o.TRACES
        self._finish_init_log(ddir, nl, d, log)

    def _init_meta(self, ddir: str, cfg: dict, g, be, W, cap: int, taps=None):
        d = BD.describe(cfg)
        BD.apply_dims(self, ddir, cfg, d, cap)
        self.taps = BD.tap_names(d, g) if taps is None else tuple(taps)
        self.n_taps = len(self.taps)
        self.be, self.W, self.g = be, W, g
        self.n_embed = next((n for n in g.nodes if n.block == "embed"), None)
        self.n_head = next((n for n in g.nodes if n.block == "lm_head"), None)
        self.kvd = self.NKV * self.HD
        return d

    def _init_weights(self, raw: dict, cfg: dict, d: dict) -> int:
        o = get_ops(self.OPS)
        bb, f32 = d["bb"], self._f32

        def fuse_fn(ws):                              # one fused weight (q|k|v, the context's k|v); a list where packed members cannot be joined
            return join_rows(ws) if all(_packed(w) for w in ws) else list(ws) if any(_packed(w) for w in ws) else o.contiguous(o.concat(ws, 0))

        def pair_fn(ws):                              # gate, up: fuse when joinable (dense or matching packed format), else keep apart
            return fuse_fn(ws)
        nl = int(bb["num_hidden_layers"])
        types = bb.get("layer_types") or ["full_attention"] * nl
        sw = bb.get("sliding_window")
        self.layers, kv_w = [], []
        for i in range(nl):
            p = f"layers.{i}."
            wk, wv = raw[p + "self_attn.k_proj.weight"], raw[p + "self_attn.v_proj.weight"]
            ly = SimpleNamespace(
                inn=f32(raw[p + "input_layernorm.weight"]), post=f32(raw[p + "post_attention_layernorm.weight"]),
                qn=f32(raw[p + "self_attn.q_norm.weight"]), kn=f32(raw[p + "self_attn.k_norm.weight"]),
                wq=fuse_fn([raw[p + "self_attn.q_proj.weight"], wk, wv]),
                wo=raw[p + "self_attn.o_proj.weight"],
                wgu=pair_fn([raw[p + "mlp.gate_proj.weight"], raw[p + "mlp.up_proj.weight"]]),
                wd=raw[p + "mlp.down_proj.weight"], conv=None, causal=bool(d["causal"][i]),
                window=int(sw) if (types[i] == "sliding_attention" and sw) else None)
            kv_w += [wk, wv]
            if p + "attention_conv.base_kernel" in raw:
                gs = int((cfg.get("dflash_config") or {}).get("conv_group_size", 16))
                ab, mb = ([o.contiguous(o.cast(b[s], "float32")) for s in (0, 1)] for b in (raw[p + "attention_conv.base_kernel"], raw[p + "mlp_conv.base_kernel"]))
                ly.conv = (gs, ab, raw[p + "attention_conv.kernel_projection.weight"], mb, raw[p + "mlp_conv.kernel_projection.weight"])
            ly.R = (ly.window - 1) if ly.window else self.cap
            self.layers.append(ly)
        self.w_ctx = fuse_fn(kv_w)
        self.fc, self.hnorm, self.norm = raw["fc.weight"], f32(raw["hidden_norm.weight"]), f32(raw["norm.weight"])
        self.embed_w, self.head_w = raw.get("embed_tokens.weight"), raw.get("lm_head.weight")
        if (self.embed_w is None and self.n_embed is None) or (self.head_w is None and self.n_head is None):
            raise KeyError("block drafter: no embedding / lm_head (neither in the drafter pack nor in the target graph)")
        self.kind = "argmax"
        if "candidate_selector.hidden_projection.weight" in raw:
            cs = "candidate_selector."
            self.kind = "selector"
            self.sel_k = int((cfg.get("dflash_config") or {}).get("selector_top_k", 16))
            self.sel_hp = raw[cs + "hidden_projection.weight"]
            self.sel_pred = f32(raw.get(cs + "predecessor_codebook.weight", raw.get(cs + "predecessor_codebook")))
            self.sel_succ = f32(raw.get(cs + "successor_codebook.weight", raw.get(cs + "successor_codebook")))
        elif "markov_head.markov_w1.weight" in raw:
            mt = cfg.get("markov_head_type", "vanilla")
            if mt != "vanilla":
                raise ValueError(f"block drafter: markov_head_type {mt} not supported")
            self.kind = "markov"
            self.mk_w1, self.mk_w2 = f32(raw["markov_head.markov_w1.weight"]), f32(raw["markov_head.markov_w2.weight"])
        return nl

    def _hold_stored(self, o) -> None:
        """every stored matrix of the head as the backend serves it (after the joins, which read the stored bytes)"""
        def held(w):
            return [held(m) for m in w] if isinstance(w, list) else o.stored_weight(w, self.dt) if isinstance(w, Tensor) else w
        for ly in self.layers:
            ly.wq, ly.wo, ly.wgu, ly.wd = (held(w) for w in (ly.wq, ly.wo, ly.wgu, ly.wd))
            ly.conv = ly.conv and tuple(held(w) if isinstance(w, Tensor) else w for w in ly.conv)
        for name in ("w_ctx", "fc", "head_w", "sel_hp"):
            if hasattr(self, name):
                setattr(self, name, held(getattr(self, name)))

    def _finish_init_log(self, ddir: str, nl: int, d: dict, log) -> None:
        self.tap_window = max((ly.R for ly in self.layers), default=self.cap)
        log(f"block drafter {os.path.basename(ddir.rstrip('/'))}: {self.fmt} {nl} layers D {self.D} heads {self.NH}/{self.NKV}x{self.HD}, block {self.block} "
            f"(max draft {self.max_draft}, sample_from_anchor={self.sfa}), head {self.kind}, causal {[int(c) for c in d['causal']]}, taps {self.taps}, "
            f"embed {'own' if self.embed_w is not None else 'target'} lm_head {'own' if self.head_w is not None else 'target'}, {self.OPS}")

    # ---- ring state ----
    def _empty_kv(self, R: int):
        return get_ops(self.OPS).zeros((self.NKV, R, self.HD), self.dt, self.dev)

    def _empty_pos(self, R: int):
        return get_ops(self.OPS).zeros((R,), "float32", self.dev) + EMPTY

    def _drop_from(self, p, c: int):
        return get_ops(self.OPS).drop_from(p, c, EMPTY)

    def _feed_step(self, taps, p0: int, ring):
        o = get_ops(self.OPS)
        n = int(taps.shape[0])
        fn = self.compiled(("feed", n), self._feed_fn) if self.compile_on and n <= 16 else self._feed_fn
        with o.nograd():
            if n <= self.FEED_ROWS <= min(ly.R for ly in self.layers) and not self.compile_on and self._graph_ok():
                self._replay_feed(taps, p0, ring)
                return ring
            return fn(o.to(taps, self.dev), self._at(p0), *ring)

    def feed_together(self, sts, pieces) -> list:
        """the new context rows of several sessions (pieces[i]: tap tensors [T, n_taps * D], at its context's end) through the head in one pass, the
        context weights read once, then each into its own rings -> the indices of the sessions fed (the others go one by one, observe)"""
        o = get_ops(self.OPS)
        if self._behind is not None or self.ctx_window or not o.draft_launches():
            return []
        if self._tap_sig is None and pieces and pieces[0]:
            self._tap_sig = (int(pieces[0][0].shape[1]), o.dtype_of(pieces[0][0]))
        rows = [sum(int(t.shape[0]) for t in p) for p in pieces]
        ring = min(ly.R for ly in self.layers)
        most, joint = min(self.FEED_ROWS, ring), min(self.FEED_JOINT_ROWS, ring)
        groups, n = {}, {}                                            # one pass per tap dtype and per `joint` rows
        for i, p in enumerate(pieces):
            if 0 < rows[i] <= most:
                dt = o.dtype_of(p[0])
                if n.get(dt, joint) + rows[i] > joint:
                    groups.setdefault(dt, []).append([])
                    n[dt] = 0
                groups[dt][-1].append(i)
                n[dt] += rows[i]
        return [i for chunks in groups.values() for c in chunks if len(c) > 1 and self._feed_joint([sts[i] for i in c], [pieces[i] for i in c]) for i in c]

    def _feed_joint(self, sts, pieces) -> bool:
        o = get_ops(self.OPS)
        T = [sum(int(t.shape[0]) for t in p) for p in pieces]
        with o.nograd():
            taps = o.concat([o.to(t, self.dev) for p in pieces for t in p], 0)
            pos = o.as_long([int(st.n_ctx) + j for st, t in zip(sts, T) for j in range(t)], self.dev)
            who = o.as_long([s for s, t in enumerate(T) for _ in range(t)], self.dev)
            for i, k, v, _ in HO.context_rows(o, self, taps, pos):
                if not o.draft_ring_write(o.permute(k, 1, 0, 2), o.permute(v, 1, 0, 2), pos, who, [(st.k[i], st.v[i], st.p[i]) for st in sts]):
                    return False
        for st, t in zip(sts, T):
            st.n_ctx = int(st.n_ctx) + t
        return True

    def _sync(self, arrays) -> None:
        get_ops(self.OPS).eval(*arrays)

    # ---- kernels (the OpTable's, over this head's weights) ----
    def _mm(self, x, w):
        o = get_ops(self.OPS)
        return o.packed_linear(x, w, self) if _packed(w) else o.linear(o.cast_like(x, w) if o.DRAFT_F32 else x, w)

    def _f32(self, x):
        """rows, norms and codebooks in the dtype this table's drafters compute in: fp32, or the pack's own"""
        o = get_ops(self.OPS)
        return o.cast(x, "float32") if o.DRAFT_F32 else x

    def _proj(self, x, w):
        o = get_ops(self.OPS)
        return self._f32(self._mm(x, w) if not isinstance(w, list) else self._mm(x, w[0]) if len(w) == 1 else o.concat([self._mm(x, m) for m in w], -1))

    def _halves(self, x, w):
        """the two factors of a GLU: the products of a pair of matrices, or the halves of one product"""
        if isinstance(w, list) and len(w) == 2:
            return [self._f32(self._mm(x, m)) for m in w]
        y = self._proj(x, w)
        return y[:, :y.shape[1] // 2], y[:, y.shape[1] // 2:]

    def _ctx(self, taps, w):
        return self._mm(taps if _packed(w) else get_ops(self.OPS).cast(taps, self.dt), w)

    def _embed(self, ids):
        o = get_ops(self.OPS)
        if self.embed_w is not None:
            e = self.embed_w[ids]
        else:
            e = o.cast(self._node(self.n_embed, ids, embed_norm=False).reshape(-1, self.D), self.dt)
        return self._f32(e * self.in_scale if self.in_scale != 1.0 else e)

    def _logits(self, h):
        o = get_ops(self.OPS)
        if self.head_w is not None:
            lg = o.cast(self._mm(h, self.head_w), "float32")
        else:
            lg = o.cast(self._node(self.n_head, h, softcap=0.0, mult=1.0)[..., :self.vocab], "float32")
        return lg * self.out_mult if self.out_mult != 1.0 else lg

    def _norm(self, x, w):
        o = get_ops(self.OPS)
        return (o.rms32 if o.DRAFT_F32 else o.rmsnorm)(x, w, self.eps)

    def _glu(self, g, u):
        return get_ops(self.OPS).draft_glu(g, u)

    def _topk(self, x, k):
        return get_ops(self.OPS).top_any(x, k)

    def _attend(self, q, k, v, ck, cv, ok):
        """q / k / v [heads, B, HD] of one session against its ring [NKV, R, HD] + the block, boolean mask [B, R + B] -> [B, NH * HD]"""
        return get_ops(self.OPS).draft_attend(q, k, v, ck, cv, ok)

    def _ring_write(self, buf, slots, rows, axis: int):
        return get_ops(self.OPS).ring_write(buf, slots, rows, axis)

    def _block_ids(self, anchors, block=None):
        o, N = get_ops(self.OPS), len(anchors)
        first = (anchors if o.is_tensor(anchors) else o.as_long([int(a) for a in anchors], self.dev)).reshape(N, 1)
        return o.concat([first, o.zeros((N, (block or self.block) - 1), first.dtype, self.dev) + self.mask_id], 1).reshape(-1)

    # ---- per-session state ----
    def new_state(self):
        st = SimpleNamespace(n_ctx=0, k=[], v=[], p=[])
        for ly in self.layers:
            st.k.append(self._empty_kv(ly.R))
            st.v.append(self._empty_kv(ly.R))
            st.p.append(self._empty_pos(ly.R))
        return st

    def truncate(self, st, c: int) -> None:
        """drop the context of positions >= c"""
        self._many = None
        st.p = [self._drop_from(p, c) for p in st.p]
        st.n_ctx = c

    def clear(self, st) -> None:
        self.truncate(st, 0)

    def dump_ctx(self, st, n: int) -> dict:
        """slot = position % R: a layer not wrapped holds the positions below n in its first n slots, a wrapped ring goes whole"""
        rows = [min(int(n), ly.R) for ly in self.layers]
        o = get_ops(self.OPS)                                          # own copies: truncate and the next feed write the store in place
        return {nm: [o.own_copy(a[:, :m] if a.ndim > 1 else a[:m]) for a, m in zip(getattr(st, nm), rows)] for nm in ("k", "v", "p")}

    def load_ctx(self, st, tree) -> None:
        o = get_ops(self.OPS)
        self.truncate(st, 0)
        for i, (k, v, p) in enumerate(zip(tree["k"], tree["v"], tree["p"])):
            at = o.arange(0, int(p.shape[0]), self.dev)
            st.k[i] = o.ring_write(st.k[i], at, o.to(k, self.dev), 1)
            st.v[i] = o.ring_write(st.v[i], at, o.to(v, self.dev), 1)
            st.p[i] = o.ring_write(st.p[i], at, o.to(p, self.dev), 0)

    # ---- context feed ----
    def _feed_fn(self, taps, p0, *ring):
        """taps [T, n_taps * D] at positions p0 .. p0 + T - 1 (p0 of one axis: a position per row) -> every layer's K / V rows written in its ring (slot = pos % R);
        ring = (k0, v0, p0, k1, ...)"""
        o = get_ops(self.OPS)
        pos = p0 if getattr(p0, "ndim", 0) else o.arange_like(int(taps.shape[0]), taps) + p0
        out = []
        for i, k, v, lo in HO.context_rows(o, self, taps, p0):
            ck, cv, cp = ring[3 * i:3 * i + 3]
            ps = pos[lo:]
            slots = ps % self.layers[i].R
            out += [self._ring_write(ck, slots, k, 1), self._ring_write(cv, slots, v, 1), self._ring_write(cp, slots, o.cast(ps, "float32"), 0)]
        return tuple(out)

    def observe(self, st, taps, pos0: int | None = None) -> None:
        T = int(taps.shape[0])
        if T <= 0:
            return
        self._tap_sig = self._tap_sig or (int(taps.shape[1]), get_ops(self.OPS).dtype_of(taps))
        p0 = self.feed_start(st, pos0)
        if self.ctx_window and p0 > int(st.n_ctx):
            self.clear(st)                                             # rows before a gap are not this context
        if self._behind is not None and self._behind.feed(st, p0, T):
            st.n_ctx = p0 + T                                          # these rows are on their way, the draft after them too
            return
        ring = tuple(x for i in range(len(self.layers)) for x in (st.k[i], st.v[i], st.p[i]))
        for a, b in HO.feed_chunks(T):
            ring = self._feed_step(taps[a:b], p0 + a, ring)
            if T > HO.FEED_CHUNK:
                self._sync(ring)
        st.k, st.v, st.p = list(ring[0::3]), list(ring[1::3]), list(ring[2::3])
        st.n_ctx = p0 + T

    # ---- one draft block ----
    def _pass_rows(self, N: int, steps) -> int:
        """rows of the block a joint pass of N sessions runs when it reads `steps` drafts each (None: all of them): half the trained block when
        that half still holds them. The joint pass is compute-bound, so its rows are its price; a lone session keeps the trained block. Drafts
        only: the target verifies each one (a causal block's drafts are the same either way, a bidirectional block's rows see fewer masks).
        KYOJIN_SPEC_BLOCK_CUT=0: always the trained block"""
        half = self.block // 2
        cut = N > 1 and steps is not None and steps <= half - (0 if self.sfa else 1) and settings.get("KYOJIN_SPEC_BLOCK_CUT")
        return half if cut else self.block

    def _block_many(self, anchors, poss, ring, take=None):
        """the block of N sessions in ONE pass (HO.block_forward): ring(n, i) = (k, v, pos) of session n, layer i
        -> (logits [N, rows, V], final hidden rows [N, rows, D]); take: the head reads that many rows of each block only"""
        o, B = get_ops(self.OPS), self._pass_rows(len(anchors), take)
        with o.nograd():
            return HO.block_forward(o, self, self._embed(self._block_ids(anchors, B)), poss, len(anchors), ring, take, B)

    def block_logits_many(self, sts, anchors, poss):
        return self._block_many(*self._pass_args(anchors, poss), lambda n, i: (sts[n].k[i], sts[n].v[i], sts[n].p[i]))

    def _pass_args(self, anchors, poss) -> tuple:
        return get_ops(self.OPS).as_long([int(a) for a in anchors], self.dev), self._at([int(p) for p in poss])

    def _prop_many_fn(self, N, steps, top, anchors, a, *ring):
        """-> [2, N, steps] fp32: every slot's drafted tokens and their probabilities (ring = the N rings one after the other; steps None: all rows); a selector on a table
        that does not trace: [N, steps, K + K * K], its edges (HO.select_edges)"""
        L = len(self.layers)
        lg, rows = self._block_many(anchors, a, lambda n, i: ring[3 * (n * L + i):3 * (n * L + i) + 3], steps)
        return HO.block_pick(get_ops(self.OPS), self, lg, rows, anchors, steps, top)

    def _replay_many(self, tag, make, anchors, poss, store):
        """N sessions' draft pass make(anchors [N], positions [N]) as a captured graph over static [2, N] int64 input buffers."""
        self._behind = None                                            # the graphs share their memory: its output is gone
        self._ran = None
        o, N = get_ops(self.OPS), len(anchors)
        if self._folds(o, N):
            g, (at, _, pos) = self._folded(tag, store)
            pos.fill_(-1)                                              # these lanes' rows are in already: the pass takes none
        else:
            g, (at,) = self._captured(tag, lambda buf: make(buf[0], buf[1]), lambda: (o.zeros((2, N), "int64", self.dev),), store)
        at.copy_(o.as_long([[int(a) for a in anchors], [int(p) for p in poss]], None))
        return g.run()

    def _folds(self, o, N: int) -> bool:
        """the batched draft pass of N lanes can take a round's context rows in itself (draft_behind_many): then one captured graph a set of lanes
        does both, with rows or without"""
        return (N >= 2 and self._tap_sig is not None and not self.ctx_window and self._many_written and o.draft_launches()
                and N * (self.max_draft + 1) <= min(ly.R for ly in self.layers) and self._graph_ok())

    def _fold_rows(self, steps) -> int:
        """context rows a lane the folded pass takes in: a round keeps at most one row more than it verified drafts, and it verifies none the pass
        behind it was not shaped for (steps drafts a lane; None: the whole block). Fewer rows here are fewer context rows projected every round"""
        return min(self.max_draft, self.max_draft if steps is None else int(steps)) + 1

    def _folded(self, tag, ring):
        """-> (graph, (at [2, N], taps [N * F, width], pos [N * F])) of tag = ("many", N, top, steps): F = _fold_rows(steps) context rows a lane go
        into the rings (a row at pos < 0 is not written), then every lane drafts from at = [anchors, positions]"""
        o, (_, N, top, steps), (width, dtype) = get_ops(self.OPS), tag, self._tap_sig
        F = self._fold_rows(steps)

        def both(at, taps, pos):
            self._feed_many(N, F, taps, pos, *ring)
            return self._prop_many_fn(N, steps, top, at[0], at[1], *ring)

        def buffers():
            return (o.zeros((2, N), "int64", self.dev), *self._fold_inputs(N * F))

        return self._captured(("fold", *tag[1:], width, dtype), both, buffers, ring)

    def _fold_inputs(self, rows: int):
        """-> (taps [rows, width], pos [rows]): views of the pair every folded graph reads, filled just before a replay. A pair that has to grow
        takes the graphs over the old one with it, so that only one is ever held"""
        o, (width, dtype), have = get_ops(self.OPS), self._tap_sig, self._fold_in
        if have is None or int(have[0].shape[0]) < rows or (int(have[0].shape[1]), o.dtype_of(have[0])) != (width, dtype):
            if have is not None:
                o.sync_device()                                        # one of them may still be running
                for key in [k for k in self._g if isinstance(k[0], tuple) and k[0][0] == "fold"]:     # a lone draft's tag is a number
                    del self._g[key]
            self._fold_in = have = o.zeros((rows, width), dtype, self.dev), o.zeros((rows,), "int64", self.dev) - 1
        return have[0][:rows], have[1][:rows]

    def _pick(self, sts, anchors, poss, n: int):
        """the drafted tokens and probabilities of every slot, one host read. A traced table compiles the whole pass per slot count"""
        o, N = get_ops(self.OPS), len(sts)
        ring = tuple(x for st in sts for i in range(len(self.layers)) for x in (st.k[i], st.v[i], st.p[i]))
        steps = None if o.TRACES else n                                # one compiled pass per slot count, whatever the depth
        top = tree.tops(self) if N == 1 else 0         # a lone session's draft tree reads the runners-up of every position too
        if o.TRACES and self.kind == "selector" and any(getattr(p, "foresee", None) is not None for p in self.picks):
            top = top or 1                             # a ranked draft reads the whole table of every lane
        fn = functools.partial(self._prop_many_fn, N, steps, top)
        with o.nograd():
            if self.compile_on:
                try:
                    out = self.compiled(("prop", N, top) if top else ("prop", N), fn)(*self._pass_args(anchors, poss), *ring)
                    o.eval(out)
                    return self._keep_tops(out, top)
                except Exception:  # noqa: BLE001  (a target embedding / head that reads rows on the host cannot be traced: eager drafting)
                    self.compile_on = False
            if self._graph_ok():
                rows = None if N == 1 else min(n, self.block - (0 if self.sfa else 1))     # several slots: the head's rows are the drafts asked for
                step = functools.partial(self._prop_many_fn, N, rows, top)
                make = lambda t, p: step(t, p, *ring)
                if N == 1:
                    go = self.ahead if top else None
                    then = None if go is None else lambda out, root: go(*HO.tree_table(o, self, out, top), root, poss[0])
                    out = self._behind.draft(sts[0], top, anchors[0], poss[0], then) if self._behind is not None else None
                    if out is None:
                        out = self._seen(self._replay(top, make, anchors[0], poss[0], ring))
                    self._ran = (sts[0], top, make, ring) if self.BEHIND else None
                    self._many = None                          # lanes left: their stores are not kept for them
                else:
                    out = self._drafted_behind(sts, top, anchors, poss, rows)
                    if out is None:
                        out = self._replay_many(("many", N, top, rows), make, anchors, poss, ring)
                    self._many_shape = (top, rows)
                return self._keep_tops(out, top)
            return self._keep_tops(fn(*self._pass_args(anchors, poss), *ring), top)

    # ---- the batched round's draft behind its verify pass ----
    def draft_behind_many(self, sts, hn, starts, drafts, flat, targets, ks) -> None:
        """the feed and the draft of the next batched round, queued behind a verify pass whose tokens nobody has read. Lane j: state sts[j] (every
        queued row fed), drafts[j, :ks[j]] verified, its rows hn[starts[j]:], the model's token after each of them flat[targets[j]:]; drafts [N, W - 1]
        and flat are device int64. What the device keeps (the matching run + 1 rows, a chain) is what the round will keep; feed() and draft() of the
        returned record check it against the host's, so a row drawn again after the read only costs the draft"""
        o, N, shape = get_ops(self.OPS), len(sts), self._many_shape
        self._many = None
        if shape is None or not self._folds(o, N):
            return
        top, steps = shape
        F, W = self._fold_rows(steps), int(drafts.shape[1])                    # one captured pass per lane count, whatever the round's width
        if max(ks) >= F:                                                       # this round kept more drafts than the pass can take in
            return
        W = min(W, F - 1)                                                      # no lane has a draft past it
        drafts = drafts[:, :W]
        self._tap_sig = (int(hn.shape[1]), o.dtype_of(hn))                     # the verify pass's rows are the ones launched behind
        p0 = [int(st.n_ctx) for st in sts]
        with o.nograd():
            self._behind = self._ran = None                                     # the lone draft's graphs run again here
            dev = self.dev
            j, lane = o.arange(0, F, dev)[None, :], o.arange(0, N, dev)
            kt, p0t = o.send_long(ks, dev)[:, None], o.send_long(p0, dev)[:, None]
            tidx = o.send_long(targets, dev)[:, None] + o.minimum(j, kt)
            target = o.gather(o.to(flat, dev), tidx.reshape(-1)).reshape(N, F)
            padded = o.concat([o.to(drafts, dev), o.zeros((N, F - W), "int64", dev) - 1], 1)
            hit = (j < kt) & (padded == target)
            k = o.cumprod(o.cast(hit, "int64"), 1).sum(1) + 1
            last = o.minimum(j, k[:, None] - 1)
            ring = tuple(x for st in sts for i in range(len(self.layers)) for x in (st.k[i], st.v[i], st.p[i]))
            g, (at, rows, pos) = self._folded(("many", N, top, steps), ring)
            rows.copy_(o.gather(o.to(hn, dev), (o.send_long(starts, dev)[:, None] + last).reshape(-1)))
            pos.copy_((p0t + last).reshape(-1))                                 # rows past the kept ones repeat the last one at its position
            at.copy_(o.stack([o.gather(target.reshape(-1), lane * F + k - 1), p0t[:, 0] + k], 0))
            fed, started = get_runtime(self.OPS).read_later(k), get_runtime(self.OPS).read_later(at)
            out = o.own_copy(g.run())
        if self._many_written:
            self._many = DraftBehindMany(list(sts), p0, fed, started, out, 0 if self.kind == "selector" and (top or not o.TRACES) else 1, top, steps)

    def drop_passes(self) -> None:
        self._many = self._fold_in = None                       # the record holds its lanes' context stores
        super().drop_passes()

    def _feed_many(self, N: int, F: int, taps, pos, *ring) -> None:
        """F context rows of each of N sessions into their rings"""
        o, L = get_ops(self.OPS), len(self.layers)
        who = o.arange(0, N * F, self.dev) // F
        for i, k, v, _ in HO.context_rows(o, self, taps, pos):
            rings = [ring[3 * (n * L + i):3 * (n * L + i) + 3] for n in range(N)]
            if not o.draft_ring_write(o.permute(k, 1, 0, 2), o.permute(v, 1, 0, 2), pos, who, rings):
                self._many_written = False

    def fed_behind(self, st, T: int) -> bool:
        """the T rows queued for `st` went in behind the verify pass"""
        return self._many is not None and self._many.feed(st, T)

    def _drafted_behind(self, sts, top: int, anchors, poss, rows: int):
        """the drafts launched behind the last verify pass, when they are the ones this pass would make -> its output, else None"""
        held, self._many = self._many, None
        who = None if held is None else held.draft(sts, top, anchors, poss, rows)
        if who is None:
            return None
        o, out, axis = get_ops(self.OPS), held.out, held.axis
        if who != list(range(int(out.shape[axis]))):
            out = o.gather(out, o.send_long(who, o.device_of(out)), axis)
        return out[:, :rows] if axis == 0 else out[:, :, :rows]

    def _seen(self, out, start=0, reach: int = 0):
        if self.foresee is None or self.kind != "selector" or len(out.shape) != 3 or out.shape[-1] != self.sel_k * (self.sel_k + 1):
            return out
        return self.foresee(out[0], self.sel_k, self.trust.ab, start, reach)[None]

    def _keep_tops(self, out, top: int):
        """the pass's one host read -> tokens and probabilities [2][N][steps]; every session's candidates wait in `tops` for the round's tree"""
        if self.kind == "selector" and (top or not get_ops(self.OPS).TRACES):
            tables, shown = zip(*self._read_ranked(out, self.picks, self.sel_k))
            self._shown = list(shown)
            self.tops = [tree.Lattice(*HO.edges_of(t)) for t in tables] if top else None
            return HO.chains(np.stack(tables))
        rows = out.tolist()
        self.tops = [tree.levels_of([r[n] for r in rows[2:]]) for n in range(len(rows[0]))] if len(rows) > 2 else None
        return rows[:2]

    def block_logits(self, st, anchor: int, a: int):
        """one session's block -> (logits [n, V], final hidden rows [n, D]) of the drafted rows"""
        lg, rows = self.block_logits_many([st], [anchor], [a])
        return lg[0], rows[0]

    def draft_conf_many(self, sts, anchors, poss, depth: int):
        """draft_conf of N sessions (every one in step: poss[n] == sts[n].n_ctx) in ONE block pass and ONE host read
        -> (tokens [N][n], probabilities [N][n]), n = min(depth, max_draft)"""
        (n, none), N = HO.gate(depth, self.max_draft, N=len(sts)), len(sts)
        if not n:
            return none
        return HO.unpack_many(self._pick(sts, anchors, poss, n), n)

    def draft_conf(self, st, anchor: int, pos: int, depth: int):
        """-> (up to depth drafted tokens, their probabilities); one host read. The block is always the
        trained one (block_size rows; the drafts are its prefix): rows of a bidirectional block attend to each other"""
        n, none = HO.gate(depth, self.max_draft, pos, st.n_ctx)
        if not n:
            return none
        return HO.unpack_rows([r[0] for r in self._pick([st], [anchor], [pos], n)], n)
