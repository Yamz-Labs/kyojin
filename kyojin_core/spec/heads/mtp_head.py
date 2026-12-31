# SPDX-License-Identifier: MIT
"""THE MTP draft head: the MTP layer graph of the model (graph/builders register_mtp / MTP_LAYERS) on the backend's own blocks, every backend.

    x = input projection of (tok, h)  ->  layer graph  ->  y  [-> head graph]  ->  vocab head drafts the next token

The graph's config["mtp_input"] names the input: {embed, enorm, hnorm, fc, head, eps, weight_offset, tap, vocab[, hc, fc_hidden, head_graph]},
or GGUF `blk.{n}.nextn.*` (mtp_layer_head). `shift` is the pairing: 1 = (tok_{j+1}, h_j) at position j, 0 = (tok_j, h_{j-1}) with the null pair
h_{-1} = 0 at position 0 (llama.cpp draft_mtp).

Two ways to hold the KV, one set of weights, input, head graph and logits:
  * PackMTPHead(be, W, cfg, kind): the pack's head, its KV preallocated and position-indexed in the head (forward / ensure / set_n). Only verified pairs
    are committed (chain rows past the committed length are scratch). `group` = the sessions of one batched draft: session-major blocks of rows
    through graph/batch.run_batch, each member on its own state.
  * MTPHead(g, be, W, io): a trunk's MTP layer, one Executor (KV) per session (new_executor / rows). Optional backend hooks
    (absent = plain weights, eager): draft_new_state, draft_layer_weights(g, W, extra), draft_head_q8(weight, vocab, bits), draft_head_logits(x,
    qhead), draft_settle(states), draft_run_lanes(exs, toks, positions, x, out).
Both answer one call, lanes(group, tok, h, pos, rows): the drafting rows' logits of one session or of N.

Drafts only propose: the engine verifies every token (argmax, or exact rejection sampling at temperature > 0)."""
from __future__ import annotations

import functools
import os
import sys
from math import prod
from types import SimpleNamespace

import numpy as np

from kyojin_core.backends import caps
from kyojin_core.engine.graph_decode_ops import record_fallback
from kyojin_core.engine.state_iface import DraftHeadIface
from kyojin_core.graph.batch import run_batch
from kyojin_core.graph.exec import Executor, run_node, state_prefix
from kyojin_core.graph.head_screen import GROUP
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.mla_ops import regrown, round_up
from kyojin_core.graph.spec import GraphError
from kyojin_core.spec import head_ops as HO
from kyojin_core.spec.heads.draft_vocab import DEFAULT_N, cut_rows, draft_head
from kyojin_core.spec.heads.mtp_meta import nextn_layer, nextn_names
from kyojin_core.spec.state_iface import KpoolStatic, QsaStatic, head_pick, reset_states


EH_SIDECAR = "mtp_eh_proj.st"                                             # a pack's unquantized copy of the head's input projection
_SIDECAR_SAID: set = set()                                                # files already logged: a head is built per session on some paths
COPY_SPARE = 1 << 30                                                      # free bytes left beside the drafts' 4-bit head copy
POOLS = {"kpool": KpoolStatic(), "qsa": QsaStatic()}                      # state slot -> its kind (pooled rows, open group's buffers, records)
INDEXERS = {slot: (k.POOL, tuple(k.REC.values())) for slot, k in POOLS.items()}
REC_ROWS = 8                                                              # rows of a verify pass the records can rewind


def reserve_pool(st: dict, kind, cap: int, ratio: int, d: int, need: int, dev) -> None:
    """a pooled-index slot sized for `cap` positions (one row per `ratio`): the pool and its position ids, the open group's buffers, their rewind
    records and the copies a captured chain puts back"""
    o = get_ops("torch")
    st["max_ctx"] = max(int(st.get("max_ctx") or 0), cap)
    rows, old = max(256, cap // ratio + 8), st.get(kind.POOL)
    if old is None:
        st["n"] = 0
        st.update({b: o.zeros((ratio, d), "float32", dev) for b in kind.REC.values()})
    if old is None or old.shape[0] < rows:
        pool = o.zeros((rows, d), "float32", dev) if old is None else regrown(o, old, rows, old.shape[0])
        st.update({kind.IDS: kind.IDS_OF(o.arange(0, rows, dev), ratio), kind.POOL: pool})       # both or none
    for rec, b in kind.REC.items():
        if rec not in st or st[rec].shape[0] < REC_ROWS:
            st[rec] = st[b].new_zeros((REC_ROWS, *st[b].shape))
        if "_save_" + b not in st:
            st["_save_" + b] = st[b].new_zeros(st[b].shape)
    o.set_index_window(st, need)


def _layer_config(kind: str, cfg: dict) -> dict:
    """the flat config the MTP builder of `kind` reads, with the defaults a pack may leave out"""
    c = {k: v for k, v in cfg.items() if k != "text_config"}
    c.update(cfg.get("text_config", {}))
    if kind == "gqa":
        c.setdefault("attn_output_gate", True)
    elif kind == "hc_qsa_moe":
        c.setdefault("num_hidden_layers", 0)                                    # the MTP layer is not one of the trunk's
        if (c.get("mtp") or {}).get("rope_theta"):
            c["rope_theta"] = c["mtp"]["rope_theta"]
    else:
        c.setdefault("index_kpool", 4)
        c.setdefault("index_topk", 2048)
    return c


class Names:
    """`name in tensors` for the builders' optional weights, answered by the weight source"""
    def __init__(self, W):
        self.W = W

    def __contains__(self, name):
        return self.W(name) is not None


TRACED_ROWS = 16                                                                # a wider pass (a prompt chunk) would trace every new length
INPUTS = ("embed", "enorm", "hnorm", "fc", "fc_hidden", "head")           # the weights of a head outside its layer graph (mtp_input); fc_hidden: hc streams only


def missing_weights(g, io: dict, has) -> list:
    """names an MTP layer graph, its input / vocab head and its head graph cannot run without and has(name) denies (need: norms
    the block catalog calls optional, which this layer was trained with)"""
    hg = io.get("head_graph")
    need = [io[k] for k in INPUTS if k in io] + list(io.get("need", ())) + sorted(g.weight_names()) + (sorted(hg.weight_names()) if hg is not None else [])
    return [n for n in need if not has(n)]


def registered_mtp(cfg: dict, W):
    """the MTP layer graph registered for this trunk config when it describes its input (mtp_input), else None"""
    from kyojin_core.graph.builders import build_mtp
    from kyojin_core.spec import drafter_error
    try:
        g = build_mtp(cfg, W.names() if hasattr(W, "names") else None)
    except ValueError as exc:
        if "multi-layer MTP" in str(exc):
            drafter_error.record("mtp_head.registered_mtp", exc)
        return None
    except Exception:  # noqa: BLE001  (a config the MTP builder cannot read = no head)
        return None
    return g if g is not None and isinstance(g.config.get("mtp_input"), dict) else None


def holds(W):
    """has(name) of a weight source: its own name table (nothing is loaded), else the weight itself"""
    return W.__contains__ if hasattr(type(W), "__contains__") else Names(W).__contains__


def mtp_graph(cfg: dict, W):
    """registered_mtp when the pack has its weights, else None"""
    g = registered_mtp(cfg, W)
    return None if g is None or missing_weights(g, g.config["mtp_input"], holds(W)) else g


def mtp_weight_offset(cfg: dict, W) -> float:
    """the MTP head's RMSNorm weight offset: mtp_input.weight_offset of the trunk's registered MTP layer graph, 0.0 when it registers none.
    Passed explicitly so the head computes the same norms on the generic backend as on a kernel row (whose norm_bias is the same offset)."""
    g = registered_mtp(cfg, W)
    return 0.0 if g is None else float(g.config["mtp_input"].get("weight_offset", 0.0) or 0.0)


def mtp_layer_head(kind: str, cfg: dict, be, W, new_state=None, dirs=()) -> "MTPHead | None":
    """the head of a trunk's own MTP layer on the arrays of `kind`, or None when the pack carries none (or not all of it):
      * a registered MTP layer graph that describes its input (mtp_input): pairs (tok_{j+1}, h_j), dense linears and vocab head 4-bit g64 where the
        backend quantizes a draft (V1 load_mtp(quant_bits=4));
      * a GGUF `blk.{n}.nextn` layer: pairs (tok_j, h_{j-1}), no confidence (the per-request RateDepth gate of spec/adapt picks the depth with the
        best measured tokens per round cost). KeyError: its tensors are there, but no graph is registered for the trunk or a shared weight is missing"""
    g = mtp_graph(cfg, W)
    if g is not None:
        mi = g.config["mtp_input"]
        head = MTPHead(g, be, W, dict(mi, quant_layer=True), new_state, head_bits=4, ops=kind, dirs=dirs)
        head.shift, head.depth = 1, int(mi.get("depth") or 3)
        return head
    from kyojin_core.graph.builders import build_mtp
    n = nextn_layer(cfg, holds(W))
    if n is None:
        return None
    g = build_mtp(cfg, Names(W))
    if g is None:
        raise KeyError(f"mtp_layer_head: blk.{n}.nextn is in the pack, but the trunk registers no MTP layer graph")
    nn = nextn_names(n)
    io = {"embed": "token_embd.weight", "head": "output.weight", "enorm": nn["enorm"], "hnorm": nn["hnorm"], "fc": nn["eh_proj"], "tap": "hidden",
          "eps": cfg["attention.layer_norm_rms_epsilon"], "D": cfg["embedding_length"], "vocab": cfg["vocab_size"]}
    miss = [io[k] for k in ("embed", "head") if W(io[k]) is None]
    if miss:
        raise KeyError(f"mtp_layer_head: missing {miss}")
    head = MTPHead(g, be, W, io, new_state, ops=kind, dirs=dirs)
    head.shift, head.layer_idx, head.use_depth_gate = 0, n, True
    return head


def draft_copy(be, weight, vocab: int, bits: int):
    """the copy of a vocab head the drafts read (the verify rows decide every token): its signs and the few rows they leave where that is measured
    faster (graph/draft_screen), else `bits` a weight; None where the backend has neither for this head"""
    signs, packed = getattr(be, "draft_head_signs", None), getattr(be, "draft_head_q8", None)
    q = signs(weight, vocab) if signs is not None else None
    return packed(weight, vocab, bits=bits) if q is None and packed is not None else q


def packed_copy(be, weight, vocab: int):
    """a 4-bit copy of a dense 16-bit vocab head for the drafts alone, 9/16 byte a weight; the verify pass reads the stored head, so no token changes.
    It is the copy of a trunk that screens its head (graph/head_screen): no memory there. None: another format, a small vocab, a CPU, or a card
    without room for it (the drafts keep the stored head: never the larger 8-bit copy)"""
    if getattr(weight, "fmt", None) in ("bf16", "f16") and callable(getattr(be, "Wraw", None)):
        weight = be.Wraw(weight)                                              # a stored handle: the device matrix the trunk reads
    dev = getattr(weight, "device", None)
    if getattr(be, "draft_head_q8", None) is None or len(getattr(weight, "shape", ())) != 2 or not caps.on_accel(dev) or int(vocab) < DEFAULT_N \
            or weight.shape[1] % GROUP:
        return None
    if caps.alloc_free_bytes(dev) < 2 * int(vocab) * int(weight.shape[1]) + COPY_SPARE:
        return None
    q = draft_copy(be, weight, vocab, 4)
    return None if isinstance(q, tuple) else q


class MTPHead(DraftHeadIface):
    """the layer graph of a trunk with its input and vocab head (one per engine; a drafter holds the per-session Executor)"""
    OPS = "torch"
    off = 0.0
    hc = 0
    qhead = None
    _hw = None                                                                  # hc streams: cached (hnorm + offset) on device
    _bound: dict = {}                                                           # name -> weight of the nodes this head runs itself
    _head_nodes: list = []                                                      # the nodes of a head graph mixing the hc streams
    _head_out = ""
    compiled = True                                                             # arrays that trace: the parts of a step without state run as compiled functions

    def __init__(self, g, be, W, io: dict, new_state=None, head_bits: int = 8, ops: str = "mlx", dirs=()):
        """the head of a trunk's MTP layer graph `g` (one per engine; a drafter holds the per-session Executor). dirs: the pack's folders"""
        self.g, self.be, self.W, self.OPS = g, be, W, ops
        self._fns, self._eager = {}, set()                                      # _traced: the compiled functions, the names that stay eager
        for nm in sorted(g.weight_names(optional=True)):
            W(nm)                                                               # bound before W.release_source()
        self.out = g.outputs[0]
        quant = getattr(be, "draft_layer_weights", None) if io.get("quant_layer") else None
        self.Wx, self.quantized = quant(g, W, extra=tuple(io[k] for k in ("fc", "fc_hidden") if k in io)) if quant else (W, {})
        self._bind(io, self.Wx)
        self._eh_sidecar(dirs, W, io.get("fc"))
        self.tap, self.dim = io.get("tap", "hn"), int(io.get("D") or 0)
        self.qhead = draft_copy(be, self.w["head"], self.vocab, head_bits) if head_bits else None
        cut, n = getattr(be, "draft_head_rows", None), cut_rows(self.vocab)
        if self.qhead is not None and cut is not None and n:
            self.qhead, self.dvocab = cut(self.qhead, n), n
        self.new_state = getattr(be, "draft_new_state", None) or new_state       # a backend with its own draft states allocates them

    def _eh_sidecar(self, dirs, W, name) -> None:
        """a pack shipping mtp_eh_proj.st: the unquantized [D, 2D] projection replaces the pack's one (the target's tokens do not change, every
        draft is verified). Logged once per file; a file that does not fit this head is named and left out."""
        o = get_ops(self.OPS)
        enorm = self.w.get("enorm")
        path = eh_sidecar_path(dirs, W, name) if name and o.is_tensor(enorm) else None
        if path is None:
            return
        t = load_eh_sidecar(path, o, o.device_of(enorm))
        cols = int(enorm.shape[-1]) + int(self.w["hnorm"].shape[-1])
        fits = "fc_hidden" not in self.w and len(t.shape) == 2 and int(t.shape[1]) == cols          # hc streams split the matrix in two
        if fits:
            self.w["fc"] = t
        if path not in _SIDECAR_SAID:
            _SIDECAR_SAID.add(path)
            shape = "x".join(str(int(n)) for n in t.shape)
            print(f"[kyojin] spec: MTP projection loaded from {EH_SIDECAR} ({shape} fp16)" if fits else
                  f"[kyojin] spec: {EH_SIDECAR} ({shape}) does not fit this MTP head; the pack's own projection is used", file=sys.stderr, flush=True)

    def _bind(self, io: dict, get) -> None:
        """the input, vocab head and head graph an mtp_input describes, their weights through get(name)"""
        self.hc = int(io.get("hc") or 0)                                        # > 0: the layer runs over hc streams
        self.w = {k: get(io[k]) for k in INPUTS if k in io}
        hg = io.get("head_graph")
        if hg is not None:
            self._head_nodes, self._head_out = list(hg.nodes), hg.outputs[0]
            self._bound = {w: get(w) for n in hg.nodes for w in n.weights.values()}
        self.eps, self.off, self.vocab = float(io["eps"]), float(io.get("weight_offset", 0.0)), int(io["vocab"])
        self.dhead, self.dvocab = self.w["head"], self.vocab

    _ran = None                                                                 # the drafter whose captured chain drafted this round (GraphSpec.solo_verifier asks)

    def draft_behind(self, shape, target, taps, p0: int) -> None:
        """the next round's first draft, queued behind the verify pass that decides where it starts (paired_mtp.ConfMtpDrafter.draft_behind)"""
        dr, self._ran = self._ran, None
        dr.draft_behind(shape, target, taps, p0)

    # -- one Executor (KV) per session ---------------------------------------------------------------------------------
    def new_executor(self) -> Executor:
        ex = Executor(self.g, self.be, self.Wx, self.new_state)
        ex.seg_compile = self.compiled and get_ops(self.OPS).TRACES
        return ex

    def _traced(self, fn, *args):
        """fn(*args), a pure function of a few rows and this head's weights: compiled once where arrays trace (a draft step is mostly small launches and their
        host build). A function that cannot be traced (a weight whose rows the host reads) stays eager"""
        o, name = get_ops(self.OPS), fn.__name__
        if not (self.compiled and o.TRACES) or name in self._eager or self.hc or int(args[-1].shape[0]) > TRACED_ROWS or not all(o.is_tensor(a) for a in args):
            return fn(*args)
        f = self._fns.get(name)
        if f is None:
            f = self._fns[name] = o.compile(fn)
        try:
            return f(*args)
        except Exception as e:                                                  # noqa: BLE001  (counted; the eager call raises again if the trace was not the cause)
            record_fallback("MTPHead." + name, e)
            self._eager.add(name)
            return fn(*args)

    def rows(self, ex: Executor, toks, h, pos0: int, fill: bool = False):
        """y [T, D] of the layer for pairs (toks[i], h[i]) at positions pos0 + i (commits them to ex's KV); fill: the hidden output is dropped,
        only the layer's state writes run"""
        o, pos = get_ops(self.OPS), range(pos0, pos0 + len(toks))
        if not fill:
            return self.rows_lanes([ex], toks, h, pos)
        ex.run(x=self.project(o.as_index_tensor(toks, h), h), pos=o.positions(pos, h), _fill=True)

    def rows_lanes(self, group, toks, h, pos):
        """y [N * R, D] of N sessions' rows (session-major blocks of R), each session on its own KV; toks / pos: device tensors or host ints.
        The projection and the row-wise blocks run ONCE over all rows"""
        t = get_ops(self.OPS).as_index_tensor(toks, h)
        return self._layer(group, t, self._traced(self.project, t, h), pos)

    def _layer(self, group, toks, x, pos):
        """the layer graph over the projected rows x, every session on its own Executor"""
        if len(group) == 1:
            return group[0].run(x=x, pos=get_ops(self.OPS).positions(pos, x))[self.out]
        lanes = getattr(self.be, "draft_run_lanes", None)                       # a lazy-array round has its own pass around the same walker
        if lanes is not None:
            return lanes(group, toks, pos, x, self.out)
        return run_batch(group, rows=int(x.shape[0]) // len(group), x=x, pos=get_ops(self.OPS).as_index_tensor(pos, x))[self.out]

    def lanes(self, group, toks, h, pos, rows=None):
        """rows of N sessions, each on its own KV (group: their Executors, their heads, or a head arena) -> (the fp32 vocab logits of the row each
        drafts from [N, V], those rows [N, D]). rows = their indices in the block; None: the last row of every session's block"""
        o = get_ops(self.OPS)
        y = self._drafting(self.rows_lanes(group, toks, h, pos), len(group), rows)
        return self._traced(self._logits32, y), y

    def _logits32(self, y):
        return get_ops(self.OPS).cast(self.logits(y), "float32")

    def _drafting(self, y, n: int, rows=None):
        o, R = get_ops(self.OPS), int(y.shape[0]) // n
        if rows is not None:
            return o.gather(y, o.as_index_tensor(rows, y), 0)
        return y if R == 1 else o.contiguous(y[R - 1::R])

    # -- forward -------------------------------------------------------------------------------------------------------
    def project(self, toks, h):
        """x = fc(cat[rms(embed(toks), enorm), rms(h, hnorm)]). Streams (hc > 0, h [T, hc, D]): en = rms(embed, enorm) shared by the streams,
        hn_s = rms(h_s, hnorm_s) per stream, x_s = fc(en) + fc_hidden(hn_s) (the fused eh_proj of cat[en, hn_s] split by columns)"""
        o, be, w, eps, off, hc = get_ops(self.OPS), self.be, self.w, self.eps, self.off, self.hc
        if not hc:
            return be.linear(HO.mtp_input(o, be, toks, h, w["embed"], w["enorm"], w["hnorm"], eps, off), weight=w["fc"])
        en = be.rmsnorm(be.embed(toks, norm_eps=0.0, table=w["embed"]), eps=eps, weight=w["enorm"], weight_offset=off)
        T, D = int(en.shape[0]), int(en.shape[-1])
        if prod(h.shape) != T * hc * D:
            raise ValueError(f"MTP tap shape {tuple(h.shape)} is not [T={T}, hc={hc}, D={D}]")
        hn, self._hw = o.hc_input_norm(h, T, hc, D, eps, w["hnorm"], self._hw, off, en)
        fh = be.linear(hn.reshape(T * hc, D), weight=w["fc_hidden"]).reshape(T, hc, D)
        fe = be.linear(en, weight=w["fc"])
        return o.cast(o.cast(fh, "float32") + o.cast(fe, "float32")[:, None, :], fe.dtype)

    def _run_nodes(self, nodes, vals: dict, state=None) -> dict:
        for n in nodes:
            run_node(self.be, n, vals, self._bound.get, state, strict_weights=False, set_cur=False)
        return vals

    def head_hidden(self, y):
        """the vocab head's input from a layer output (streams -> hc_final mix when the config carries a head graph)"""
        if not self._head_nodes:
            return y
        return self._run_nodes(self._head_nodes, {"x": y.reshape(int(y.shape[0]), self.hc, -1) if self.hc else y})[self._head_out]

    def logits(self, y):
        """head logits of the rows of y -> [rows, vocab]"""
        y = self.head_hidden(y)
        if self.qhead is not None:
            lg = self.be.draft_head_logits(y, self.qhead)
        else:
            with head_pick():
                lg = self.be.lm_head(y, vocab=self.dvocab, softcap=0.0, weight=self.dhead)
        return lg.reshape(-1, lg.shape[-1])[:, :self.dvocab]


class PackMTPHead(MTPHead):
    """the pack's MTP head: the same input, head graph and logits, the KV preallocated and position-indexed in the head itself"""
    mrope, kpool, idx_ratio = False, 0, 0                                       # what the layer graph of this kind does not have
    max_ctx = None                                                              # served context of the pool: bounds the KV's growth (`ctx` picks its format)

    def __init__(self, be, W, cfg, kind: str = "gqa", fp16_kv=None):
        from kyojin_core.graph.builders.hf_hybrid import MTP_LAYERS
        c = _layer_config(kind, cfg)
        self.cfg, self.kind = c, kind
        has = Names(W)
        if kind == "mla_moe" and not (int(c.get("index_n_heads", 0)) and int(c.get("index_head_dim", 0))):
            has = Names(lambda n: None if ".attn.indexer." in n else W(n))
        g = MTP_LAYERS[kind](c, has)
        io = g.config["mtp_input"]
        self.default_depth = int(io["depth"]) if io.get("depth") else None
        miss = missing_weights(g, io, has.__contains__)
        if miss:
            raise KeyError(f"MTP head ({kind}): missing weights {miss}")
        super().__init__(g, be, W, io, head_bits=0, ops="torch")
        self.qhead = packed_copy(be, self.w["head"], self.vocab)                # a dense 16-bit head: the drafts read a 4-bit copy
        self._bound = {**self._bound, **{w: W(w) for node in g.nodes for w in node.weights.values()}}
        self._bound_get = self._bound.get                                       # one getter object: run_batch keeps its plan per (graph, getter)
        self.streams, self.H = self.hc > 0, int(c["hidden_size"])               # hc-stream head: y is [T, hc, H], flattened outside
        self.D = self.H * (self.hc or 1)

        self._slot = {name: spec["kind"] for name, spec in g.states.items()}     # graph state name -> this head's slot (kv / kpool / qsa)
        self.state = {spec["kind"]: {"spec": {k: v for k, v in spec.items() if k != "form"}} for spec in g.states.values()}
        kv = self.state["kv"]["spec"]
        self.store = "latent" if "kv_lora" in kv else "streams" if self.streams else "keys"
        args = {k: v for node in g.nodes for k, v in node.params.items() if node.block.startswith("attn_")}
        self.nh = int(args["n_head"])
        self.nkv, self.hd = int(kv.get("n_kv", 0)), int(kv.get("head_dim", 0))
        self.kv_lora, self.rope_dim = int(kv.get("kv_lora", 0)), int(args.get("rope_dim", 0))
        idx = next((node for node in g.nodes if node.block.endswith("_indexer")), None)
        self.has_indexer = idx is not None
        self.idx_hd = int(idx.params["head_dim"]) if idx else 0
        self.idx_ratio = int(idx.params.get("compress_ratio", 4)) if idx else int(c.get("indexer_compress_ratio") or c.get("qsa_compress_ratio") or 4)
        self.kpool = int(idx.params.get("kpool", 0)) if idx else int(c.get("index_kpool", 0))

        self.dhead, self.dvocab = draft_head(self.w["head"], self.vocab)        # drafts on the first N rows (off: the full head)
        if self.qhead is not None and cut_rows(self.vocab):
            self.dvocab = cut_rows(self.vocab)
            self.qhead = be.draft_head_rows(self.qhead, self.dvocab)
        if kind == "gqa":                                                       # the offset the trunk registers, on the input norms and every norm of the layer
            self.off = mtp_weight_offset(cfg, W)
            for node in g.nodes:
                if "weight_offset" in node.params:
                    node.params["weight_offset"] = self.off
        self.ctx = None                                                         # served max ctx when known: head_kv_packed(dev, ctx) picks the format
        self.fp16_kv = None if fp16_kv is None else bool(fp16_kv)               # None = head_kv_packed(dev) at allocation
        from kyojin_core.graph.mrope import section as _mrope_section
        self.mrope = self.store == "keys" and _mrope_section(cfg) is not None
        self._rdelta, self._rdelta_val = None, 0                                # mrope packs: [1] long device buffer + host mirror, rope position = pos + delta

    # -- state ---------------------------------------------------------------------------------------------------------
    def set_rope_delta(self, delta: int):
        """the session's mrope decode delta (vision.base positions()): the head ropes at pos + delta, its KV stays indexed by pos.
        Writes the persistent buffer in place, so captured propose graphs see it; 0 = text (bitwise the 1-D rope)."""
        if not self.mrope:
            return
        self._rdelta_val = int(delta)
        if self._rdelta is None:
            self._rdelta_pending = int(delta)                                   # before the lazy ensure() (a fresh server's first request)
            return
        self._rdelta.fill_(int(delta))

    def _indexed(self, kv) -> bool:
        """a position-indexed KV buffer (rewound by its length), not a cat store"""
        return "k" in kv if self.store == "latent" else is_static_kv(kv)

    def set_n(self, n):
        kv = self.state["kv"]
        if self._indexed(kv):                                                   # a cat store (CatKV) appends: an "n" there would make it look static
            kv["n"] = int(n)
        for slot, (buf, _) in INDEXERS.items():
            if buf in self.state.get(slot, ()):
                self.state[slot]["n"] = int(n)

    def reset(self):
        reset_states(self.state)                                                # buffers kept (captured graphs point at them), a cat store's rows dropped

    def ensure(self, need, dev):
        """size the head's state for `need` positions outside any capture (a block grows it lazily, a graph cannot)"""
        o, kv = get_ops("torch"), self.state["kv"]
        if self.mrope and self._rdelta is None:                                 # outside any capture: the captured propose graphs read this buffer
            self._rdelta = o.zeros(1, "int64", dev) + int(getattr(self, "_rdelta_pending", 0))
        if not caps.on_accel(dev):
            return
        if self.store == "keys":
            ok = getattr(self.be, "static_kv_ok", None)                         # the backend's attn_gqa keeps {kk, vv, n} for this layout
            if ok is None or not ok(self.nh, self.nkv, self.hd):
                return
        need = int(need)
        cap, latent = max(2048, round_up(need, 1024)), self.store == "latent"
        keys, axis = (("k",), 0) if latent else (("kk", "vv"), 1)
        if latent:
            kv["max_ctx"] = max(int(kv.get("max_ctx") or 0), cap)
        if keys[0] not in kv:
            from kyojin_core.kv import qc_static as QC
            fmt = QC.bits() if self.store == "keys" and self.kv_packed(dev) else None
            if fmt is not None and QC.supported(self.nkv, self.hd, dev):        # the same packed store as the trunk (KYOJIN_KV_BITS)
                QC.alloc(kv, cap, self.nkv, self.hd, *fmt, dev)
            else:
                shape, dt = ((cap, self.kv_lora + self.rope_dim), "bfloat16") if latent else ((self.nkv, cap, self.hd), "float16")
                kv.update({k: o.zeros(shape, dt, dev) for k in keys})
            kv["n"] = 0
        elif kv[keys[0]].shape[axis] < need:
            from kyojin_core.kv.live import ensure_rows, lane_cap
            held = kv[keys[0]].shape[axis]                                      # all of them: captured and arena rounds do not keep the host "n"
            ensure_rows(kv, keys, cap, held, axis=axis, cap_fn=lambda n, cur: n if latent else lane_cap(n, cur, self.max_ctx or self.ctx))
        for slot, ratio in (("kpool", self.kpool), ("qsa", self.idx_ratio)):
            if slot in self.state:
                reserve_pool(self.state[slot], POOLS[slot], cap, ratio, self.idx_hd, need, dev)
        if self.store == "streams" and (self._hw is None or not o.same_device(self._hw.device, dev)):
            self._hw = (o.to(o.cast(self.w["hnorm"], "float32"), dev) + 1.0).reshape(1, self.hc, self.H).contiguous()

    def kv_bytes_per_token(self) -> int:
        """bytes per position of this head's own KV, in the format ensure() allocates: the ctx fit and the batch admission count it per slot"""
        if self.store == "latent":
            return (self.kv_lora + self.rope_dim) * 2                           # bf16 latent + rope key
        if self.store == "keys":
            from kyojin_core.kv import qc_static as QC
            dev = getattr(self.be, "dev", None)
            fmt = QC.bits() if dev is not None and self.kv_packed(dev) else None
            if fmt is not None and QC.supported(self.nkv, self.hd, dev):
                return int(QC.kv_bytes_per_token(self.nkv, self.hd, *fmt))
        return 2 * self.nkv * self.hd * 2                                       # fp16 k + v

    def kv_rows(self) -> int:
        """positions the head's KV holds now (0 before the first ensure)"""
        key, dim = ("k", 0) if self.store == "latent" else ("kk", 1)
        t = self.state["kv"].get(key)
        return int(t.shape[dim]) if hasattr(t, "shape") else 0

    def kv_packed(self, dev) -> bool:
        """the head's own KV in the trunk's packed store? an explicit fp16_kv wins, else head_kv_packed(dev) (fp16 up to head_kv_fp16_max())"""
        if self.fp16_kv is not None:
            return not self.fp16_kv
        from kyojin_core.spec.heads.mtp_gqa import head_kv_packed
        return head_kv_packed(dev, self.ctx)

    def _lane(self):
        """this head as one session of graph/batch.run_batch"""
        return SimpleNamespace(g=self.g, be=self.be, w=self._bound_get, state={name: self.state[slot] for name, slot in self._slot.items()})

    def _layer(self, group, toks, x, pos, fill=False):
        """MTPHead._layer over the members' position-indexed KV: one session node by node, N sessions (or a head arena) through the batched walker"""
        o, be = get_ops(self.OPS), self.be
        pos, arena = o.positions(pos, x), group if getattr(group, "_is_head_arena", False) else None
        heads = [self] if arena is not None else group
        lanes, kw = [m._lane() for m in heads], {"x": x, "pos": pos}
        if self.mrope and (arena is not None or self._rdelta is not None):      # every session ropes at its own delta; image rows clamp at 0
            if arena is not None:
                R = int(pos.shape[0]) // len(arena)
                delta = arena.deltas(R)
            else:
                R = int(pos.shape[0]) // len(heads)
                delta = self._rdelta if len(heads) == 1 else o.concat([m._rdelta.expand(R) for m in heads], 0)
            kw["rope_pos"] = (pos + delta).clamp_min(0)
        if arena is not None and len(self._slot) != 1:
            raise GraphError(f"MTP head ({self.kind}): a head arena has no indexer state")
        prev_pos, be._cur_pos = getattr(be, "_cur_pos", None), pos
        try:
            if arena is None and len(lanes) == 1:
                if fill:                                        # rows filled alone: nothing behind the last state write is read
                    *nodes, last = state_prefix(self.g.nodes)
                    self._run_nodes(nodes, kw, lanes[0].state)
                    self.be.state_only = True                   # the last one writes its rows and computes no output
                    try:
                        self._run_nodes([last], kw, lanes[0].state)
                    finally:
                        self.be.state_only = False
                    return None
                y = self._run_nodes(self.g.nodes, kw, lanes[0].state)[self.out]
            else:
                y = run_batch(lanes, rows=int(pos.shape[0]) // len(lanes), arena=arena, **kw)[self.out]
        finally:
            be._cur_pos = prev_pos
        return y.reshape(int(toks.shape[0]), self.D) if self.streams else y

    def forward(self, tok, hidden, pos, head="last", group=None):
        """-> (logits of `head` rows ('last' = of every session's block / 'all'), y [T, D]). group = [PackMTPHead, ...] or a head arena.
        head None: only the rows' state writes are wanted, -> (None, None)"""
        group = [self] if group is None else group
        if head is None:
            t = get_ops(self.OPS).as_index_tensor(tok, hidden)
            self._layer(group, t, self._traced(self.project, t, hidden), pos, fill=True)
            return None, None
        y = self.rows_lanes(group, tok, hidden, pos)
        return self.logits(y if head == "all" else self._drafting(y, len(group))).float(), y


def eh_sidecar_path(dirs, W, name: str) -> str | None:
    """the pack's mtp_eh_proj.st: in one of `dirs`, else in the folder where the head's own projection `name` is stored (W(name), or the
    weight source behind it when the bound matrix no longer says where it came from)"""
    folders = [d if os.path.isdir(d) else os.path.dirname(d) for d in (str(d) for d in dirs if d)]
    ws = getattr(W, "ws", None)
    for t in (W(name), ws.get(name) if ws is not None and name in ws else None):
        parts = [t, *(getattr(t, "parts", None) or {}).values()]
        folders += [os.path.dirname(loc[0]) for loc in (getattr(p, "loc", None) for p in parts) if loc]
    return next((f for f in (os.path.join(d, EH_SIDECAR) for d in folders) if os.path.isfile(f)), None)


def load_eh_sidecar(path: str, o, dev):
    """the one eh_proj matrix of a sidecar file, fp16 on dev: read-only, shared by every head built from the file"""
    st = os.stat(path)
    return _read_eh_sidecar(os.path.realpath(path), (st.st_mtime_ns, st.st_size), o, dev)


@functools.lru_cache(maxsize=1)                                                 # the last file only: a head is built per session, a server serves one pack
def _read_eh_sidecar(path: str, _version, o, dev):
    from kyojin_core.weights import safetensors as S
    infos, _opened = S.open_set(path)
    ks = [k for k in infos if k.endswith("eh_proj.weight")]
    if len(ks) != 1 or infos[ks[0]].fmt not in ("bf16", "f16", "f32"):
        raise KeyError(f"{path}: expected one dense eh_proj.weight, got {[(k, infos[k].fmt) for k in ks]}")
    info = infos[ks[0]]
    raw = S.raw(info).tobytes()
    if info.fmt == "bf16":
        a = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        a = np.frombuffer(raw, np.float16 if info.fmt == "f16" else np.float32)
    return o.contiguous(o.put(np.array(a, np.float16).reshape(info.shape), dev))


def is_static_kv(st) -> bool:
    """a preallocated position-indexed head KV (MTPHead.ensure, the static attention path, qc_static): {kk, vv, n}. The CUDA cat store
    (a backend without static_kv_ok, spec/state_iface CatKV) is {kk, vv} grown by torch.cat, without "n"."""
    return isinstance(st, dict) and "kk" in st and "n" in st
