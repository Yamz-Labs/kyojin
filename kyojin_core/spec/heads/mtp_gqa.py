"""The drafter around the MTP head (spec/heads/mtp_head.PackMTPHead).

    g = with_taps(M.graph)                                   # trunk graph + output "hn" (final-normed hidden) for the drafter
    ex = Executor(g, be, W, new_state)
    dr = pack_mtp_drafter(g, be, W, depth=3)                 # None when the pack has no mtp.* tensors
    out = GraphSpec(ex, dr, dr.tap_names, depth=3).generate(ids, n)

propose() = ONE CUDA graph per committed-row count R: fill the R new pairs + depth - 1 chain steps with device-side argmax feedback, one host
read of the drafts."""
from __future__ import annotations
from kyojin_core.graph.ops import get_ops

import dataclasses
from types import SimpleNamespace

from kyojin_core.backends import caps
from kyojin_core.engine import runtime_iface
from kyojin_core.engine.graph_decode_ops import state_caps
from kyojin_core.engine.state_iface import DraftDiskState, SlotHead
from kyojin_core.graph.arena import kv_row, write_rows
from kyojin_core.spec.heads.head_prefix import REFUSE_CAT, HeadKv, head_store_refusal  # noqa: F401  (read here by name)
from kyojin_core.spec.heads.mtp_head import PackMTPHead, is_static_kv  # noqa: F401  (read here by name)
from kyojin_core.spec.heads.paired_mtp import (MARKS_KEEP, PREFILL_TAP_KEEP, WARMUP_MAX_STEPS, BatchMTPDraft, CapturedConf, SlotMtp, mtp_chain,  # noqa: F401
                                               pack_batch_mtp_indices, pad_rows, pooled_block_rows, settle_warmup, spec_depth, tap_rows)        # read here by name


def _o():
    return get_ops("torch")


TAP = "hn"
TAP_TAIL = 256                                                                           # rows of recent verified taps a drafter keeps (references)


def with_taps(graph, names=(TAP,)):
    """the trunk graph with extra outputs (node values kept alive and returned by Executor.run)"""
    return dataclasses.replace(graph, outputs=tuple(graph.outputs) + tuple(n for n in names if n not in graph.outputs))


class PackMTPDrafter(HeadKv, SlotMtp, CapturedConf, SlotHead):
    """GraphSpec drafter (needs_taps: the trunk's "hn" rows of every verified row). Protocol: reset(ids) / prefill_chunk(taps, start) / feed(taps) /
    push(toks) / propose(k) / reserve(need) / warmup(). Pairs (tok_{j+1}, h_j): the pairing, the taps, the marks and the prefix reuse / clone are
    SlotMtp's, the captured round, its confidence stages and warm-up CapturedConf's (paired_mtp); the KV layouts (rewind, clone, bytes)
    HeadKv's (head_prefix); this class is the head runner: the forward and the capture guards."""
    name = "pack_mtp"
    disk_dumpable = True                                                             # engine/state_iface.DraftDiskState: m.state / _marks / mn / depth / _h_at / clone_from below
    needs_taps = True
    tap_names = (TAP,)
    TOKEN_SHIFT = 1
    tap_window = TAP_TAIL

    def __init__(self, mtp: PackMTPHead, depth=3, graph=None):
        self.m, self.depth = mtp, int(depth)
        self.dev = str(getattr(mtp.be, "dev", "cuda"))
        self.graph = _o().pinned_ok(self.dev) if graph is None else bool(graph)
        self.state = SimpleNamespace(n_ctx=0)
        self._g = {}
        self._pool = None
        self._reset_pairs([])
        self.n_eager_rows = 0
        self.hdtype = _o().dtype("float16")

    # ---- head runner: the forward and the capture environment (the round itself is paired_mtp's)
    @property
    def D(self) -> int:
        return self.m.D

    def _mtp_fill(self, toks, h, p0):
        """KV of verified pairs at p0 .. p0 + T - 1 (no head)"""
        self.m.ensure(p0 + len(toks) + self.depth + 1, self.dev); self.m.set_n(p0)
        self.m.forward(_o().as_long(toks, self.dev), h, _o().arange(p0, p0 + len(toks), self.dev), head=None)
        self.n_eager_rows += len(toks)

    def _state_caps(self):
        return state_caps(self.m.state)

    def _graph_env(self):
        return self._state_caps, (lambda: [self.m.state]), {"pool": self._capture_pool}

    def _capture_pool(self):
        self._pool = _o().capture_pool(self.dev, self._g, self._pool)
        return self._pool

    def _graph_rows_cap(self) -> int:
        return 8 if "qsa" in self.m.state else super()._graph_rows_cap()

    def _can_graph_rows(self, R: int) -> bool:
        return bool(self.graph) and R <= self._graph_rows_cap()

    @staticmethod
    def _ensure_pos(need: int):
        from kyojin_core.backends.cuda.graph_decode import ensure_positions
        ensure_positions(need)

PAD_ROWS = 16                  # rows of the padding store: the rows of a free lane write at position 0
HEAD_ROWS = 2048               # the store of a head that has read nothing yet (PackMTPHead.ensure starts there too)


class HeadArena:
    """the MTP heads' own fp16 KV of every session, reached through a slot id as the target's fp16 KV: one address row a session over its own
    store [n_kv, cap, hd], which grows as it does alone (graph/arena.kv_row, torch_static_store.arena_table). Nothing is reserved but the
    padding store: a conversation costs the rows it has."""
    _is_head_arena = True
    at = None                                                                 # arena_table: every step reads its rows through the slot table

    def __init__(self, nslots, nkv, hd, dev, margin_gib=None):
        if not self._init_budget(nslots, nkv, hd, margin_gib, runtime_iface.accel_free_bytes(dev), dev=dev):
            return
        o = _o()
        pad = o.zeros((self.nkv, PAD_ROWS, self.hd), "float16", dev)
        self.t = {"pad": pad, "tab": o.zeros((nslots + 1, 3), "int64", dev), "rdelta": o.zeros((nslots + 1,), "int64", dev)}
        write_rows(self.t["tab"], [self.dummy], [kv_row(pad, pad, pad)])

    def _init_budget(self, nslots, nkv, hd, margin_gib, free_bytes: int | None, dev=None) -> bool:
        self.nkv, self.hd, self.dummy, self.why = int(nkv), int(hd), int(nslots), None
        self.t, self.stores, self._deltas = None, {}, {}                      # stores: slot -> (kk, vv), _deltas: slot -> host mrope delta
        need = 2 * self.nkv * PAD_ROWS * self.hd
        if margin_gib is None:
            import os
            raw = os.environ.get("KYOJIN_ARENA_MARGIN_GIB")
            if raw:
                margin_gib = float(raw)
            else:
                from kyojin_core.server.batch_vram import VRAM_ROW_MARGIN_BYTES
                margin_gib = VRAM_ROW_MARGIN_BYTES / 2 ** 30
        free = need * 8 if free_bytes is None else int(free_bytes)
        if free - need < margin_gib * 2 ** 30 and free_bytes is not None and dev is not None and caps.on_accel(dev):
            runtime_iface.empty_cache(dev, sync=True)
            after = runtime_iface.accel_free_bytes(dev)
            if after is not None:
                free = int(after)
        if free - need < margin_gib * 2 ** 30:
            self.why = f"head KV arena needs {need / 2 ** 30:.2f} GiB, free {free / 2 ** 30:.2f} GiB (margin {margin_gib:.1f})"
            return False
        self.B, self.slots, self.ctx_b = 0, None, 1024
        return True

    def states_for(self, name, slots):
        """graph/batch.run_batch(arena=): the arena is the one state of its layer"""
        return self

    def _attn_gqa_splitk(self, q, k, v, pos, *, n_head, n_kv, head_dim, B, R):
        """in-place split-K decode attention over every slot's own store via triton_gqa.attn_decode_sessions (no gather / mask), or None."""
        if B <= 0 or R <= 0 or self.t is None or self.slots is None:
            return None
        from kyojin_core.backends import draft_attn
        return draft_attn.slot_arena_splitk(self, q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, B=B, R=R)

    def attn_gqa_batch(self, q, k, v, pos, *, n_head, n_kv, head_dim, **_):
        """q / k / v [B * R, .] session-major, pos [B * R] (device): write the R rows of every session at its positions, causal attention over its own slot"""
        o, B, R = _o(), self.B, q.shape[0] // self.B
        y = self._attn_gqa_splitk(q, k, v, pos, n_head=n_head, n_kv=n_kv, head_dim=head_dim, B=B, R=R)
        if y is not None:
            return y
        # store by store, eager only (CPU, attention forced to torch): a capture would keep today's addresses (batch_engine.arena_draft_refusal)
        p, ys = pos.reshape(B, R), []
        kk, vv = (o.cast(x.reshape(B, R, n_kv, head_dim), "float16").transpose(1, 2) for x in (k, v))
        for b, s in enumerate(self.slots.tolist()):
            K, V = (self.t["pad"], self.t["pad"]) if s == self.dummy else self.stores[s]
            K[:, p[b]], V[:, p[b]] = kk[b], vv[b]
            n = min(self.ctx_b, K.shape[1])
            mask = (o.arange(0, n, q.device)[None, :] <= p[b][:, None])[None, None]
            ys.append(o.slot_attend(q[b * R:(b + 1) * R].reshape(1, R, n_head, head_dim), K[None, :, :n], V[None, :, :n], mask))
        return o.cast(o.concat(ys, 0).transpose(1, 2).reshape(B * R, n_head * head_dim), "float32")

    def __len__(self) -> int:
        return self.B                                                                   # the sessions of a pass, pads included

    def ready(self, slot, m) -> bool:
        had, st = self.stores.get(slot), m.state["kv"]
        return had is not None and had[0] is st.get("kk") and had[1] is st.get("vv")

    def adopt(self, slot, m) -> bool:
        """`slot` drafts over the head's own store (nothing is copied, it grows as before); False: a store the arena's kernels do not read"""
        if self.t is None:
            return False
        if self.ready(slot, m):
            return True
        from kyojin_core.kv import qc_static as QC
        o, st = _o(), m.state["kv"]
        if QC.is_packed(st) or "pk" in st or "blk_k" in st or st.get("kk") is not None and st["kk"].dtype != o.dtype("float16"):
            return False
        if "kk" not in st:                                        # a head that has read nothing yet: reserve_rows grows this one
            st["kk"], st["vv"] = (o.zeros((self.nkv, HEAD_ROWS, self.hd), "float16", self.t["pad"].device) for _ in "kv")
        st.setdefault("n", 0)
        self.sync([slot], [m])
        return True

    def deltas(self, R: int):
        """[B * R] int64 device mrope deltas for the active arena slots (written by sync() before launch; dummy slot is 0)"""
        return self.t["rdelta"].index_select(0, self.slots)[:, None].expand(self.B, R).reshape(-1)

    def sync(self, slots, heads) -> None:
        """before the launch, after the heads reserved their rows: the address rows of the slots whose store is another tensor than the one written,
        and the device rope-delta buffer of any slot whose mrope delta changed"""
        moved = [(s, m.state["kv"]["kk"], m.state["kv"]["vv"]) for s, m in zip(slots, heads) if not self.ready(s, m)]
        if moved:
            for s, _, _ in moved:
                self.stores.pop(s, None)                              # noted again once written: a write that fails is done again by the next sync
            write_rows(self.t["tab"], [s for s, _, _ in moved], [kv_row(k, v, self.t["pad"]) for _, k, v in moved])
            self.stores.update({s: (k, v) for s, k, v in moved})
        rd = self.t.get("rdelta")
        if rd is not None:
            changed = [(int(s), int(getattr(m, "_rdelta_val", 0))) for s, m in zip(slots, heads)
                       if self._deltas.get(int(s)) != int(getattr(m, "_rdelta_val", 0))]
            if changed:
                o = _o()
                rd.index_copy_(0, o.as_long([s for s, _ in changed], rd.device), o.as_long([d for _, d in changed], rd.device))
                self._deltas.update(changed)


def _text_cfg(graph) -> dict:
    cfg = getattr(graph, "config", None) or {}
    return cfg.get("text_config", cfg)


def _probe_weight(W, name: str) -> bool:
    try:
        return W(name) is not None
    except KeyError:
        return False


def _refuse_layers() -> None:
    """a pack with more than one MTP layer: no head (plain decode), the reason in /health drafter_error. Its callers ask while the server starts"""
    from kyojin_core.spec import drafter_error
    drafter_error.record("mtp_gqa.pack_mtp_kind", ValueError("multi-layer MTP pack detected (>1 MTP layer): only 1 MTP layer is currently supported"))


def pack_mtp_kind(graph, W) -> tuple[str, int | None] | None:
    """The MTP head mechanism the pack carries, read from the head's own tensors (never from the model_type), or None:
    ("gqa", None)        mtp.fc + a GQA block at mtp.layers.0,
    ("hc_qsa_moe", None) mtp.fc_embedding + mtp.fc_hidden: hc-stream head, QSA attention, MoE,
    ("mla_moe", L)       a nextn layer L = num_hidden_layers with mtp.eh_proj and an MLA kv_a.
    First match in that order. None, with a drafter error, if a second MTP layer is present (layer 0 alone collapses acceptance)."""
    nl = int(_text_cfg(graph).get("num_hidden_layers", 0) or 0)
    if _probe_weight(W, "mtp.fc.weight") and _probe_weight(W, "mtp.layers.0.attn.q.weight"):
        if _probe_weight(W, "mtp.layers.1.attn.q.weight") or _probe_weight(W, "mtp.layers.1.attn_norm.weight"):
            return _refuse_layers()
        return ("gqa", None)
    if _probe_weight(W, "mtp.fc_embedding.weight") and _probe_weight(W, "mtp.fc_hidden.weight"):
        if _probe_weight(W, "mtp.layers.1.attn.q.weight") or _probe_weight(W, "mtp.layers.1.hc.attn.norm.weight"):
            return _refuse_layers()
        return ("hc_qsa_moe", None)
    if nl > 0 and _probe_weight(W, f"layers.{nl}.mtp.eh_proj.weight") and _probe_weight(W, f"layers.{nl}.attn.kv_a.weight"):
        if _probe_weight(W, f"layers.{nl + 1}.mtp.eh_proj.weight"):
            return _refuse_layers()
        return ("mla_moe", nl)
    return None


def mtp_tap(kind: str) -> str:
    """the trunk output the head drafts from: the hc stream (hc_qsa_moe) or the final normed hidden "hn" (gqa and mla_moe — matches V1 and MLX mtp_input["tap"])"""
    return "xr" if kind == "hc_qsa_moe" else TAP


def _tied_head(W):
    """the weight reader a head sees: a pack that ties the output head to the embedding has no head.weight, the head reads
    embed.weight as the trunk graph does (graph/builders head_w)"""
    def r(name):
        w = W(name)
        return W("embed.weight") if w is None and name == "head.weight" else w
    r.ws = getattr(W, "ws", None)                                   # where the weights are stored (mtp_head.eh_sidecar_path)
    return r


def _head_depth(mtp, depth, kind: str) -> int:
    return spec_depth(depth, getattr(mtp, "default_depth", None) or mtp_default_depth(kind))


def _mtp_drafter(kind: str, be, W, cfg, depth, graph_mode=None, fp16_kv=None, max_ctx=None):
    mtp = PackMTPHead(be, _tied_head(W), cfg, kind, fp16_kv=fp16_kv)
    dr = PackMTPDrafter(mtp, depth=_head_depth(mtp, depth, kind), graph=graph_mode)
    dr.m.max_ctx = max_ctx
    if kind != "gqa":
        dr.tap_names = (mtp_tap(kind),)
    return dr


def mtp_default_depth(kind: str) -> str:
    return "2" if kind == "mla_moe" else "3"


def pack_mtp_drafter(graph, be, W, depth=None, graph_mode=None):
    """the pack's MTP head as a drafter (pack_mtp_kind decides the layer graph), or None"""
    k = pack_mtp_kind(graph, W)
    return None if k is None else _mtp_drafter(k[0], be, W, graph.config, depth, graph_mode=graph_mode)


def auto_drafter(ex, depth=None):
    """the MTP drafter for an executor whose pack carries a native MTP head (pack_mtp_kind), else a registered MTP layer graph."""
    g = getattr(ex, "g", None)
    if g is None:
        return None
    k = pack_mtp_kind(g, ex.w)
    if k is None:
        from kyojin_core.spec.heads.pack_heads import Target, mtp_layer_head        # a trunk with a registered MTP layer graph (GGUF nextn, Mistral-native)
        try:
            b = mtp_layer_head(Target("torch", g, ex.be, ex.w, ex.new_state), getattr(g, "config", None) or {}, depth)
        except KeyError as e:
            from kyojin_core.spec import drafter_error
            drafter_error.record("mtp_gqa.auto_drafter", e)
            return None
        return None if b is None else on_executor(ex, b.taps[0], b.new, "mtp_gqa.auto_drafter")
    return on_executor(ex, mtp_tap(k[0]), lambda: pack_mtp_drafter(ex.g, ex.be, ex.w, depth=depth),
                       "mtp_gqa.auto_drafter")


def on_executor(ex, tap: str, make, where: str):
    """make() -> the drafter of an executor's own MTP layer once the trunk graph returns `tap` (a kept value, no extra compute; states are
    unchanged); None when the graph cannot be extended or the pack holds a partial head (never silent: /health drafter_error)"""
    if tap not in tuple(getattr(ex.g, "outputs", ())):
        if not dataclasses.is_dataclass(ex.g):
            return None
        ex.g = with_taps(ex.g, (tap,))
    try:
        return make()
    except KeyError as e:
        from kyojin_core.spec import drafter_error
        drafter_error.record(where, e)
        return None


def head_kv_growth(dr, rows) -> int:
    """bytes the drafter's own KV still has to allocate to hold `rows` positions (0 for a head that keeps no KV / has no kv_bytes_per_token)"""
    f = getattr(dr, "kv_bytes_per_token", None)
    if f is None:
        return 0
    have = getattr(dr, "kv_rows", None)
    return int(f()) * max(0, int(rows) - (int(have()) if have is not None else 0))


HEAD_KV_FP16_MAX = 131072           # served ctx above which the head KV is packed


def head_kv_fp16_max() -> int:
    return HEAD_KV_FP16_MAX


def head_kv_packed(device=None, ctx=None) -> bool:
    """packed = the MTP head KV uses the trunk's packed store format (KYOJIN_KV_BITS, kv/qc_static: ~0.28x the fp16
    bytes at k4v4, ~1 GB -> ~0.3 GB per session at 245K); fp16 = the head keeps its own fp16 KV.
    Old gate (Q27, RTX, 4c at c60b0fc3): 4u packed 237.9 / 236.1 vs fp16 236.7 / 234.5 / 236.2 tok/s.
    Default fp16 since the 1u spec A/B (Q27 RTX, KV 4,4, 8K, greedy, 2 interleaved pairs): packed head KV drafts worse, code acc/round
    2.03 / 1.84 vs 2.76 / 2.53, decode -10.9 % (code) / -38 % (prose); fp16 costs +2944 B/token (36.0 vs 10.1 MiB at 9216 rows).
    Default since the 245K OOM (p245b, fresh -c 251904, fp16 head: the passkey request OOMed, the packed head passed glue p245): by ctx,
    ONE rule for server and library: packed when the trunk KV is packed (KYOJIN_KV_BITS) on CUDA (not ROCm) AND the served ctx is above
    head_kv_fp16_max(); fp16 otherwise, and when the ctx is unknown (library without max ctx)."""
    from kyojin_core.kv import qc_static as QC
    if QC.bits() is None or device is None:
        return False
    if not caps.of(device).packed_draft_kv:
        return False
    return ctx is not None and int(ctx) > head_kv_fp16_max()


def bind_spec_head(pool, depth=None, fp16_kv=None):
    """SessionPool: bind the MTP head (pool.spec_head) when the pool's graph has the tap and the pack has the head; returns True when bound."""
    g = pool.g
    k = pack_mtp_kind(g, pool.w)
    if k is None:
        return False
    kind = k[0]
    tap = mtp_tap(kind)
    if tap not in tuple(g.outputs):
        return False
    try:
        head = PackMTPHead(pool.be, _tied_head(pool.w), g.config, kind, fp16_kv=fp16_kv)   # missing weights -> KeyError now, not at the first request
    except KeyError as e:
        from kyojin_core.spec import drafter_error
        drafter_error.record("mtp_gqa.bind_spec_head", e)
        return False
    d = _head_depth(head, depth, kind)
    pool.spec_head = (lambda: _mtp_drafter(kind, pool.be, pool.w, g.config, d, fp16_kv=fp16_kv, max_ctx=pool.plan_ctx), [tap])
    return True
