"""Step inputs of the captured rounds (engine/graph_decode_ops), written once: static KV / pool growth, rope deltas, per-session row staging
(embed / engram / PLE) and THE host -> static-buffer feed of every row layout (decode, verify, batch, arena, mixed). A backend subclasses DecodeInputs with its array
primitives only: zeros / arange / host_long / host_i32 / offset_into / is_tensor / is_dev, plus the kernels reserve_positions,
grow_tokidx, ple_ops (the PLE op table of a device), and `arrays`, its op table. No array library here."""
import math

import numpy as np

from kyojin_core.engine.batch_decode_ops import tok_ints
from kyojin_core.engine.ctx_plan import PLAN_CTX
from kyojin_core.engine.decode_plan import compute_seg_offsets, per_row, row_positions
from kyojin_core.engine.graph_decode_ops import graph_of, set_index_window, set_window
from kyojin_core.engine.host_rows import hash_ple_round, host_rows
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.graph import engram_block
from kyojin_core.graph.flat_rows import lane_positions, layout as flat_layout, query_positions
from kyojin_core.graph.kpool_plan import grown_blocks
from kyojin_core.graph.mla_ops import doubled, regrown
from kyojin_core.graph.ops import get_ops, ops_of
from kyojin_core.graph.ple_block import begin_round, stage_round
from kyojin_core.graph.weight_cache import FLOAT_DTYPES
from kyojin_core.kv.live import lane_cap
from kyojin_core.kv.tq_format import parse_config
from kyojin_core.spec.state_iface import in_draft_fn
from kyojin_core.weights.formats import FLOAT_FORMATS


class RopeDelta:
    """mrope graphs (graph/mrope.wants): one persistent int64 delta per row, so a CAPTURED step computes rope_pos = (pos + delta) on the
    3 axes on the device and every replay reads the current session deltas (copied from each executor's rope_delta before the run,
    only when they change). A graph without rope_pos: off, nothing fed. A graph that ropes its keys (graph/mrope.ropes_keys) is fed
    nothing either while every delta is 0: its captured text step is the plain one, and `key` tells the two programs apart."""

    def __init__(self, o, graph, n, dev):
        from kyojin_core.graph.mrope import ropes_keys, wants
        self.o, self.on, self.keys = o, wants(graph), ropes_keys(graph)
        self.buf = o.zeros(n, dev) if self.on else None
        self.host = [0] * n

    def set(self, deltas):
        if self.on and deltas != self.host:
            self.buf.copy_(self.o.host_long(deltas))
            self.host = list(deltas)

    def feed(self, pos) -> dict:
        if not self.on or (self.keys and not any(self.host)):
            return {}
        return {"rope_pos": (pos + self.buf).unsqueeze(0).expand(3, -1)}

    def key(self) -> tuple:
        """this input's part of the capture key"""
        return (("mrope",),) if self.keys and any(self.host) else ()


def staged_embed_rows(be, o, table, ids):
    """the embed rows StageRows._prepare_embed staged for this call ([len(ids), H]), or None. An eager call consumes the ready flag; a graph
    capture replays the buffer. A draft head's call never takes them: the trunk's rows are not its rows."""
    if not o.is_tensor(ids) or in_draft_fn():
        return None
    n = math.prod(ids.shape)
    buf = getattr(be, "_embed_staged_map", {}).get((id(table), n))
    if n < 1 or buf is None:
        return None
    if not o.capturing(ids):
        ready = getattr(be, "_embed_staged_ready", None)
        if not (isinstance(ready, set) and (id(table), n) in ready):
            return None
        ready.discard((id(table), n))
    return buf


def keep_table_on_host(table, device, runtime: str) -> bool | None:
    """a float vocab table >= 1 GiB on a <= 25 GiB GPU stays on the HOST only when VRAM is actually tight (KYOJIN_TQ active for a long-ctx
    fit, or free VRAM < table + 1.5 GiB: no per-step device -> host sync on short-ctx runs that fit). None: the device cannot be read."""
    if getattr(table, "fmt", None) not in FLOAT_FORMATS:
        return False
    try:
        free, total = get_runtime(runtime).mem_info(device)
    except Exception:                                              # noqa: BLE001  (no accelerator)
        return None
    nb = int(getattr(table, "nbytes", 0))
    return nb >= (1 << 30) and total <= (25 << 30) and (parse_config() is not None or free < nb + (1536 << 20))


TABLE_ROOM = 6       # a float vocab table is held on the device when it takes at most 1 / 6 of the room left for the KV


def table_on_device(table, free: int | None, owed: int, reserve: int) -> bool:
    """may a stored float vocab table be held on the device as stored? A step whose embed rows come from the host cannot be launched before the tokens of the
    last one are read: the device waits for the host between two steps. free: device bytes free now (None: no accelerator), owed: weights still to come"""
    if free is None or getattr(table, "fmt", None) not in FLOAT_FORMATS or len(table.shape) != 2:
        return False
    return int(table.nbytes) * TABLE_ROOM <= free - owed - reserve


class HostTable:
    """a stored table read on the host: the `.rows` form graph/shared_blocks.EmbedBlocks takes"""

    def __init__(self, be, table):
        self.be, self.table = be, table

    def rows(self, ids):
        return self.be.host_embed_rows(self.table, ids)


class HostEmbed:
    """the `embed` table kept in host RAM (keep_table_on_host): rows gathered from the mmap, only they reach the device. A backend mixes
    this in and sets `dev`."""
    framework = "torch"

    def _host_embed(self, table) -> bool:
        """keep_table_on_host, decided once per table"""
        dec = self.__dict__.setdefault("_host_embed_dec", {})
        use = dec.get(id(table))
        if use is None:
            use = keep_table_on_host(table, self.dev, self.framework)
            if use is not None:
                dec[id(table)] = use
        return bool(use)

    def host_table(self, table):
        return HostTable(self, table) if self._host_embed(table) else None

    def staged_rows(self, table, ids):
        o = get_ops(self.framework)
        rows = staged_embed_rows(self, o, table.table, ids)
        if rows is None and o.is_tensor(ids) and o.capturing(ids):
            raise RuntimeError("embed: host gather needs the staged row inside a graph capture (graph_decode._prepare_embed)")
        return rows

    def host_embed_rows(self, table, ids):
        """fp32 [len(ids), H] rows of the float table gathered on the host (no device copy), moved to the device"""
        o = get_ops(self.framework)
        c = self.__dict__.setdefault("_host_tbl", {})
        t = c.get(id(table))
        if t is None:
            raw = o.put(np.ascontiguousarray(table.view()))
            t = c[id(table)] = o.view(raw, FLOAT_DTYPES[table.fmt]).reshape(tuple(table.shape))
        ix = o.to(o.cast(o.asarray(ids), "int64"), "cpu").reshape(-1)
        return o.cast(o.to(t[ix], self.dev), "float32")


def _grow_blocks(st: dict, key: str, need: int, live: int | None = None, ids=None) -> bool:
    """the pooled block rows st[key] hold `need` rows (at least doubled when they do not); True = reallocated. ids = (key, make(rows)): the ids that
    grow with them, both or none"""
    have = st[key].shape[0]
    if have >= need:
        return False
    cap = grown_blocks(have, need)
    new = {key: regrown(ops_of(st[key]), st[key], cap, have if live is None else live)}
    if ids is not None:
        new[ids[0]] = ids[1](cap)
    st.update(new)
    return True


class StageRows:
    """Per-session host staging of the step-input rows a captured graph cannot fetch itself (Hy4 engram table rows, PLE n-gram rows, host-gathered
    embed rows): which nodes stage, when, the flags the blocks read and the row fetches. Needs self.o (op table), self.ex (executor) and
    self.tok (only .device is read)."""

    def _init_stage(self, ex, rows, kinds, gate=True):
        nodes = getattr(graph_of(ex), "nodes", ())
        pick = lambda b: [n for n in nodes if n.block == b] if (b in kinds and (rows <= 8 or not gate)) else []     # noqa: E731
        self._ple_nodes, self._engram_nodes, self._embed_nodes = pick("ple_ngram"), pick("engram"), pick("embed")

    def _clear_staged_flags(self):
        if self._embed_nodes:
            rset = getattr(self.ex.be, "_embed_staged_ready", None)
            if isinstance(rset, set):
                rset.clear()
        for n in self._ple_nodes:
            st = self.ex.state.get(n.state)
            if isinstance(st, dict):
                st["_packed_ready"] = False
        for n in self._engram_nodes:
            st = self.ex.state.get(n.state)
            if isinstance(st, dict):
                st["_rows_ready"] = False
                st.pop("_arrive", None)

    def host_embed(self) -> bool:
        """the embed table is gathered on the host (a RowTable, or the backend's host-embed mode): its rows must be staged before a replay.
        Unknown until the backend has built its table (first eager step): False until then, then decided once."""
        if not self._embed_nodes:
            return False
        d = self.__dict__.get("_host_dec")
        if d is not None:
            return d
        tbl = self.ex.w(self._embed_nodes[0].weights["table"])
        be = self.ex.be
        tabs = getattr(be, "_embed_tables", None)
        if hasattr(tbl, "rows") or (hasattr(be, "_host_embed") and be._host_embed(tbl)):
            d = True
        elif isinstance(tabs, dict) and id(tbl) in tabs:
            d = hasattr(tabs[id(tbl)], "rows")
        else:
            return False                                              # table not built yet: ask again next step
        self._host_dec = d
        return d

    def _prepare_embed(self, tok):
        if not self._embed_nodes:
            return
        n = self._embed_nodes[0]
        tbl = self.ex.w(n.weights["table"])
        be = self.ex.be
        tbl = getattr(be, "_embed_tables", {}).get(id(tbl), tbl)          # a stored float table on a torch-family backend: its RowTable (built on the first eager step)
        host = not hasattr(tbl, "rows") and hasattr(be, "_host_embed") and be._host_embed(tbl)
        if not hasattr(tbl, "rows") and not host:
            return
        # every row of the step (decode 1, verify <= 8), gathered before the replay: the host table's rows / the row table's (RowTable.rows)
        tok_v = tok_ints(tok)
        rows = be.host_embed_rows(tbl, tok_v) if host else tbl.rows(tok_v).float().reshape(len(tok_v), -1)
        dev = self.tok.device
        staged_map = be.__dict__.setdefault("_embed_staged_map", {})
        skey = (id(tbl), rows.shape[0])
        self.o.arrays.static_copy(staged_map, skey, rows, dev)
        be.__dict__.setdefault("_embed_staged_ready", set()).add(skey)

    def _prepare_engram(self, tok):
        self._finish_engram(self._start_engram(tok))

    def _start_engram(self, tok, take=lambda st: True) -> list:
        """every site (of the states `take` picks) hashed and its reads started (T = 1 decode or a verify block); nothing is waited for"""
        return host_rows(self.ex).hash_engram(tok_ints(tok, self.rows), take, step=True) if self._engram_nodes else []

    def _finish_engram(self, sites: list) -> None:
        """the rows of the started reads into the static buffers, before the replay"""
        for n, st, tbl, ids_np, valid_np in sites:
            engram_block.prepare_rows(self.o.arrays, ids_np, valid_np, st, table=tbl, head_dim=n.params["head_dim"], dev=self.tok.device)


class RowStage(StageRows):
    """StageRows of one session of a batch: the batched round stages each session's slice before the capture / replay. Without it the capture hit
    the eager engram path (a host read of the tokens + a copy of unpinned rows) and every batched step ran eager."""

    def __init__(self, o, ex, rows, dev, embed=False):
        self.o, self.ex, self.rows = o, ex, int(rows)
        self.tok = o.zeros(1, dev)            # only .device is read by the staging methods
        self._init_stage(ex, self.rows, ("embed",) if embed else ("ple_ngram", "engram"), gate=not embed)     # the batch's ONE embed: row-wise block over all N * M rows
        self.active = bool(self._ple_nodes or self._engram_nodes or self._embed_nodes)


def latent_bound(need: int, max_ctx, spare: int) -> int | None:
    """the bound of a latent store's doubling (graph/mla_ops.doubled) to `need` rows: the served context (+ spare rows), up to the planning
    context. Past it the rows' lane_cap, ~12 % steps: doubling 65537 rows would take 131074"""
    if not max_ctx:
        return None
    if need <= PLAN_CTX:
        return min(int(max_ctx), PLAN_CTX) + spare
    return lane_cap(need, 0, int(max_ctx))


class DecodeInputs:
    """base of a captured-round op table (engine/graph_decode_ops): everything below is written over the subclass's primitives"""

    @classmethod
    def rope_delta(o, graph, n, dev):
        return RopeDelta(o, graph, n, dev)

    @classmethod
    def row_stage(o, ex, rows, dev, embed=False):
        return RowStage(o, ex, rows, dev, embed)

    @classmethod
    def grow_kk(o, st, need):
        from kyojin_core.kv.live import ensure_rows
        ensure_rows(st, ("kk", "vv"), need, st["n"])                 # by live length (page-rounded, <= ~12 % slack), never past the context; a new cap recaptures the graph

    @classmethod
    def grow_state(o, st, p, need):
        """one static state dict sized for `need` positions, the rows below p kept (outside any capture)"""
        if not isinstance(st, dict):
            return
        if "ikbuf" in st:                                                       # DSA token_indexer keys (tokidx_static): grown outside the capture, like the KV
            if st["ikbuf"].shape[0] < need:
                st["n"] = min(int(st.get("n", 0)), int(p))
                o.grow_tokidx(st, need)
            return
        if "kk" in st and st["kk"].shape[1] < need and not st.get("_ring"):
            st["n"] = p
            from kyojin_core.kv import window_rows as WR
            WR.grow(st, need, p) if WR.window_of(st) else o.grow_kk(st, need)
        elif "_tqfmt" in st:
            if st["tq_kw"].shape[2] < need:
                from kyojin_core.kv import tq_static as TQ
                st["n"] = p
                TQ._grow(st, need)
        elif "ks" in st and "k" in st and "n" in st:                           # q8 latent store (kv/mla_q8.py): codes and scales grow as one
            if min(st["k"].shape[0], st["ks"].shape[0]) < need or st["k"].shape[0] != st["ks"].shape[0]:
                from kyojin_core.kv import mla_q8 as MQ
                st["n"] = p
                MQ.ensure(st, need, latent_bound(need, st.get("max_ctx"), 16))
        elif "_swin" in st:                                                     # windowed latent store: shifts in place, never past its bound
            from kyojin_core.graph.mla_state import SLIDE_SLACK, window_room
            st["n"] = p
            window_room(ops_of(st["k"]), st, p, min(need, p + SLIDE_SLACK))   # a launch is fed one chunk at most: a whole generation need not fit
        elif "k" in st and "n" in st and st["k"].shape[0] < need:
            new_cap = doubled(st["k"].shape[0], need, latent_bound(need, st.get("max_ctx"), 16), 0)
            st["k"] = regrown(ops_of(st["k"]), st["k"], new_cap, p)
            st["n"] = p
        elif "pk" in st and "gt_buf" in st:
            k_p = int(st["gt_buf"].shape[0])
            _grow_blocks(st, "pk", need // k_p + 2, ids=("_gend", lambda cap: o.arange(cap, st["pk"].device) * k_p + (k_p - 1)))
            set_window(st, need, k_p)                                          # the captured step scores the live blocks (bucketed), not the served-ctx buffer
        elif "blk_k" in st and "tail_k" in st:
            _grow_blocks(st, "blk_k", need // int(st["tail_k"].shape[0]) + 2, ids=("_blk_ids", lambda cap: o.arange(cap, st["blk_k"].device)))
        elif "ring_buf" in st and "pool" in st:
            r_p = int(st.get("_ratio") or 0)
            if r_p > 0:
                _grow_blocks(st, "pool", need // r_p + 2, int(st.get("np", 0)))

    @classmethod
    def reserve(o, ex, need, lazy=None):
        """size every static KV / kpool of the executor for `need` positions now (one capacity for a whole generation: no recapture mid-decode),
        and the rope position tables (captured by pointer) for positions < need"""
        o.reserve_positions(need)
        for st in ex.state.values():
            if isinstance(st, dict):
                grows = "_latent" in st or "pk" in st   # latent / pooled keys: they grow with the live rows
                o.grow_state(st, int(st.get("n", 0)), lazy if grows and lazy is not None else need)

    @classmethod
    def with_picked(o, out, pick, rows, dev):
        """out + 'tokens' = the device sampler `pick` over the last `rows` logits rows (captured with the layers)"""
        lg = out["logits"]
        out = dict(out)
        out["tokens"] = pick(lg.reshape(-1, lg.shape[-1])[-rows:]).to(device=dev, dtype=o.long).reshape(rows)
        return out

    @classmethod
    def feed(o, r, toks, p0s=None, *, execs=None, flat=None, slots=None, deltas=None, dummy=0, reserve=None, grow=True, window=False, ks=None):
        """THE host -> static-buffer packing of a captured round. Layout: session i of `execs` owns r.seg[i] rows from position p0s[i] (or `flat`, one
        position per row); rows of r.tok past the last session (arena bucket) read token 0 (their positions count from 0), slot `dummy`. Then rope tables and, unless the
        round's states are grown elsewhere (`grow`), every session's static KV / kpool (+ the QSA score `window`) are sized, outside any capture.
        -> first position of each session. Device tokens (batched spec: the drafts never go through the host before the verify) copy straight in."""
        execs = r.execs if execs is None else execs
        seg = r.seg[:len(execs)]
        p0s = [int(flat[a]) for a in compute_seg_offsets(seg)[0][:-1]] if p0s is None else [int(p) for p in p0s]
        S = r.tok.shape[0]
        rest = (execs, slots, deltas, dummy, reserve, grow, window)
        if ks is not None:
            o._feed_flat(r, toks, p0s, ks)
            return o._feed_rest(r, p0s, seg, [int(k) + 1 for k in ks], *rest)
        one = flat is None and len(r.seg) == 1                        # one session: its positions are made on the device
        r.turn()                                                      # the last run may still be queued (a step launched ahead): its host rows stay as they are
        n = S if one else sum(seg)
        pad = S - n
        if o.is_tensor(toks):
            if pad:
                r.tok.zero_()
            r.tok[:n].copy_(toks.reshape(-1))
        elif S == 1:
            r.tok.fill_(int(toks[0] if isinstance(toks, (list, tuple)) else toks))
        else:
            host = r._h[0]
            host.copy_(o.host_long(list(toks) + [0] * pad if pad else toks))   # free again: the caller has read the outputs of the run before the last one
            r.tok.copy_(host, non_blocking=True)
        if not one:
            host = r._h[1]
            host.copy_(o.host_long(flat if flat is not None else row_positions(p0s + [0] * (len(r.seg) - len(p0s)), r.seg)))
            r.pos.copy_(host, non_blocking=True)
        elif S == 1:
            r.pos.fill_(p0s[0])
        else:
            o.offset_into(r._ar, p0s[0], r.pos)
        return o._feed_rest(r, p0s, seg, seg, *rest)

    @classmethod
    def _feed_flat(o, r, toks, p0s, ks):
        """the index arrays, positions and tokens of a round whose sessions bring ks[i] drafts each (graph/flat_rows), in one copy"""
        r.turn()
        gi, fi, _ = flat_layout(ks, r.rows, r.total, r.N)
        gp, dev = lane_positions(p0s, r.rows, r.N), o.is_tensor(toks)
        tk = [0] * r.total if dev else [int(toks[g]) for g in fi]
        r._h.copy_(o.host_long(gi + gp + fi + [gp[g] for g in fi] + tk + query_positions(ks, gp, r.rows)))
        r._ix.copy_(r._h, non_blocking=True)
        if dev:                                                       # the drafts never go through the host before the verify
            r.tok.copy_(toks.reshape(-1)[r.flat.fi])

    @classmethod
    def _feed_rest(o, r, p0s, seg, rows, execs, slots, deltas, dummy, reserve, grow, window):
        """feed's second half: the slots, the rope deltas (rows[i] rows of session i), the stores sized for the seg[i] rows a session may write"""
        if slots is not None:
            r._hs.copy_(o.host_i32(list(slots) + [dummy] * (len(r.seg) - len(slots))))
            r.slots.copy_(r._hs, non_blocking=True)
        if r._rd.on:
            if deltas is None:
                deltas = [getattr(ex, "rope_delta", 0) for ex in execs]
            r._rd.set(per_row([int(d) for d in deltas], rows) + [0] * (r.total - sum(rows)))
        o.reserve_positions(max(map(int.__add__, p0s, seg)))
        if grow:
            for i, ex in enumerate(execs):
                p = p0s[i]
                need = p + seg[i]
                if reserve:
                    need = max(need, int(reserve[i] or 0))
                for st in ex.state.values():
                    o.grow_state(st, p, need)
                    if window:
                        set_index_window(st, need)
        return p0s

    @classmethod
    def stage_ple(o, stages, toks, cache=None):
        """the PLE rows of a round, stages[i] about to read toks[i]: hashed and asked for now -> the call that puts them into the static buffers (cache: the round's
        staging buffers, graph/ple_block.stage_round). The host work of the step belongs in between: it hides the drive"""
        sites = hash_ple_round([st.ex for st in stages], toks)
        begin_round(sites, cache)
        return lambda: stage_round(o.ple_ops(stages[0].tok.device), sites, cache)
