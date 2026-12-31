"""Slot arena: the state of every session of a pool reached through a slot id: fixed-size buffers as rows of ONE tensor per state, KV (fp16 or packed) as one
address row per session (its own store, which grows as before: no pool is reserved). A sliding-window layer is such a store too, live (row = position) or
already its ring (row = position % rows): the address row holds its rows, and the hook says it takes the window (`arena_window(be)`).

A batch graph that reads its state through a device slot table (`ArenaStates.slots`) is captured once per row bucket (1, 2, 4, 8 ...): any subset of
sessions replays the same graph, a join / leave / KV grow writes the slot table instead of recapturing (the per-set graphs bind every session's state
pointer, so each new session set used to cost a capture). Padding rows of a bucket point at the dummy slot (the last one) at position 0.

A session's state dict keeps its keys: after `adopt` the entries are VIEWS of its arena slot (prefill / eager / prefix code is unchanged). A state
replaced behind the arena's back (a clone, a re-arm, a grow past the arena cap) fails the identity check of `ready` and is adopted again (copied in).
A block qualifies by its state: every key of it is a fixed-size buffer (graph/spec BlockSpec.fixed), it is a KV of KVS, or its hook names the two
buffers the session keeps (`arena_store`, address rows as fp16 KV: an indexer's keys), and the backend's `<block>_batch` reads a slot table (its
`arena` attribute). A hook whose output lists keys (`arena_selects`) needs an attention that reads them (`arena_selected`). A hook that keeps every key only up to a position declares it (`arena_max_pos(params)`: a sparse
indexer's budget): past it the step leaves the arena. Host-read table rows are staged per bucket (`staged`, engine/graph_decode_ops); a host-row block without
an arena hook -> `why_not`.

Verify rows (rows > 1): a hook says it keeps every row of a verify rewindable in the arena with `arena_verify(be)`. The rewind itself is the state
kind's (spec/state_iface): a kind with per-row records (RecordKind.REC) gets them as arena tensors [slots, rows, ...] the hook writes (`record`), bound
into the session's state like its buffers, so the rewind copies inside the slot. Records are scratch between verify calls: never copied in."""
from __future__ import annotations

import heapq
import os

from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.graph.spec import CATALOG
from kyojin_core.engine.host_rows import BLOCKS as ROW_BLOCKS
from kyojin_core.spec import kda_rec
from kyojin_core.spec.state_iface import arm_bytes, block_pool, live_part, state_growth_bytes, state_held_bytes, verify_records

KV = "attn_gqa"
KVS = (KV, "attn_gqa_bias_sink")                                   # blocks whose fp16 store is one address row a session
POOL = ("kk", "sk", "vv", "sv")                                   # the planes of a packed store, in the address-row order of the kernels (triton_paged SESS)
VERIFY_ROWS = 8                                                    # what the rewind records of a call hold, and the launches of a hook that says no more


def enabled() -> bool:
    """the slot arena switch: KYOJIN_SLOT_ARENA=1 / 0 forces it; unset = ON on CUDA (rtx q27 8u +26 %, 32u +15 %, 4u tie, greedy-exact) and ROCm (gfx1151: a recurrent
    MoE pack 8u +3..10 %; a session alone stays outside: SessionPool.arena_outside; a drafting pool too: spec_enabled), OFF elsewhere (MLX has no captured step)"""
    v = os.environ.get("KYOJIN_SLOT_ARENA")
    if v is not None:
        return v == "1"
    from kyojin_core.backends import caps
    return caps.current().slot_arena


def spec_enabled() -> bool:
    """speculative verify rounds over the arena: KYOJIN_SLOT_ARENA=1 forces them, unset follows the caps (gfx1151: a round through the arena 237 ms against
    206 on the per-set graphs, served continuous -8..-9 %: a pool that drafts keeps the per-set graphs, plain steps included. Again on the verify pass
    alone, 4 users x 4 rows, ms, per-set -> arena: a recurrent MoE 64.5 -> 72.3 / 65.4 -> 73.3, a dense pack 87.9 -> 87.6, a tie)"""
    if os.environ.get("KYOJIN_SLOT_ARENA") == "1":
        return True
    from kyojin_core.backends import caps
    return caps.current().slot_arena_spec


def _rt():
    return get_runtime("torch")                                        # arenas are device tensors of the torch backends


def fp16_store(st, ring: bool = False) -> bool:
    """a plain fp16 store [n_kv, cap, hd], row = position (ring: position % cap too)"""
    k = st.get("kk")
    return getattr(k, "ndim", 0) == 3 and str(k.dtype).endswith("float16") and "_kvfmt" not in st and (ring or not st.get("_ring"))


def kv_row(a, b, pad) -> list:
    """the address row of a fp16 store [n_kv, cap, hd]: K and V in elements from the padding store (either sign), and the rows held
    (triton_gqa._gqa_split_kernel SESS)"""
    w, base = a.element_size(), pad.data_ptr()
    return [(a.data_ptr() - base) // w, (b.data_ptr() - base) // w, int(a.shape[1])]


def write_rows(tab, at: list, rows: list) -> None:
    """the rows `at` of an address table = `rows`, in one write"""
    if at:
        tab[_rt().int_array(at, tab.device)] = _rt().int_array(rows, tab.device)


class ArenaStates:
    """what `<block>_batch` receives instead of a list of session states: the arena tensors of one state + the device slot table of the rows"""
    __slots__ = ("kind", "t", "slots", "bt_all", "pages", "max_kv", "at", "staged")

    def __init__(self, kind, t, slots, bt_all=None, pages=0, max_kv=None, at=None, staged=None):
        self.kind, self.t, self.slots, self.bt_all, self.pages, self.max_kv, self.at = kind, t, slots, bt_all, pages, max_kv, at      # at: SlotArena.lone
        self.staged = staged                                        # the step's host-read rows of this node [bucket * rows * heads, W]

    def __len__(self):
        return int(self.slots.shape[0])

    def take(self, key):
        """the rows' slots of the fixed buffer `key`, stacked [bucket, ...] (a lone step: its own slot in place)"""
        t = self.t[key]
        return t[self.at:self.at + 1] if self.at is not None else t.index_select(0, self.slots.long())

    def put(self, key, rows):
        """`take` written back"""
        if self.at is not None:
            self.t[key][self.at:self.at + 1].copy_(rows)
        else:
            self.t[key].index_copy_(0, self.slots.long(), rows)

    def addresses(self, key):
        """int64 [bucket]: the byte address of each row's slot of the fixed buffer `key`, computed on the device from the slot table (for kernels that reach
        every session's state through an address table and write it in place)"""
        t = self.t[key]
        return self.slots.long() * (t.stride(0) * t.element_size()) + t.data_ptr()

    def record(self, key, row, rows):
        """record `row` of each bucket row's slot of the record tensor `key` [slots, n, ...] = rows [bucket, ...]"""
        t = self.t[key][:, row]
        if self.at is not None:
            t[self.at:self.at + 1].copy_(rows)
        else:
            t.index_copy_(0, self.slots.long(), rows.to(t.dtype))

    def put_at(self, key, at, rows):
        """row at[i] of row i's slot of the fixed buffer `key` [slots, n, ...] = rows[i]"""
        t = self.t[key]
        if self.at is not None:
            t[self.at].index_copy_(0, at.long(), rows.to(t.dtype))
        else:
            t.flatten(0, 1).index_copy_(0, self.slots.long() * t.shape[1] + at.long(), rows.to(t.dtype))


def margin_gib(max_ctx: int) -> float:
    """the free VRAM the arenas (slot pool + draft-head KV) leave for the transients of a request (draft-head attend, prefill scratch): KYOJIN_ARENA_MARGIN_GIB, else 0.5 GiB up to
    4K context scaling up to a 1.5 GiB cap above (prefill is chunked, so transients do not grow quadratically with 32K..400K served context; an 8K prompt took 1.22 GiB in the draft head)"""
    raw = os.environ.get("KYOJIN_ARENA_MARGIN_GIB")
    return float(raw) if raw else min(1.5, 0.5 * max(1.0, int(max_ctx) / 4096) ** 2)


def lanes_owe(lanes: int, per_lane: float, held) -> float:
    """bytes `lanes` planned lanes of `per_lane` bytes each still allocate, when the live sessions already hold `held` bytes each (the largest `lanes`
    of them: a session beyond the planned lanes discounts nothing twice)"""
    return max(0.0, lanes * per_lane - sum(heapq.nlargest(lanes, (min(h, per_lane) for h in held))))


def row_bucket(n: int, lanes: int) -> int:
    """the sessions a captured graph serving n of them is built for: the next power of two, never past the lanes the server plans (no step has more,
    and a row of a free lane is padding)"""
    B = 1
    while B < n:
        B *= 2
    return min(B, max(n, lanes))


class SlotArena:
    beside = None                                         # {slot: buffers} of a draft head's arena over these slots (HeadArena.stores): dropped with the slot

    def __init__(self, graph, max_slots: int, max_ctx: int, dev):
        self.dev = _rt().device(dev)
        self.S, self.max_ctx = int(max_slots), int(max_ctx)
        self.page_ctx = 0                                 # positions a packed store may grow to, past max_ctx (SessionPool.page_ctx)
        self.lanes = self.S                               # lanes the server plans (a pool may hold spare sessions beyond them)
        self.peers = lambda: ()                           # executors of the live sessions: the KV they hold is not owed again
        self.head_owes = lambda ar: 0.0                   # bytes a draft head without arena support still takes (the engine's)
        self.nodes = [n for n in graph.nodes if n.state]
        self.names = {}                                   # state name -> block
        for n in self.nodes:
            self.names.setdefault(n.state, n.block)
        self.fixed = {nm: CATALOG[b].fixed for nm, b in self.names.items() if b in CATALOG and CATALOG[b].fixed}
        self.stores = {}                                  # state name -> {slot: the two buffers its address row holds}
        self.keyed = {}                                   # state name -> the keys of its two buffers (why_not: a hook's arena_store); else a KV's (kk, vv)
        self.tabs = None                                  # [address-row states x slots, (a, b, cap)]: the address rows, stores order
        self.ptabs = None                                 # [packed KV states x slots, POOL]: the address rows of the packed stores
        self.pads = {}                                    # (plane, dtype, width) -> the one-page padding store every packed state shares
        self.selected = set()                             # KV states read through an indexer's listed keys (why_not): their store must be fp16
        self.t = {}                                       # state name -> {key: arena tensor}
        self.rows = 1                                     # verify rows every slot records (plan)
        self.records = {}                                 # state name -> its rewind record keys in the arena
        self.most_rows = VERIFY_ROWS                      # verify rows of a session every hook's launches take (why_not)
        self.no_verify = []                               # blocks whose arena hook keeps no rewindable verify rows (why_not)
        self.slot = {}                                    # sid -> slot
        self.views = {}                                   # sid -> {state name: {key: view}}
        self.free = list(range(self.S - 1, -1, -1))
        self.dummy = self.S                               # padding rows
        self.version = 0                                  # bumps when an arena tensor is (re)allocated: graphs captured on the old ones are stale
        self._bt = {}
        self.off_why = None
        self.off_transient = False                        # off_why came from a memory check: may be asked again
        self.n_refused = 0
        self.at = None                                    # lone() of the step being run
        self.max_pos = None                               # the last position + 1 every hook serves (why_not: a sparse indexer's budget); None = any
        self.staged = {}                                  # state name -> the step's host-read rows (engine/graph_decode_ops)
        self.max_kv = None                                # host bound on any row's length for the graph being captured (sizes the attention split grid; set by ArenaGraphDecode)

    # ---- eligibility -------------------------------------------------------------------------------------------------------------------------
    def why_not(self, be, ex) -> str | None:
        self.keyed = {nm: k for nm, b in self.names.items() if (k := getattr(getattr(be, b + "_batch", None), "arena_store", None))}
        bad = sorted({b for nm, b in self.names.items() if nm not in self.fixed and nm not in self.keyed and b not in KVS})
        if bad:
            return f"stateful blocks without an arena path: {bad}"
        if not self.names:
            return "no stateful block"
        for b in set(self.names.values()):
            if not getattr(getattr(be, b + "_batch", None), "arena", False):
                return f"backend has no arena hook for {b}"
        self.no_verify = sorted({b for nm, b in self.names.items() if nm in self.fixed
                                 and not ((f := getattr(getattr(be, b + "_batch"), "arena_verify", None)) is not None and f(be))})
        self.most_rows = min(getattr(getattr(be, b + "_batch"), "arena_rows", VERIFY_ROWS) for b in set(self.names.values()))
        keeps_all, bounds = set(), []                                 # outputs that are "every key" while positions stay within a hook's bound
        selects = set()                                               # outputs that list the keys to read
        for n in self.nodes:                                          # what the hook's kernel does not take, by shape
            hook = getattr(be, n.block + "_batch")
            if (r := getattr(hook, "arena_fixed", None)) is not None and (r := r(be)):      # the keys of this backend's state model, not the catalog's
                self.fixed[n.state] = r
            if (r := getattr(hook, "arena_kernels", None)) is not None and not r(be, _rt().zeros((0,), "float32", self.dev), n.params):
                return f"no arena kernels for {n.block} on this device or head shape"
            r = getattr(hook, "arena_node", None)
            if r is not None and (r := r(be, n.params)):
                return r
            if getattr(hook, "arena_selects", False):
                selects.update(n.outs)
            if (r := getattr(hook, "arena_max_pos", None)) is not None:
                bounds.append(int(r(n.params)))
                keeps_all.update(n.outs)
        reads = getattr(getattr(be, KV + "_batch", None), "arena_selected", None)
        if any(n.block == KV and ("sinks" in n.weights or any(i not in keeps_all and not (i in selects and reads is not None and reads(be, n.params))
                                                              for i in n.ins[4:])) for n in self.nodes):
            return "attention with sinks or selected keys"
        if any(n.block == KV and n.params.get("window") and not ((f := getattr(getattr(be, KV + "_batch"), "arena_window", None)) is not None and f(be))
               for n in self.nodes):
            return "windowed attention: the backend's arena hook takes no window"
        bad = sorted({n.block for n in ex.g.nodes if n.block in ROW_BLOCKS and not getattr(getattr(be, n.block + "_batch", None), "arena", False)})
        if bad:
            return f"row-staged blocks without an arena path: {bad}"
        self.selected = {n.state for n in self.nodes if n.block == KV and any(i in selects for i in n.ins[4:])}
        self.max_pos = min(bounds, default=None)
        return None

    def _margin(self) -> float:
        return margin_gib(self.max_ctx) * 2 ** 30

    def _free(self, default: float) -> float:
        try:
            return _rt().mem_info(self.dev)[0]
        except Exception:                                              # noqa: BLE001  (no device memory query: no pressure to guard against)
            return default

    def _room(self, need: float, what: str, owed: float = 0.0):
        """(fits, why): `need` bytes (+ `owed`: what the planned lanes allocate after it) next to what the server already holds, leaving _margin() free; the allocator's cached blocks (closed sessions' KV, freed solo states)
        are not in mem_get_info: they are returned and looked at again before a refusal"""
        margin, own, need = self._margin(), need, need + owed
        free = self._free(default=need * 8)
        if free - need < margin:
            _rt().empty_cache(self.dev, sync=True)
            free = self._free(default=free)
        if free - need < margin:                      # the pool is reserved for every slot at the served context: it must fit next to what the server already holds
            parts = f" = {own / 2 ** 30:.2f} + {owed / 2 ** 30:.2f} the lanes still allocate" if owed else ""
            return False, f"{what} needs {need / 2 ** 30:.2f} GiB{parts}, free {free / 2 ** 30:.2f} GiB (margin {margin / 2 ** 30:.1f})"
        return True, None

    def _fits(self, ex, rows: int = 0):
        need = self._need_all(ex, rows)
        if need <= self._margin() / 64 and all(self._own(nm, ex.state.get(nm) or {}) for nm, b in self.names.items() if b in KVS):
            return True, None                         # no KV pool, only small fixed buffers: the per-set graphs would leave no more room
        return self._room(need, "arena", self._kv_owed(ex) + self.head_owes(self))

    def _kv_owed(self, ex) -> float:
        """bytes of the sessions' own stores (KV fp16 or packed, key buffers: the arena holds only their addresses) the planned lanes still allocate
        to reach the served context. Fixed buffers live in the arena and are counted there (_need_all)."""
        def own(e):
            return {nm: st for nm in self.names if nm not in self.fixed and isinstance(st := e.state.get(nm), dict)}
        first = own(ex)
        per_lane = state_held_bytes(first, self.max_ctx) + state_growth_bytes(first, self.max_ctx)
        return lanes_owe(self.lanes, per_lane, [state_held_bytes(own(e), self.max_ctx) for e in self.peers()])

    def _need_all(self, ex, rows: int = 0) -> float:
        """bytes of the whole arena (every state name: gdn recurrent state x slots x history rows, packed KV x slots x cap) from the first session's state shapes"""
        S1, tot, seen = self.S + 1, 0.0, set()
        for name, blk in self.names.items():
            st = ex.state.get(name)
            if not isinstance(st, dict) or name in seen:
                continue
            if name in self.fixed:
                have = int(st["rec"].shape[1]) if "_K" in st and "rec" in st and st["rec"].dim() > 1 else 1      # history rows the state holds now
                grow = {"rec": max(1, rows) / have} if rows else {}
                if (bp := block_pool(st)) and bp[0] in st:      # a pooled index is allocated for the served context (_alloc), not what it holds now
                    grow[bp[0]] = self._pool_rows(st, bp) / int(st[bp[0]].shape[0])
                tot += sum(S1 * st[k].numel() * st[k].element_size() * grow.get(k, 1) for k in self.fixed[name] if k in st)
                if rows > 1 or self.rows > 1:            # the rewind records: as armed, else what arming would take
                    held = [st[rk] for rk in verify_records(st) if rk in st]
                    tot += S1 * (sum(x.numel() * x.element_size() for x in held) if held else arm_bytes({name: st}, max(rows, self.rows)))
        return tot

    def _pool_rows(self, st, bp) -> int:
        """rows a slot's pooled index (state_iface.block_pool) holds in the arena"""
        return max(int(st[bp[0]].shape[0]), self.max_ctx // bp[3] + 8)

    def outsized(self, ex) -> bool:
        """a session whose pooled index is longer than a slot's (it was longer than planned, then rewound): it keeps its own state, and the
        arena stays on for the others"""
        return any((bp := block_pool(ex.state[nm])) and bp[0] in t and ex.state[nm][bp[0]].shape[0] > t[bp[0]].shape[1]
                   for nm, t in self.t.items() if nm in self.fixed)

    # ---- adopt / release ---------------------------------------------------------------------------------------------------------------------
    def _alloc(self, name, st) -> bool:
        S1 = self.S + 1
        h = _rt()
        if name in self.fixed:
            if any(k not in st for k in self.fixed[name]):
                return False
            t = {k: h.zeros((S1,) + self._row(st[k]), st[k].dtype, self.dev) for k in self.fixed[name]}      # held by the arena once whole
            if (bp := block_pool(st)) and bp[0] in t:                   # a pooled index: every slot holds the served context, however small the first session's is
                pool, _, _, per = bp
                cap = self._pool_rows(st, bp)
                t[pool] = h.zeros((S1, cap) + tuple(st[pool].shape[1:]), st[pool].dtype, self.dev)
            recs = verify_records(st) if self.rows > 1 else {}
            armed = [rk for rk in recs if rk in st]                  # the shapes the state kind armed (rows of records differ by kind)
            if recs and not armed:
                return False
            for rk in armed:
                t[rk] = h.zeros((S1,) + tuple(st[rk].shape), st[rk].dtype, self.dev)
            self.t[name], self.records[name] = t, tuple(armed)
        elif self._own(name, st) and "_kvfmt" in st:             # a packed KV: the session's store (grown as per set), the arena holds its 4 addresses
            pages = self._pages()
            if name in self.selected or int(st["kk"].shape[1]) > pages * _page():      # the packed kernel reads every key
                return False
            pads = {}
            for k in POOL:                                            # a whole page: the kernels take the page size from the pad's shape
                key = (k, str(st[k].dtype), int(st[k].shape[2]))
                if key not in self.pads:
                    self.pads[key] = h.zeros((1, _page(), int(st[k].shape[2])), st[k].dtype, self.dev)
                pads[k] = self.pads[key]
            if self.ptabs is None:
                self.ptabs = h.zeros((sum(1 for blk in self.names.values() if blk == KV) * S1, len(POOL)), "int64", self.dev)
            at = sum(1 for nm in self.stores if "_fmt" in self.t[nm]) * S1
            self.t[name] = {**pads, "tab": self.ptabs[at:at + S1], "_at": at, "_fmt": tuple(st["_kvfmt"]), "_pages": pages}
            self.stores[name] = {}
            self._address([(name, self.dummy, pads["kk"], pads["vv"], pads)])
        elif self._own(name, st):
            a, b = self._pair(name, st)                               # the pads: what the padding rows write to
            if name in self.keyed:
                pa = h.zeros((16, int(a.shape[1])), a.dtype, self.dev)
                pb = None if b is None else h.zeros((16, int(b.shape[1])), b.dtype, self.dev)
            else:
                pa = pb = h.zeros((int(a.shape[0]), 16, int(a.shape[2])), a.dtype, self.dev)
            if self.tabs is None:                                     # the address rows of every such state in one tensor: a wave of joins is one write (sync)
                self.tabs = h.zeros((sum(1 for nm, blk in self.names.items() if blk in KVS or nm in self.keyed) * S1, 3), "int64", self.dev)
            at = sum(1 for nm in self.stores if "_fmt" not in self.t[nm]) * S1
            self.t[name] = {"pad": pa, "tab": self.tabs[at:at + S1], "_at": at, **({"pad_b": pb} if name in self.keyed else {})}
            self.stores[name] = {}
            self._address([(name, self.dummy, pa, pb, None)])
        else:
            return False
        self.version += 1
        return True

    def nbytes(self) -> dict:
        """device bytes the arena holds, by kind (fixed-size buffers vs KV): /health slot_arena.bytes"""
        out, seen = {}, set()
        for name, t in self.t.items():
            k = self.names[name]
            out.setdefault(k, 0)
            for x in t.values():
                if hasattr(x, "numel") and id(x) not in seen:
                    seen.add(id(x))
                    out[k] += int(x.numel()) * int(x.element_size())
        return out

    def _own(self, name, st) -> bool:
        """the session keeps this store, the arena holds its address row"""
        if name in self.keyed:                            # [cap, d] key buffers (an indexer state that grows by concatenation has none: refused)
            return getattr(st.get(self.keyed[name][0]), "ndim", 0) == 2
        if self.names.get(name) == KV and "_kvfmt" in st:             # packed KV: full-attention layers only, never a ring
            return st.get("_kvwin") is None and all(k in st for k in POOL) and getattr(st["kk"], "ndim", 0) == 3
        return fp16_store(st, ring=True)                  # a sliding-window ring too: its address row holds its own rows, the kernel wraps by them

    def _pair(self, name, st) -> tuple:
        """the two buffers of `st` the address row of `name` holds (the second may be absent: an index without a fp16 copy)"""
        a, b = self.keyed.get(name, ("kk", "vv"))
        return st.get(a), st.get(b)

    @staticmethod
    def _row(x) -> tuple:
        """the shape of one session's row of the arena tensor: a buffer with a leading axis of 1 already has its session axis"""
        return tuple(x.shape[1:] if x.shape[0] == 1 and x.ndim > 2 else x.shape)

    @staticmethod
    def _seat_of(x, t, slot):
        """slot `slot` of the arena tensor `t` as the session's buffer `x` sees it: x's session axis, the slot's shape (its history depth)"""
        return t[slot:slot + 1].reshape((1,) * (x.ndim - t.ndim + 1) + tuple(t.shape[1:]))

    def _takes(self, x, t, part) -> bool:
        """can a slot of `t` take the session's buffer `x`: the same shape, or (a state armed for another depth) the same live part `part`"""
        row = self._row(x)
        return row == tuple(t.shape[1:]) or (part is not None and len(row) == t.ndim - 1 and x[part].shape == self._seat_of(x, t, 0)[part].shape)

    def holds(self, name) -> bool:
        """the pool has every buffer and verify record of state `name`: a session joins it unarmed, and nothing is allocated for it"""
        return name in self.fixed and name in self.t

    def _view(self, name, slot, st):
        t = self.t[name]
        if name in self.fixed:
            return {**{k: self._seat_of(st[k], t[k], slot) for k in self.fixed[name]}, **{k: t[k][slot] for k in self.records.get(name, ())}}
        return {}                                         # the session keeps its own store

    def give_up(self, sid) -> None:
        """an adoption of session `sid` ran out of device memory: its half-taken slot is free again, and a pool that could not be built whole goes back (it
        stays off: arena_get). `off_transient`: the refusal may be asked again once memory is back"""
        self.off_transient = True
        if sid not in self.views:
            self.release(sid)
        if not self.views and len(self.t) < len(self.names):
            self.off_why = self.off_why or "out of device memory while a session joined"
            self._drop_pool()

    def _address(self, moved: list) -> None:
        """the address rows of the slots `moved` = [(state name, slot, a, b, state)], one write per table. KV: K and V in elements from the padding store (either
        sign), and the store's cap (triton_gqa._gqa_split_kernel SESS). Packed KV: each POOL plane in elements from its pad (triton_paged SESS; `state` holds them). Key
        buffers: their fp32 and fp16 addresses (0: none) and the rows held (torch_key_attn_rows.score_slots)"""
        at, rows, pat, prows = [], [], [], []
        for name, slot, a, b, st in moved:
            self.stores[name].pop(slot, None)         # noted again once written: a write that fails (two small arrays on a full card) is done again by the next sync
            t = self.t[name]
            if "_fmt" in t:
                pat.append(t["_at"] + slot)
                prows.append([(st[k].data_ptr() - t[k].data_ptr()) // t[k].element_size() for k in POOL])
            elif name in self.keyed:
                at.append(t["_at"] + slot)
                k32, k16 = (None, a) if b is None and str(a.dtype).endswith("float16") else (a, b)     # one fp16 store: the fp16 column
                rows.append([0 if k32 is None else k32.data_ptr(), 0 if k16 is None else k16.data_ptr(), int(a.shape[0])])
            else:
                at.append(t["_at"] + slot)
                rows.append(kv_row(a, b, t["pad"]))
        for tab, i, r in ((self.tabs, at, rows), (self.ptabs, pat, prows)):
            write_rows(tab, i, r)
        for name, slot, a, b, _ in moved:
            self.stores[name][slot] = (a, b)

    def sync(self, execs, slots) -> None:
        """after the stores were grown, before the launch: the address rows of the sessions whose store is another tensor than at their last step"""
        moved = []
        for name, held in self.stores.items():
            if self.dummy not in held:                # its write failed when the state was allocated
                t = self.t[name]
                moved.append((name, self.dummy, *((t["kk"], t["vv"]) if "_fmt" in t else (t["pad"], t.get("pad_b", t["pad"]))), t))
            for ex, slot in zip(execs, slots):
                (a, b), had = self._pair(name, ex.state[name]), held.get(slot)
                if had is None or had[0] is not a or had[1] is not b:
                    moved.append((name, slot, a, b, ex.state[name]))
        if moved:
            self._address(moved)

    def ready(self, sid, ex) -> bool:
        v = self.views.get(sid)
        if v is None:
            return False
        slot = self.slot.get(sid)
        for name, kv in v.items():
            st = ex.state.get(name)
            had = self.stores[name].get(slot) if name in self.stores else None
            if had is not None and isinstance(st, dict) and (p := self._pair(name, st))[0] is had[0] and p[1] is had[1]:
                continue                                  # the store its address row holds: checked when it was adopted (every row of every round comes here)
            if not isinstance(st, dict) or any(st.get(k) is not x for k, x in kv.items()) or (name in self.stores and not self._same_store(name, st)):
                return False
        return True

    def _same_store(self, name, st) -> bool:
        t = self.t[name]
        if "_fmt" in t:
            return (self._own(name, st) and tuple(st.get("_kvfmt", ())) == t["_fmt"] and st["kk"].shape[1] <= t["_pages"] * _page()
                    and all(st[k].dtype == t[k].dtype and st[k].shape[2] == t[k].shape[2] for k in POOL))
        if "_kvfmt" in st:
            return False
        pad = t["pad"]
        if name in self.keyed:
            a, b = self._pair(name, st)
            return self._own(name, st) and a.dtype == pad.dtype and a.shape[1] == pad.shape[1] and (b is None) == (self.t[name]["pad_b"] is None)
        return self._own(name, st) and st["kk"].dtype == pad.dtype and (st["kk"].shape[0], st["kk"].shape[2]) == (pad.shape[0], pad.shape[2])

    def adopt(self, sid, ex) -> bool:
        """copy the session's state into its slot and rebind the dict entries to the slot views; False = not adoptable (caller falls back)"""
        if self.ready(sid, ex):
            return True
        if sid not in self.slot:
            if not self.free:
                return False
            self.slot[sid] = self.free.pop()
        slot = self.slot[sid]
        if not self.t:                                # the first adoption allocates the whole pool: check it as ONE need before any state (a gdn pool allocated, then the KV refused,
            ok, why = self._fits(ex)   # held 9 GiB of history planes at 32 slots)
            if not ok:
                self.off_why, self.off_transient = why, True
                return False
        sts = {}
        for name in self.names:
            st = ex.state.get(name)
            if not isinstance(st, dict):
                return False
            if name not in self.t and not self._alloc(name, st):
                self.off_why = self.off_why or f"{name}: state not arena-eligible"
                if not self.views:                        # refused before any session was rebound: the states allocated for the names before this one (gdn recurrent state: every slot x
                    self._drop_pool()                     # the verify history rows, 9 GiB on q27 at 32 slots) would sit unused next to the per-set graphs: return them
                return False
            sts[name] = st
        parts = {name: live_part(st) if name in self.fixed else ({}, None) for name, st in sts.items()}
        for name, st in sts.items():
            t = self.t[name]
            if name in self.fixed:
                bp = block_pool(st)
                short = bp[0] if bp and bp[0] in t and st[bp[0]].shape[0] < t[bp[0]].shape[1] and st[bp[0]].shape[1:] == t[bp[0]].shape[2:] else None
                if any(k != short and not self._takes(st[k], t[k], parts[name][0].get(k)) for k in self.fixed[name]):
                    self.off_why = f"{name}: another shape than the arena's: {[(k, tuple(st[k].shape), tuple(t[k].shape)) for k in self.fixed[name]]}"
                    return False
            elif not self._same_store(name, st):
                self.off_why = f"{name}: not a store as the arena's other sessions' (shape, cap or format)"
                return False
        for name, st in sts.items():                           # everything that allocates comes before the first rebind: views bound and not noted in
            kda_rec.store_now(st)                              # self.views would stay in a live session after release() gives its slot to another one
            bp = block_pool(st) if name in self.fixed else None
            if bp and bp[0] in self.t[name] and st[bp[0]].shape[0] < (cap := self.t[name][bp[0]].shape[1]):
                pool, ids, ids_of, per = bp                    # a pool still small (grown on demand, or restored by a prefix mark): the slot holds the served context
                full = _rt().zeros((cap,) + tuple(st[pool].shape[1:]), st[pool].dtype, self.dev)
                full[:st[pool].shape[0]].copy_(st[pool])
                st[pool], st[ids] = full, ids_of(_rt().int_range(0, cap, self.dev), per)
        views = {}
        for name, st in sts.items():
            v = self._view(name, slot, st)
            for k, x in v.items():
                if k in self.records.get(name, ()):              # scratch of a verify: bound, never copied
                    st[k] = x
                    continue
                old = st[k]
                if old.data_ptr() != x.data_ptr():
                    if old.shape == x.shape:
                        x.copy_(old)
                    else:                                            # another history depth: the live part moves, the history is scratch
                        part = parts[name][0][k]
                        x[part].copy_(old[part])
                st[k] = x
            if seated := parts[name][1]:
                seated(st)
            views[name] = v
        self.views[sid] = views
        return True

    def _drop_pool(self):
        """free every arena tensor (the arena is refused for good: off_why is set, arena_get hands out None from now on)"""
        self.t.clear()
        self.stores.clear()
        self.tabs = self.ptabs = None
        self.pads.clear()
        self.version += 1
        _rt().empty_cache(self.dev, sync=True)

    def rows_refusal(self, rows: int) -> str | None:
        """why slots of `rows` verify rows cannot be pooled, None = they can (read after why_not, which fills `fixed`). Past VERIFY_ROWS the rewind
        records stand in the way, and a hook whose launches take no more (it has no per-session loop to fall back on here; `arena_rows` = the rows it takes).
        A pool of plain KV stores has neither: a deep drafter verifies over the arena too (one graph per row bucket whatever the sessions; per session set,
        every join / leave captured every graph again)"""
        if rows > VERIFY_ROWS and self.fixed:
            return f"{rows} verify rows: the rewind records take {VERIFY_ROWS}"
        if rows > self.most_rows:
            return f"{rows} verify rows: the arena's launches take {self.most_rows}"
        return None

    def plan(self, ex, rows: int) -> bool:
        """plan the whole pool BEFORE any session is armed for its `rows` verify rows (arming one by one filled the card at 32 slots: 9 GiB of history planes on top of the 11 GiB pool);
        False = refused (off_why says why): every session keeps its own one-row state and the per-set graphs"""
        if rows > 1 and self.no_verify:
            self.off_why = f"no rewindable verify rows in the arena for {self.no_verify}"
            return False
        why = self.rows_refusal(rows)
        if why is not None:
            self.off_why = why
            return False
        self.rows = max(1, int(rows))
        ok, why = self._fits(ex, rows)
        if not ok:
            self.off_why, self.off_transient = why, True
        return ok

    def evict(self, sid, ex) -> None:
        """release(sid) for a session that lives on: the slot views in its state become its own tensors again (an address row already holds its own store)"""
        for name, kv in self.views.get(sid, {}).items():
            st = ex.state.get(name)
            for k, x in kv.items():
                if isinstance(st, dict) and st.get(k) is x:
                    st[k] = x.clone()
        self.release(sid)

    def release(self, sid):
        s = self.slot.pop(sid, None)
        self.views.pop(sid, None)
        if s is not None:
            self.free.append(s)
            for held in (*self.stores.values(), self.beside or {}):
                held.pop(s, None)

    def mark(self, execs) -> None:
        """the host facts about its records a verify left (ArenaStates.t["_marks"], e.g. which engine recorded) into the sessions' states, for their rewind"""
        for name, t in self.t.items():
            if marks := t.get("_marks"):
                for ex in execs:
                    ex.state[name].update(marks)

    # ---- graph side --------------------------------------------------------------------------------------------------------------------------
    def _pages(self) -> int:
        """pages of a packed store at the longest it may grow (+ the rows a verify writes past it): a table of addresses, sized once"""
        from kyojin_core.kv import qc_static as QC
        return QC.page_cap(max(self.max_ctx, self.page_ctx) + 16) // QC.PAGE

    def bt_all(self, name):
        """(the identity page table of every slot [S + 1, pages], pages): each row's store is reached by its address row"""
        pages = self.t[name]["_pages"]
        b = self._bt.get(pages)
        if b is None:
            b = self._bt[pages] = _rt().int_range(0, pages, self.dev, bits=32).reshape(1, pages).repeat(self.S + 1, 1)
        return b, pages

    def lone(self, bucket: int, slots):
        """the host slot of a one-row step over fp16 stores: its buffers and address row are read in place, one capture per slot (through the slot table: 3.8 ms
        against 3.6 on an RTX 3090, LFM2 8B), else None"""
        return int(slots[0]) if bucket == 1 and self.stores and len(slots) == 1 else None

    def states_for(self, name, slots) -> ArenaStates:
        kind = self.names[name]
        if name in self.fixed or "_fmt" not in self.t[name]:
            return ArenaStates(kind, self.t[name], slots, max_kv=self.max_kv, at=self.at, staged=self.staged.get(name))
        bt, pages = self.bt_all(name)
        return ArenaStates(kind, self.t[name], slots, bt, pages, self.max_kv)


def _page() -> int:
    from kyojin_core.kv import qc_static as QC
    return QC.PAGE
