# SPDX-License-Identifier: MIT
"""MLA / GQA KV state containers and capacity planning, over an OpTable (`ops` class attribute set by the backend subclass); no framework import."""
from __future__ import annotations

from kyojin_core.graph.bias_sink import FAR
from kyojin_core.graph.mla_ops import doubled, fit_cols, regrown, round_up
from kyojin_core.graph.poshint import host_pos

STEP_ROWS = 32              # rows of a compiled verify step over a position-indexed store: up to here the rows take device positions, no host read

CAP_MIN = 1024                      # smallest state-capacity bucket of a fixed-KV state (rows)

# a sliding-window GQA store (FixedMlaKV): the rows kept behind a call besides its window (a rejected verify tail rewinds into them), the step of its
# origin (keys keep their place on the kernel tiles) and the rows of one call it holds before it shifts again (the served prompt chunk)
SLIDE_BACK, SLIDE_ALIGN, SLIDE_SLACK = 256, 1024, 8192
# the latent store of a windowed MLA layer (StaticMlaKV) keeps more rows behind: a prefix mark of an earlier turn is restorable only that far back
LATENT_BACK = 4096


def cap_bucket(n: int, sub: int = 4, floor: int = CAP_MIN) -> int:
    """smallest bucket >= n: floor * 2^k, each octave cut in `sub` equal steps (1024, 1280, 1536, 1792, 2048, 2560, ...)."""
    b = floor
    while b < n:
        b *= 2
    if sub > 1 and b > floor:
        lo = b // 2
        step = max(1, lo // sub)
        b = min(b, lo + -(-(n - lo) // step) * step)
    return b


class GrowingRows:
    """buffers of a fixed-shape dict state that follow the live rows: `cap` positions held now, `maxcap` at most (None: the state sizes itself and
    none of this applies). A class declares `grows`, its (buffer, row axis) pairs, and, where a buffer does not hold one row a position, its row formula
    `buf_rows` and that formula's inverse `cap_of`. Stepper._set_live grows the buffers outside the compiled step (grow_cap); decode_plan.grow_caps
    puts `cap` in every program key."""
    grows: tuple = ()
    fill: dict = {}                     # what a row added to a buffer holds where 0 would be read as data
    ops = None                          # the OpTable that regrows the buffers, set by the backend subclass
    maxcap = None
    _cap = None

    def _set_cap(self, cap) -> None:
        self.maxcap = self._cap = None if cap is None else int(cap)

    def buf_rows(self, name: str, cap: int) -> int:
        return cap

    def cap_of(self, name: str, rows: int) -> int:
        return rows

    @property
    def cap(self):
        if self.maxcap is None:
            return None
        for name, ax in self.grows:
            a = self.get(name)
            if a is not None and getattr(a, "ndim", 0) > ax:       # the buffers say it: a restore may bring those of another capacity
                rows = int(a.shape[ax])
                return self._cap if self.buf_rows(name, self._cap) == rows else self.cap_of(name, rows)
        return self._cap

    @cap.setter
    def cap(self, cap) -> None:
        self._cap = int(cap)

    def allocated(self) -> bool:
        return any(self.get(name) is not None for name, _ in self.grows)

    def grow_cap(self, newcap: int) -> int:
        """the buffer rows to min(newcap, maxcap), padding every declared buffer past its old capacity (the old arrays stay untouched: snapshots
        share them). Before any buffer is allocated the capacity is simply set (a stepper sizes the first buffers to the live rows; a direct caller
        without _set_live gets the configured cap)."""
        newcap = min(int(newcap), self.maxcap)
        if not self.allocated():
            self._cap = newcap
            return newcap
        old = self.cap
        if newcap <= old:
            self._cap = old                                    # restored buffers: their rows, not the configured cap (lanes of equal buffers share a program)
            return old
        grown = {}
        for name, ax in self.grows:
            a = self.get(name)
            if a is None or getattr(a, "ndim", 0) <= ax or int(a.shape[ax]) != self.buf_rows(name, old):
                continue
            grown[name] = regrown(self.ops, a, self.buf_rows(name, newcap), int(a.shape[ax]), ax, self.fill.get(name, 0))
        self.update(grown)                                     # all or none: they share one capacity
        self._cap = newcap
        return newcap


def split_kv_b(kv_b, H: int, R: int, nope: int):
    """views of a combined kv_b [H * (nope + vd), R] (rows per head: W_UK^T then W_UV): (k_b [H, R, nope], v_b [H, vd, R], k_b^T, v_b^T)"""
    w = kv_b.reshape(H, -1, R)
    kb_t, v_b = w[:, :nope], w[:, nope:]
    return kb_t.swapaxes(1, 2), v_b, kb_t, v_b.swapaxes(1, 2)


def grow_write(o, buf, live: int, rows, step: int, axis: int = 0):
    """`rows` written behind the `live` rows of `buf` along `axis`; a missing or full buffer is (re)allocated in multiples of `step`.
    Functional update: the caller keeps the returned buffer, copies sharing the old one are untouched."""
    end = live + int(rows.shape[axis])
    if buf is None or end > int(buf.shape[axis]):
        buf = regrown(o, rows if buf is None else buf, round_up(end, step), 0 if buf is None else live, axis)
    return o.slice_update(buf, o.cast(rows, buf.dtype), live, axis)


def prefill_need(have: int, need: int, cap=None) -> int:
    """rows a token-row store needs now: `need`, or inside a prefill that reaches past it (state_iface.prefill_reach) the capacity the doubling from `have`
    ends at for the prompt's last row (capped as `doubled`), so one growth at the first chunk replaces the late ones (same final size, no old + new copy of
    the whole store when the host is already full)"""
    from kyojin_core.spec.state_iface import prefill_end
    end = prefill_end()
    if end <= need or have >= end:
        return need
    new = max(int(have), 128)
    while new < end:
        new *= 2
    if cap:
        new = min(new, max(int(cap), need))
    return max(new, need)


def release_before_growth() -> None:
    """the first store growth of a prefill hands the allocator's cached blocks back first (once per prefill): blocks freed earlier (a solo reset's slot
    KV, smaller stores) cannot serve the larger new stores and would stay reserved next to them"""
    from kyojin_core.spec.state_iface import prefill_release_once
    if prefill_release_once():
        from kyojin_core.graph.sessions import trim_alloc_cache
        trim_alloc_cache(force=True)


def grow_rows(o, buf, n: int, extra: int, cap=None, prefill: bool = False):
    """`buf` holding n + extra rows, the first n kept: capacity doubling, never past cap (rows of the session's max context; without it a 1M-token latent
    ends in a 2M-row buffer). prefill (a store of token rows): inside a prefill the first growth goes straight to the prompt's final capacity."""
    need = n + extra
    if prefill:
        need = prefill_need(buf.shape[0], need, cap)
    if buf.shape[0] >= need:
        return buf
    if prefill:
        release_before_growth()
    return regrown(o, buf, doubled(buf.shape[0], need, cap), n)


def grow_latent(o, state, extra: int, cap=None) -> None:
    """grow_rows for the static latent store of a state: 16-bit `k`, or the q8 pair (k int8 + ks scales, kv/mla_q8.py)"""
    if "ks" not in state:
        state["k"] = grow_rows(o, state["k"], state["n"], extra, cap, prefill=True)
        return
    from kyojin_core.kv import mla_q8 as MQ
    have = min(state["k"].shape[0], state["ks"].shape[0])
    need = prefill_need(have, int(state["n"]) + int(extra), cap)
    if have < need:
        release_before_growth()
    MQ.ensure(state, need, cap)


def gqa_write(self, k, v):
    # a function, not a base method: a backend opts in with `gqa_write = gqa_write` (without it the GQA store concatenates per call)
    """GQA K / V rows [T, n_kv, hd] written at row gn of [1, n_kv, cap, hd] buffers (as mlx-lm KVCache.update_and_fetch) -> (K, V)
    [1, n_kv, gn, hd] views for SDPA"""
    o = self.ops
    end = self.gn + int(k.shape[0])
    self.gk = grow_write(o, self.gk, self.gn, o.permute(k, 1, 0, 2)[None], self._GQA_STEP, 2)
    self.gv = grow_write(o, self.gv, self.gn, o.permute(v, 1, 0, 2)[None], self._GQA_STEP, 2)
    self.gn = end
    return self.gk[..., :end, :], self.gv[..., :end, :]


def shared_offsets(states):
    """may these stores answer ONE attention launch, and where does each session's first new row go? None: at the step's own positions (fixed
    buffers, written at pos). A list: the rows each growing store holds (it appends behind them, the step reads and ropes there). False: they
    cannot share (another kind of store, or a mix)."""
    if all(getattr(s, "fixed", False) for s in states):
        return None
    if all(getattr(type(s), "put", None) is MlaKV.put for s in states):
        return [s.n for s in states]
    return False


def windowed_keys(s, off: int, window, sel, positions):
    """the dense route's keys of a growing store: only the rows some query's window still reaches; positions(w0) -> (qpos, kpos)"""
    w0 = max(0, off - window + 1) if window else 0
    cut = w0 > 0
    return (s.lat[w0:] if cut else s.lat, s.kpe[w0:] if cut else s.kpe, *positions(w0), sel[..., w0:s.S] if cut and sel is not None else sel)


class MlaKV:
    """growing state: latent + roped key rows in one buffer, plus the GQA rows buffers"""
    ops = None
    _STEP = 1024
    _GQA_STEP = 256                    # GQA rows buffer growth (mlx-lm KVCache.step)

    def __init__(self, spec=None):
        self.lat = self.kpe = None
        self._kv_buf = None
        self.spec = spec or {}
        self.gk = self.gv = None        # GQA rows (attn_gqa, growing state): [1, n_kv, cap, hd] buffers, gn live rows
        self.gn = 0

    def __deepcopy__(self, memo):
        c = type(self)(dict(self.spec))
        memo[id(self)] = c
        c.lat, c.kpe = self.lat, self.kpe
        c.gk, c.gv, c.gn = self.gk, self.gv, self.gn     # arrays are values: the copy's next write makes its own buffer
        return c

    @property
    def n(self):
        if self.gk is not None:
            return self.gn
        return 0 if self.lat is None else self.lat.shape[0]

    @property
    def kv(self):
        """the key rows' buffer [>= n, R + P], None before the first row; a copy or a restored state has none yet: its live rows"""
        if self.lat is None or self._kv_buf is not None:
            return None if self.lat is None else self._kv_buf
        return self.ops.concat([self.lat, self.ops.cast(self.kpe, self.lat.dtype)], -1)

    def start(self, pos):
        return self.n

    def put(self, o, s, lat, kpe, pos):
        """append the call's key rows and hand the step (graph/mla_forward.MlaStep) its views of the store"""
        off = self.n
        s.lat, s.kpe = self.append(lat, kpe)
        end = off + s.T
        s.kv, s.at = self._kv_buf, o.arange(off, off + 1)
        s.rows = self._kv_buf[:end]
        s.dense_keys = lambda s, window, sel: windowed_keys(s, off, window, sel, lambda w0: (o.arange(off, end), o.arange(w0, end)))

    def append(self, lat, kpe):
        o = self.ops
        start = 0 if self.lat is None else int(self.lat.shape[0])
        kv_d = int(lat.shape[-1])
        buf = self._kv_buf
        if buf is not None and int(buf.shape[-1]) != kv_d + int(kpe.shape[-1]):
            buf = None
        if buf is None and start:                                  # a copy or a restored state: its live rows seed its own buffer
            buf = o.concat([self.lat, o.cast(self.kpe, self.lat.dtype)], -1)
        dt = lat.dtype if buf is None else buf.dtype
        self._kv_buf = buf = grow_write(o, buf, start, o.concat([o.cast(lat, dt), o.cast(kpe, dt)], -1), self._STEP)
        end = start + int(lat.shape[0])
        self.lat, self.kpe = buf[:end, :kv_d], buf[:end, kv_d:]
        return self.lat, self.kpe

    def truncate(self, n: int) -> None:
        """keep the first n rows (rows past n are rewritten by the next call)"""
        if self.gk is not None:
            self.gn = min(self.gn, n)
        elif self.lat is not None and self.lat.shape[0] > n:
            self.lat, self.kpe = self.lat[:n], self.kpe[:n]


class KpoolState:
    """growing k-pool indexer state: key rows `val` and gate logits `gate` [n, d], pooled keys `pk` [1, blocks, d]"""
    ops = None
    _STEP = 256
    _PK_STEP = 64
    appends_rows = True                # step() is None: every call appends (graph/kpool_block.appended_batch joins the sessions' products)

    def __init__(self, spec=None):
        self.val = self.gate = self.pk = None
        self._val_buf = self._gate_buf = self._pk_buf = None
        self.pk_j = self.n = 0
        self.spec = spec or {}

    def __deepcopy__(self, memo):
        c = type(self)(dict(self.spec))
        memo[id(self)] = c
        c.val, c.gate = self.val, self.gate
        c.pk, c.pk_j, c.n = self.pk, self.pk_j, self.n
        return c

    def append_vg(self, val, gate):
        start = 0 if self.val is None else int(self.val.shape[0])
        end = start + int(val.shape[0])
        for key, rows in (("val", val), ("gate", gate)):
            buf = getattr(self, f"_{key}_buf")
            buf = grow_write(self.ops, getattr(self, key) if buf is None else buf, start, rows, self._STEP)
            setattr(self, f"_{key}_buf", buf)
            setattr(self, key, buf[:end])
        return self.val, self.gate

    def step(self, be, o, r, T, cur, cur_pos):
        return None                                                       # its shapes follow the row count: every call appends

    def append(self, be, o, r, T, cur):
        n0, self.kp = self.n, r.k
        self.append_vg(r.keys, r.gt)
        self.n = n0 + T
        P = self.n // r.k
        self.cut_pooled(P)
        if P > self.pk_j:
            j0 = self.pk_j
            self.append_pk(r.close(self.val[j0 * r.k:P * r.k], self.gate[j0 * r.k:P * r.k], j0, P - j0)[None])
        return n0, self.pk[0, :P] if P else o.zeros((0, r.d), "float32")

    def append_pk(self, pk_new):
        buf = self.pk if self._pk_buf is None else self._pk_buf
        self._pk_buf = grow_write(self.ops, buf, self.pk_j, pk_new, self._PK_STEP, 1)
        self.pk_j += int(pk_new.shape[1])
        self.pk = self._pk_buf[:, :self.pk_j]
        return self.pk

    def cut_pooled(self, blocks: int) -> None:
        """drop the pooled keys past `blocks` (rewound rows)"""
        if self.pk_j > blocks:
            self.pk = self.pk[:, :blocks] if self.pk is not None and blocks > 0 else None
            self.pk_j, self._pk_buf = blocks, None

    def truncate(self, n: int, pk_j: int = 0) -> None:
        """keep the first n rows and the pooled blocks they complete (`pk_j`: the block count when the pool size is unknown)"""
        if self.val is not None and self.val.shape[0] > n:
            self.val, self.gate = (self.val[:n], self.gate[:n]) if n > 0 else (None, None)
        self.n = n if self.val is not None else 0
        kp = int(getattr(self, "kp", 0) or self.spec.get("kpool", 0))
        self.cut_pooled(self.n // kp if kp > 0 else pk_j)


def ring_rows(cap: int, k: int, step_rows: int) -> int:
    """rows of a k-pool row ring: a multiple of k, more than a step's block run; the full capacity when not smaller"""
    return min(-(-(max(step_rows, 64) + 4 * k) // k) * k, (int(cap) // k + step_rows // k + 3) * k)


class RingBlocks(GrowingRows, dict):
    """k-pool indexer state in buffers of a FIXED capacity written at pos: pooled keys `pk` [blocks, d], and the key rows `val` / gate logits `gate` of
    the last rows only, as rings (row r at r % ring: a block is pooled once its last row lands, older rows are never read again). A step is a pure
    function of (pos, state), so it compiles. A rewind needs nothing: rows and blocks are rewritten at their position."""
    fixed = True
    step_rows = 8                                                         # rows a step handles without host values (Stepper.max_rows)
    grows = (("pk", 0),)                                                  # the rings have one size for every capacity

    def __init__(self, cap, spec=None):
        super().__init__()
        self._set_cap(cap)
        self.spec = spec or {}

    def _spare_blocks(self, name: str) -> tuple:
        k = int(self.spec.get("kpool") or self._k)
        return k, self.step_rows // k + 3                                 # room for the blocks a step recomputes past the capacity edge

    def buf_rows(self, name, cap):
        k, spare = self._spare_blocks(name)
        return cap // k + spare

    def cap_of(self, name, rows):
        k, spare = self._spare_blocks(name)
        return (rows - spare) * k

    def _init(self, o, d, k):
        if self.get("val") is None:
            self._k = int(k)
            ring = ring_rows(self.maxcap, k, self.step_rows)
            self["val"], self["gate"] = o.zeros((ring, d), "float32"), o.zeros((ring, d), "float32")
            self["pk"] = o.zeros((self.buf_rows("pk", self.cap), d), "float32")

    def _slots(self, o, start, n):
        return (start + o.arange(0, n)) % self["val"].shape[0]

    def _put(self, o, start, r, skip=0):
        for key, rows in (("val", r.keys[skip:]), ("gate", r.gt[skip:])):
            idx = self._slots(o, start + skip, rows.shape[0])
            self[key] = o.put_along(self[key], o.broadcast(idx[:, None], rows.shape), rows, 0)

    def _take(self, o, key, start, n):
        return o.gather(self[key], self._slots(o, start, n), 0)

    def step(self, be, o, r, T, cur, cur_pos):
        """write the rows, recompute the blocks they touch (a block is a candidate only once its last row is visible: a partial pool written here is
        recomputed before it is read); every block of the capacity is scored. Shapes depend on T and the capacity only."""
        if T > self.step_rows:
            return None
        k = r.k
        self._init(o, r.d, k)
        pos = o.cast(cur_pos, "int32")
        p0 = pos[:1]
        self._put(o, p0, r)
        nb, j0 = (T + k - 2) // k + 1, p0 // k
        self["pk"] = o.slice_update(self["pk"], r.close(self._take(o, "val", j0 * k, nb * k), self._take(o, "gate", j0 * k, nb * k), j0, nb), j0, 0)
        return pos, self["pk"], o.arange_like(self["pk"].shape[0], pos) * k + (k - 1), self.cap

    def append(self, be, o, r, T, cur):
        n0, k = host_pos(be._cur_pos), r.k                                   # an eager prompt piece: host offsets
        self._init(o, r.d, k)
        j0, j1 = n0 // k, (n0 + T) // k
        if j1 > j0:                                                       # the open block's earlier rows come from the ring, the rest from the piece
            keys, gt, pre = r.keys, r.gt, n0 - j0 * k
            if pre:
                keys, gt = o.concat([self._take(o, "val", j0 * k, pre), keys], 0), o.concat([self._take(o, "gate", j0 * k, pre), gt], 0)
            self["pk"] = o.slice_update(self["pk"], r.close(keys, gt, j0, j1 - j0), j0, 0)
        self._put(o, n0, r, skip=max(0, T - self["val"].shape[0]))
        return n0, self["pk"][:j1]


class CatKV:
    """the growing MlaKV interface over a backend with mutable tensors: the state stays a plain dict {k [n, R + P], pos [n]} grown by concatenation,
    so snapshots may share its tensors. Built per call with that call's rows' positions; no kernel buffer (_kv_buf), so the dense route serves it."""
    fixed, _kv_buf = False, None

    def __init__(self, o, state: dict, pos, R: int):
        self.o, self.state, self.pos, self.R = o, state, pos, R

    @property
    def n(self):
        return self.state["k"].shape[0] if "k" in self.state else 0

    def append(self, lat, kpe):
        st = self.state
        for key, x in (("k", self.o.concat([lat, self.o.cast(kpe, lat.dtype)], -1)), ("pos", self.pos)):
            st[key] = self.o.concat([st.get(key, x[:0]), x], 0)        # a copy even on the first call: the caller may reuse `pos`
        return st["k"][:, :self.R], st["k"][:, self.R:]

    def start(self, pos):
        return self.n

    def put(self, o, s, lat, kpe, pos):
        off = self.n
        s.lat, s.kpe = self.append(lat, kpe)
        s.dense_keys = lambda s, window, sel: windowed_keys(s, off, window, sel, lambda w0: (self.pos, self.state["pos"][w0:]))


def window_store_rows(window: int) -> int:
    """rows a windowed latent store is bounded to: past them it shifts its rows down in place and moves its origin `base` up"""
    return cap_bucket(int(window) + LATENT_BACK + SLIDE_ALIGN + SLIDE_SLACK)


def window_room(o, st, first: int, end: int) -> None:
    """before rows [first, end) of a windowed latent store are written: the buffer holds them at position - base. The rows [first - window -
    LATENT_BACK, first) stay. The shift is in place (a captured graph holds the buffer and `base` by address); the buffer is replaced only to grow."""
    win, base = st["_swin"], st["_base"]
    if base and first < base + win - 1:
        if first:
            raise ValueError(f"sliding latent store: row {first} needs keys older than the {base} dropped")
        base = _set_base(o, st, 0)                                   # a reset session
    lim = window_store_rows(win)
    new = base
    if end - base > lim:
        new = max(base, (first - win - LATENT_BACK) // SLIDE_ALIGN * SLIDE_ALIGN)
    need, have, live = end - new, int(st["k"].shape[0]), first - new
    if need > have:
        cap = need if need > lim else min(lim, max(cap_bucket(need), 2 * have))
        st["k"] = regrown(o, st["k"][new - base:], cap, live, 0)
    elif new > base and live > 0:
        rows = st["k"][new - base:new - base + live]
        st["k"] = o.slice_update(st["k"], regrown(o, rows, live, live, 0), 0, 0)   # a copy first: the two ranges may overlap
    if new > base:
        _set_base(o, st, new)


def _set_base(o, st, base: int) -> int:
    st["_base"] = int(base)
    st["base"] = o.slice_update(st["base"], o.asarray([base], "int32"), 0, 0)
    return int(base)


class StaticMlaKV:
    """latent + roped key rows in buffers written in place, kept as a plain dict {k [cap, R + P], n} (16-bit, or the q8 pair k / ks of kv/mla_q8.py): a
    captured graph holds their addresses. Decode / verify rows the table serves in place run store_decode; the others append and take mla_rows.
    The table `o` adds: q8_alloc(state, cap, window), serves(kind, q8, q), row_positions(pos, T), key_rows(k, n, T, pos), allow_mask(sel, S)."""
    fixed = False

    def __init__(self, state: dict):
        self.state = state

    def start(self, pos):
        return self.state.get("n", 0)

    def _open(self, o, q, kva, R, P, window):
        st = self.state
        if "k" in st:
            return
        full = max(int(st.get("max_ctx") or 8192) + 16, 256)                   # +16: verify rows past the context
        cap = min(full, cap_bucket(q.shape[0]))                                # the first call's bucket: the store grows with the rows (store_grow)
        slides = bool(window) and full > window_store_rows(window)
        if slides:
            cap = min(cap, window_store_rows(window))
        if o.q8_alloc(st, cap, window):
            st["_latent"] = 1                                                   # a store of rows [0, n) that follows them (grown before a write)
            return
        dt = next((x.dtype for x in (kva, q) if o.dtype_of(x) in ("float16", "bfloat16")), "float16")
        st.update(k=o.zeros((cap, R + P), dt, kva), n=0, _latent=1)         # zeros: a row past n is never garbage (0 x NaN = NaN in the masked attention)
        if slides:
            st.update(_swin=int(window), _base=0, base=o.zeros((1,), "int32", kva))

    def direct_step(self, o, q, kva, R, P, pos, sel, window, sinks):
        """a decode / verify step whose kernel reads the store in place, q [T, H, nope + P] roped -> its latent output; None = put + mla_rows.
        Asked before anything else is built for the call: an eager one-row step pays for each Python object."""
        st, T, d = self.state, q.shape[0], q.shape[-1]
        if "k" not in st:
            self._open(o, q, kva, R, P, window)
        kind = decode_route(T, sel, window, o.row_positions(pos, T))
        if not kind or not o.serves(kind, "ks" in st, q):
            return None
        return store_decode(o, kind, q[..., :d - P], q[..., d - P:], sel, pos, window, sinks, d ** -0.5, st)

    def put(self, o, s, lat, kpe, pos):
        """the rows direct_step refused"""
        st, T, R = self.state, s.T, lat.shape[-1]
        if "ks" in st:                                                                 # what does not read q8 in place runs on a transient 16-bit copy of the rows
            from kyojin_core.kv import mla_q8 as MQ
            if o.capturing():
                raise RuntimeError("KYOJIN_MLA_KV=q8: a captured step needs the sparse decode path (PoolRows); this layer's call is not one")
            shadow = MQ.shadow(st, T, s.q.dtype)
            sh = StaticMlaKV(shadow)
            out = sh.direct_step(o, s.q, lat, R, s.P, pos, s.sel, s.window, s.sinks)
            if out is None:
                out = sh.put(o, s, lat, kpe, pos)
            MQ.fold(st, shadow)
            return out
        n = st["n"]
        o.store_grow(st, T)
        at = n - st.get("_base", 0)                                    # a slid store: the masks are relative, buffer rows serve as positions
        o.key_rows(st["k"], at, T, pos)
        st["n"] = n + T
        self.fill(o, s, st["k"][:at + T], at, R)

    def fill(self, o, s, ck, n: int, R: int) -> None:
        """the step's fields from the store's live rows ck [n + T, R + P]; s.q [T, H, nope + P] is set (the kernels read it in place)"""
        T = s.T
        s.n, s.R, s.ck, s.out_dtype, s.reads_blocks = n, R, ck, s.q.dtype, True
        s.lat, s.kpe = ck[:, :R], ck[:, R:]
        s.dense_keys = lambda s, window, sel: (o.cast(s.lat, s.q.dtype), o.cast(s.kpe, s.q.dtype), o.arange_like(T, ck) + n, o.arange_like(n + T, ck),
                                            o.allow_mask(sel, n + T))


class FixedMlaKV(GrowingRows, dict):
    """latent + roped key rows in buffers of a capacity written at pos[0] by slice_update: a decode step is a pure function of (tokens, pos, state)
    and compiles. The buffer capacity follows the live rows (cap_bucket, grown by Stepper._set_live) up to the configured maxcap, so its shape does
    not follow the configured context; cap is the current buffer rows (maxcap the configured ceiling)."""
    ops = None
    fixed = True
    step_rows = STEP_ROWS
    grows = (("kv", 0), ("k", 2), ("v", 2), ("lat", 0), ("kpe", 0))

    def __init__(self, cap, spec=None):
        super().__init__()
        self._set_cap(cap)
        self.spec = spec or {}                                                            # a dict subclass: the arrays (lat, kpe) form the state tree of mx.compile
        self.window = int(self.spec.get("window") or 0) if "n_kv" in self.spec else 0     # GQA rows {k, v} only

    # ---- sliding window: a store that could outgrow `window_cap` holds positions [base, base + cap) only. "base" [1] is the origin the traced
    # step reads, "_base" the same as a host int (no device read between launches); both are part of the state, so snapshots carry them

    @property
    def window_cap(self) -> int:
        return cap_bucket(self.window + SLIDE_BACK + SLIDE_ALIGN + SLIDE_SLACK)

    @property
    def slides(self) -> bool:
        return bool(self.window) and self.maxcap > self.window_cap

    @property
    def base(self) -> int:
        return self.get("_base", 0)

    def fit(self, first: int, end: int, cap: int) -> int:
        """before rows [first, end) are written -> the capacity to grow to (`cap` = what a full-length store would take). Past window_cap the
        buffers shift down: the window and SLIDE_BACK rows behind `first` stay, in order, and the origin moves up"""
        if not self.slides:
            return cap
        base, lim = self.base, self.window_cap
        if "base" in self and end - base > lim:
            new = max(base, (first - self.window - SLIDE_BACK) // SLIDE_ALIGN * SLIDE_ALIGN)
            if new > base:
                newcap = max(lim, cap_bucket(end - new))
                self["k"], self["v"] = [regrown(self.ops, self[key][:, :, new - base:], newcap, first - new, 2) for key in ("k", "v")]
                self["base"], self["_base"], self._cap, base = self.ops.asarray([new], "int32"), new, newcap, new
        if base and first - base < self.window - 1:
            raise ValueError(f"sliding KV store: row {first} needs keys older than the {base} dropped")
        return min(cap, max(lim, cap_bucket(end - base)))

    def start(self, pos):
        return pos[0]

    def put(self, o, s, lat, kpe, pos):
        """write the call's key rows at pos[0] and hand the step (graph/mla_forward.MlaStep) its views of the buffer"""
        T, R = s.T, lat.shape[-1]
        rows = s.kva if s.kva is not None else o.concat([lat, o.cast(kpe, lat.dtype)], -1) if s.P else lat
        if "kv" not in self:
            self["kv"] = o.zeros((self.cap, R + s.P), lat.dtype)
        s.at = o.cast(pos[:1], "int32")
        self["kv"] = kv = o.slice_update(self["kv"], o.cast(rows, self["kv"].dtype), s.at, 0)
        if T > o.short_rows:                                                  # eager prefill chunk: only the rows written so far (host int)
            kv = kv[:host_pos(pos) + T]
        elif getattr(self, "live", None) and int(self.live) < self.cap:       # compiled decode: the Stepper's live-row bucket (static)
            kv = kv[:int(self.live)]
        s.fixed, s.rows, s.ck, s.kv, s.lat, s.kpe, s.qpos = True, kv, kv, kv, kv[:, :R], kv[:, R:], o.cast(pos, "int32")
        # a mask sized to the capacity: its live columns; sized to the written rows (the indexer's form): the rows past it are not visible
        s.dense_keys = lambda s, window, sel: (s.lat, s.kpe, s.qpos, o.arange(0, s.S), None if sel is None else fit_cols(o, sel, s.S))

    lat = property(lambda s: s.get("lat"), lambda s, v: s.__setitem__("lat", v))
    kpe = property(lambda s: s.get("kpe"), lambda s, v: s.__setitem__("kpe", v))


class _FixedSpecState(dict):
    fixed = True

    def __init__(self, spec=None):
        super().__init__()
        self.spec = spec or {}


class FixedRecState(_FixedSpecState):
    """Fixed-shape dict state for recurrent GDN layers (`hist`, `S`), safe for mx.compile."""


class FixedConvState(_FixedSpecState):
    """Fixed-shape dict state for short_conv (`hist`), safe for mx.compile."""


class FixedBiasSinkKV(GrowingRows, dict):
    """Fixed-shape dict state for attn_gqa_bias_sink (`k`, `v`, `kpos`), safe for mx.compile."""
    fixed = True
    fill = {"kpos": FAR}                                   # a row never written is in the future of every query

    def __init__(self, cap, spec=None):
        super().__init__()
        self._set_cap(cap)
        self.spec = spec or {}
        ring = not self.spec.get("glob") and self.spec.get("window")       # graph/bias_sink: such a layer holds `window` rows at any position
        self.grows = () if ring else (("k", 0), ("v", 0), ("kpos", 0))
        # kv/own_rows: rows at their positions are written in place; a ring is not, its snapshots hold the rows it evicts
        self.appends = {n: (0, 1) for n in ("k", "v", "kpos")} if self.spec.get("glob") else {}


def decode_route(T: int, allow, window, device_pos: bool):
    """the capture-safe kernel of a decode / verify call on a static latent store: "sparse" (1..8 rows with a row selection: power-of-two k <= 64),
    else unmasked "window" | "full" (2..8 rows need one device position per row). None = not such a call."""
    if not 1 <= T <= 8:
        return None
    if allow is None:
        return None if T > 1 and not device_pos else "window" if window else "full"
    first = allow[0] if isinstance(allow, list) and T > 1 and len(allow) == T else allow
    if not hasattr(first, "top_p") or (T > 1 and first is allow and allow.top_p.shape[0] != T):
        return None
    return "sparse" if 0 < first.k <= 64 and not first.k & (first.k - 1) else None


def store_decode(o, kind: str, q_nope, q_pe, allow, pos, window, sinks, scale, state):
    """one decode / verify step on a static latent store {k [cap, R + P], n}: the rows go to their positions (the store grows first; a captured
    graph neither grows nor moves n), then absorb -> kernel -> W_UV. -> (o_lat, finish) with finish() = [1, H, T, vd]."""
    live = not o.capturing()
    pa = o.positions(allow if kind == "sparse" else None, pos, q_nope.shape[0], state["n"])
    if live:
        end = o.last_pos(pa) + 1
        o.store_grow(state, max(0, end - state["n"]))
    o.store_write(state, pa)
    if live:
        state["n"] = end
    return o.decode_kernel(kind, o.absorb_q(q_nope), q_pe, state, pa, allow, sinks, scale, window)


def key_rows(state):
    """the buffer of latent + roped key rows [rows, R + P] of any MLA store, row = position (kv/mla_q8 codes where the store holds `ks`); None: it holds none, or
    a slid one, whose first row is no longer position 0"""
    if not isinstance(state, dict):
        return getattr(state, "kv", None)
    return None if state.get("_base") else state.get("kv", state.get("k"))


def rewind_mla(state, snap, keep):
    """In-place rewind of an MLA state after a T-row call, to `snap` + the first `keep` rows. FixedMlaKV: rows are written at their position and read
    under a position mask, so rows of a rejected tail are invisible and rewritten by the next call: nothing to do. MlaKV (growing): cut the rows
    back. `snap` = (n before the call) for MlaKV, anything for a fixed state."""
    if isinstance(state, FixedMlaKV):
        return True
    if isinstance(state, MlaKV):
        state.truncate(int(snap) + keep)
        return True
    return False
