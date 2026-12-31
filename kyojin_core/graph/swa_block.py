"""Sliding-window + compressed-pool attention written once over the OpTable `o` for every backend: interleaved rope, ring, compressor (chunked and
branch-free slot form), prompt query blocks, dense window + pool + sink attention, the batched T = 1 form, context append and rewind.

A kit `k` holds the primitives: OpKit writes them all over the OpTable, a backend with kernels subclasses it and overrides what those serve:
  ring                      names of the (keys, positions) ring in the state
  fixed                     fixed-shape state (window slots, projection slots, pool rows: traceable decode) instead of growing arrays
  pool_cap, min_rows, record()                                  fixed state only: pool bound, first pool allocation, keep rewind records
  work(q)                   dtype name of the internals
  zeros(shape, like), int_rows(list)                            zero array of like's dtype, int32 array
  project(x, c), project_batch(x, c)                            rows the open block buffers
  gated(blocks, c)          (k, s) projections of whole blocks
  rms(e, w, eps)            compressor RMS
  angles(pos, rope_dim, base, yarn, like)                       (cos, sin) [n, rope_dim/2] of the positions
  slot_fused(state, c, rows, pos)                               one-launch fixed-shape compressor step, None = not handled
  set_rows(a, idx, v), put_row(a, start, rows)                  functional fixed-shape writes
  fused, chunk, lanes       attention kernels, None = not handled; mm(a, b) = 2-D matmul
  sdpa_sinks(q, k, v, scale, mask, sinks)                       the fused attention with per-head sinks (swa_blocks_fused)
`c` = the block's params (n_head, head_dim, rope_dim, window, ratio, eps, base, yarn, ckv, cgate, cape, cnorm); `c.work` is set here.

The Backend block methods (SwaBlocks) are the same on every backend; their kit also gives
  positions(pos)                                                pos in the kit's integer dtype
  rope_limits               what the one-launch head norm + rope takes, None = no kernel: step (head and rope widths are multiples), least (rope width),
                            rest (features passed through, at least), pow2 (rope_dim / 2 is a power of two)
  rope_on(x, pos)           the operands are float arrays where the launch runs
  rope_launch(x, pos, **kw) the launch, x [T, H * hd]"""
from types import SimpleNamespace

import numpy as np

from kyojin_core.backends.yarn_bounds import yarn_ramp
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.poshint import host_pos


def yarn_freqs_np(dim, base, yarn=None):
    """inverse frequencies [dim/2] float64; yarn = dict(factor, orig, beta_fast, beta_slow) -> the DeepSeek-V4 precompute_freqs_cis correction"""
    f = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    if not yarn:
        return f
    low, span = yarn_ramp(dim, base, yarn["beta_fast"], yarn["beta_slow"], yarn["orig"])
    smooth = 1 - np.clip((np.arange(dim // 2, dtype=np.float64) - low) / span, 0, 1)
    return f / yarn["factor"] * (1 - smooth) + f * smooth


_TABLES = {}                                                      # (ops, rope_dim, base, yarn, rows) -> (cos, sin) device tables


def bf16_pieces(o, x, n):
    """n bf16 arrays whose fp32 sum is the fp32 x, each the rounded rest of the ones before (rel. error 2^-9n; 3 pieces: <= 2^-27)"""
    out = [o.cast(x, "bfloat16")]
    while len(out) < n:
        x = x - o.cast(out[-1], "float32")
        out.append(o.cast(x, "bfloat16"))
    return out


def exact_mm(o, a, b):
    """fp32 a @ b split into bf16 pieces (held in fp32: a GPU's input rounding keeps them exact)"""
    (a1, a2), (b1, b2) = ([o.cast(p, "float32") for p in bf16_pieces(o, x, 2)] for x in (a, b))
    return (a1 @ b1) + (a1 @ b2) + (a2 @ b1)


def unit_rms(o, x, w, eps):
    h = x * o.rsqrt(o.mean_last(x * x) + eps)
    return h if w is None else h * w


def rope_pairs(o, x, c, s, rope_dim, inverse=False):
    """x [T, H, hd], c / s [T, rope_dim/2]: rotate consecutive pairs of the last rope_dim dims (complex multiplication), conjugate when inverse"""
    if inverse:
        s = -s
    lead, tail = x[..., :x.shape[-1] - rope_dim], x[..., x.shape[-1] - rope_dim:]
    a, b = tail[..., 0::2], tail[..., 1::2]
    c, s = c[:, None, :], s[:, None, :]
    return o.concat([lead, o.stack([a * c - b * s, a * s + b * c], -1).reshape(*tail.shape)], -1)


def head_norm_rope(o, x, rot, *, n_head, head_dim, work, rms, eps, norm):
    """x [T, H*hd]: per-head weight-less RMS (when norm) then rot(h [T, H, hd] in `work` dtype); returns x's dtype"""
    T = x.shape[0]
    h = o.cast(x.reshape(T, n_head, head_dim), work)
    if norm:
        h = rms(h, None, eps)
    return o.cast_like(rot(h).reshape(T, -1), x)


def rope_rows(o, k, x, pos, rope_dim, base, yarn=None, inverse=False):
    """rope_pairs of x [T, H, hd] at the positions pos [T]"""
    c, s = k.angles(pos, rope_dim, base, yarn, x)
    return rope_pairs(o, x, c, s, rope_dim, inverse)


# ------------------------------------------------------------------ the kit over an OpTable alone
class OpKit:
    """every primitive a growing (not fixed-shape) state needs, over the OpTable `ops`; None = no dedicated kernel, the dense form runs"""
    ring = ("kv", "pos")                                        # growing state: ring, px (raw rows of the open block), pool
    fixed = False

    def __init__(self, ops: str):
        self.ops = ops

    @property
    def o(self):
        return get_ops(self.ops)

    def mm(self, a, b):
        return a @ b

    def work(self, q):
        return "float64" if str(q.dtype).endswith("float64") else "float32"

    def zeros(self, shape, like):
        return self.o.zeros(shape, like.dtype, like)

    def positions(self, pos):
        return self.o.cast(pos, "int32") if self.fixed else pos

    def int_rows(self, v):
        return self.o.asarray(v, "int32")

    def project(self, x, c, each_row=False):
        return (self.o.cast(x, c.work),)

    def gated(self, blocks, c):
        xs, = blocks
        return tuple((xs.reshape(-1, xs.shape[-1]) @ self.o.cast(w, xs.dtype).T).reshape(-1, c.ratio, c.head_dim) for w in (c.ckv, c.cgate))

    def rms(self, e, w, eps):
        return unit_rms(self.o, e, w, eps)

    def tables(self, rope_dim, base, yarn=None):
        """(cos, sin) of the positions [0, pool_cap), uploaded once (fixed state: a traced step only indexes them)"""
        key = (self.ops, rope_dim, base, tuple(sorted(yarn.items())) if yarn else None, self.pool_cap)
        if key not in _TABLES:
            _TABLES[key] = tuple(self.o.asarray(a) for a in rope_angles_np(rope_dim, base, yarn, self.pool_cap))
        return _TABLES[key]

    def angles(self, pos, rope_dim, base, yarn, like):
        if self.fixed:
            c, s = self.tables(rope_dim, base, yarn)
            p = self.o.clip(self.positions(pos), None, self.pool_cap - 1)
            return c[p], s[p]
        o, work = self.o, OpKit.work(self, like)
        ang = o.cast(pos, "float64")[:, None] * self.freqs(rope_dim, base, yarn, like)[None, :]
        return o.cast(ang.cos(), work), o.cast(ang.sin(), work)

    def ensure_pool(self, state, upto_pos=None) -> bool:
        """grow state['pool'] of a fixed-shape state to hold the compressed entries of positions < upto_pos (None = pool_cap): pow2 rows, so a
        long-context cap costs nothing while decode copies a short pool. Host side, never inside a traced step."""
        pool = state.get("pool") if hasattr(state, "get") else None
        if pool is None or state.get("pk") is None:
            return False
        new = pool_grow_rows(int(pool.shape[0]), int(state["pk"].shape[0]), self.pool_cap if upto_pos is None else upto_pos, self.pool_cap,
                             self.min_rows)
        if new is None:
            return False
        state["pool"] = pad_rows(self.o, self, pool, new)
        return True

    rope_limits = None

    def freqs(self, rope_dim, base, yarn, like):
        """fp64 inverse frequencies [rope_dim / 2] on the device of `like`, uploaded once"""
        o = self.o
        dev = o.device_of(like)
        key = (self.ops, "freqs", rope_dim, base, tuple(sorted(yarn.items())) if yarn else None, str(dev))
        if key not in _TABLES:
            _TABLES[key] = o.to(o.asarray(yarn_freqs_np(rope_dim, base, yarn)), dev)
        return _TABLES[key]

    def fused(self, *a):
        return None

    chunk = fused

    # ---- the store: what a call opens, appends and commits (graph/swa_ring: the same calls on in-place buffers)
    step_rows = 8                                               # most rows of a decode / verify call

    def open(self, state, c, q, kv, x, pos):
        open_state(self.o, self, state, c, q, x, pos)

    def kv_rows(self, state, kv, c):
        return self.o.cast(kv, c.work)

    def push(self, state, c, kv, pos):
        """this call's rows into the ring -> (keys, their positions): the window before the call, then the rows"""
        return ring_push(self.o, state, self.ring, kv, pos, c.window)

    def opened(self, state, c, pos):
        return opened_rows(self, state, c, pos)

    def commit(self, state, c, ent, rest, pos, rows):
        return commit(self.o, self, state, c, ent, rest, pos)

    def entries(self, blocks, starts, c):
        """pool entries [n, hd] of whole blocks [n, ratio, n_i] at first positions `starts`"""
        ks, gs = self.gated(blocks, c)
        o = self.o
        return pool_entries(o, ks, gs, o.cast(c.cape, c.work), o.cast(c.cnorm, c.work), c.eps, self.rms,
                            lambda e: rope_rows(o, self, e, starts, c.rope_dim, c.base, c.yarn))

    def whole_chunk(self, pos, window):
        """a long contiguous chunk: the prompt forms run"""
        return window > 0 and pos.shape[0] > min(window, 128) and bool(((pos[1:] - pos[:-1]) == 1).all())


# ------------------------------------------------------------------ state layout: ring + open block + pool
_META = {}                                                        # id(state) -> (kit, params) for rewind_state (python scalars cannot live in a compiled state tree). Never the state itself: its arrays die with the session


def open_ring(o, k, state, c, like, pos, work: str) -> None:
    """the (keys, positions) ring once: `window` empty slots (position -1) in a fixed state, empty arrays in a growing one"""
    if k.ring[0] in state:
        return
    empty = o.cast(like[:0], work)
    rows = c.window if k.fixed else 0
    state[k.ring[0]] = k.zeros((rows, c.head_dim), empty)
    state[k.ring[1]] = k.zeros((rows,), pos) - 1
    if not k.fixed:
        state.update(px=state[k.ring[0]], pool=state[k.ring[0]], n=0)


def open_state(o, k, state, c, q, x, pos) -> None:
    """create the state of an attending layer once. Fixed: ring [W], pk / ps [ratio] (compressor projections of the open block, row = pos % ratio),
    pool [P] (finished entries), rk / rpos / rkvc / rsc (the rows of the last T <= SMALL_T call, for a rewind). Growing: ring, px (raw rows of the
    open block), pool."""
    if k.ring[0] in state:
        return
    open_ring(o, k, state, c, q, pos, c.work)
    if not k.fixed:
        state["px"] = o.cast(x[:0], c.work)
        return
    ratio = c.ratio
    zeros = lambda n: k.zeros((n, c.head_dim), state[k.ring[0]])
    if ratio:
        state["pk"], state["ps"] = zeros(ratio), zeros(ratio)
        state["pool"] = zeros(min(k.pool_cap // ratio + 1, k.min_rows))
    if k.record():
        state["rk"], state["rpos"] = zeros(SMALL_T), k.zeros((SMALL_T,), pos)
        if ratio:
            state["rkvc"], state["rsc"] = k.zeros((SMALL_T,), state[k.ring[0]]), k.zeros((SMALL_T,), state[k.ring[0]])
        _META[id(state)] = (k, c)     # only a recording state can be rewound


def opened_rows(k, state, c, pos):
    """the buffered rows of the unfinished block, one array per buffered quantity"""
    if not k.fixed:
        return (state["px"],)
    r0 = host_pos(pos) % c.ratio                                  # eager chunk: p0 is a host int
    return state["pk"][:r0], state["ps"][:r0]


def commit(o, k, state, c, ent, rest, pos):
    """store the completed entries `ent` and the new open rows `rest` of an eager chunk; returns the visible pool"""
    if not k.fixed:
        state["px"], = rest
        if ent is not None:
            state["pool"] = o.concat([state["pool"], ent], 0)
        return state["pool"]
    p0, T = host_pos(pos), pos.shape[0]
    if ent is not None:
        k.ensure_pool(state, p0 + T)
        state["pool"] = k.put_row(state["pool"], k.int_rows([p0 // c.ratio]), ent)
    if rest[0].shape[0]:
        at = k.int_rows([0])
        state["pk"], state["ps"] = (k.put_row(state[n], at, r) for n, r in zip(("pk", "ps"), rest))
    return state["pool"][:(p0 + T) // c.ratio]


def ring_push(o, state, names, kv, pos, window: int):
    """append rows + positions to the SWA ring state[names] and keep its last `window`; returns the un-truncated (keys, kpos)"""
    keys, kpos = o.concat([state[names[0]], kv], 0), o.concat([state[names[1]], pos], 0)
    state[names[0]], state[names[1]] = keys[-window:], kpos[-window:]
    return keys, kpos


def pool_entries(o, k, s, ape, nrm, eps, rms, rot):
    """compressor: k, s [n, ratio, hd] projected rows of n complete blocks -> [n, hd] entries (gated softmax over the block, RMS * nrm, rope)"""
    e = (k * o.softmax(s + ape, 1)).sum(1)
    return rot(rms(e, nrm, eps)[:, None, :])[:, 0]


def compress_chunk(o, opened, new, pos, ratio: int, entries):
    """one chunk through the compressor. `opened` = the buffered rows of the unfinished block, one [r0, n_i] array per buffered quantity (whatever the
    backend keeps: raw x, or the two projections), `new` = the same quantities for the T rows at contiguous positions `pos`;
    entries(*blocks [n, ratio, n_i], first positions [n]) -> [n, hd]. Returns (entries of the completed blocks or None, the new open rows)."""
    r0 = opened[0].shape[0]
    rows = [o.concat([a, b], 0) for a, b in zip(opened, new)]
    n = rows[0].shape[0] // ratio
    if not n:
        return None, rows
    m = n * ratio
    starts = pos[:1] - r0 + o.arange_like(n, pos) * ratio
    return entries(*(a[:m].reshape(n, ratio, a.shape[-1]) for a in rows), starts), [a[m:] for a in rows]


def visible(kp, p, window: int):
    """window mask of key positions kp against query positions p (broadcast); -1 = empty slot"""
    return (kp <= p) & ((p - kp) < window) & (kp >= 0)


def pool_visible(o, n: int, ratio: int, p):
    """mask [..., n] of the n pool entries against query positions p [..., 1]: entry i is visible from position (i + 1) * ratio - 1"""
    return (o.arange_like(n, p)[None, :] + 1) * ratio <= (p + 1)


def query_blocks(o, kpos, pos, *, window: int, qb: int):
    """a contiguous chunk of T rows cut into query blocks of qb rows over keys [window ring | chunk rows] at positions kpos [W + T]: block b reads keys
    [b qb, W + (b + 1) qb). Returns (key row ids [nb, W + qb], query positions [nb, qb], window mask [nb, qb, W + qb]); the last block is padded
    (pad keys get position INT_MAX: never visible)."""
    T, n = pos.shape[0], kpos.shape[0]
    nb = (T + qb - 1) // qb
    idx = o.arange_like(nb, pos)[:, None] * qb + o.arange_like(n - T + qb, pos)[None, :]
    ok = idx < n
    idx = o.where(ok, idx, n - 1)
    kp = o.where(ok, kpos[idx], 2 ** 31 - 1)
    pp = (pos[0] + o.arange_like(nb * qb, pos)).reshape(nb, qb)
    return idx, pp, visible(kp[:, None, :], pp[:, :, None], window)


def swa_banks(o, keys, kpos, pos, pool, *, window: int, ratio):
    """[(values, mask [R, n])] of the window and, when it holds entries, the pool (entry i visible from position (i + 1) * ratio - 1).
    keys [n, hd] / kpos [n] shared by the R rows, or [R, n, hd] / [R, n] one bank per row."""
    p = pos[:, None]
    banks = [(keys, visible(kpos if kpos.ndim == 2 else kpos[None, :], p, window))]
    if pool is not None and pool.shape[-2]:
        banks.append((pool, pool_visible(o, pool.shape[-2], ratio, p)))
    return banks


def swa_attend(o, q3, banks, sinks, *, scale: float, mm):
    """dense window + pool + sink attention: q3 [R, H, hd], banks from swa_banks, sinks [H], mm(a, b) = 2-D matmul -> [R, H, hd]"""
    R, H, hd = q3.shape

    def score(v):
        if v.ndim == 2:
            return mm(q3.reshape(R * H, hd), v.T).reshape(R, H, -1)
        vt = v.swapaxes(1, 2)                    # transpose the stack, then index: the matmul operand layout sets the rounding
        return o.stack([mm(q3[i], vt[i]) for i in range(R)])

    def gather(w, v):
        if v.ndim == 2:
            return mm(w.reshape(R * H, -1), v).reshape(R, H, hd)
        return o.stack([mm(w[i], v[i]) for i in range(R)])

    parts = [o.where(vis[:, None, :], score(v) * scale, float("-inf")) for v, vis in banks]
    parts.append(o.broadcast(sinks[None, :, None], (R, H, 1)))
    p = o.softmax(o.concat(parts, -1), -1)
    out, c = 0, 0
    for v, _ in banks:
        out = out + gather(p[..., c:c + v.shape[-2]], v)
        c += v.shape[-2]
    return out


SMALL_T = 8                                                     # rows handled without host reads (fixed-shape paths)


def pool_grow_rows(cur: int, ratio: int, upto_pos: int, pool_cap: int, min_rows: int):
    """new row count of a compressed-entry pool holding positions < upto_pos plus 2 spare rows (pow2, at most pool_cap // ratio + 1); None when `cur` already suffices"""
    full = pool_cap // ratio + 1
    need = min(full, int(upto_pos) // ratio + 2)
    return None if cur >= need else min(full, max(min_rows, 1 << (need - 1).bit_length()))


def pad_rows(o, k, a, n: int):
    """a with zero rows appended up to n"""
    pad = n - a.shape[0]
    return o.concat([a, k.zeros((pad,) + tuple(a.shape[1:]), a)], 0) if pad else a


def rope_angles_np(dim, base, yarn, n: int):
    """(cos, sin) fp32 [n, dim/2] tables of positions [0, n); fp64 angles like the reference"""
    ang = np.arange(n, dtype=np.float64)[:, None] * yarn_freqs_np(dim, base, yarn)[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def compress(o, k, state, c, x, pos, rows=None):
    """one call's rows through the compressor; returns the visible pool. rows = k.project(x, c) when the caller already computed it"""
    rows = k.project(x, c) if rows is None else rows
    entries = lambda *a: k.entries(a[:-1], a[-1], c)
    T = rows[0].shape[0]
    if k.fixed and T <= SMALL_T and T <= c.ratio:                   # branch-free (compile-safe) for decode / verify rows: no host reads
        out = k.slot_fused(state, c, rows, pos)
        if out is None:
            return slot_step(o, k, state, rows, pos, entries, c.ratio)
        if "rkvc" in state:
            state["rkvc"], state["rsc"] = (pad_rows(o, k, a, SMALL_T) for a in rows)
        return out
    ent, rest = compress_chunk(o, k.opened(state, c, pos), rows, pos, c.ratio, entries)
    return k.commit(state, c, ent, rest, pos, rows)


def slot_step(o, k, state, rows, pos, entries, ratio: int):
    """branch-free compressor step of T <= min(SMALL_T, ratio) rows on fixed-shape state: row p of the open block lives in slot p % ratio; the (at most
    2) blocks the rows touch get their entry rewritten (an unfinished one is never visible). Returns the whole pool."""
    kvc, sc = rows
    T = kvc.shape[0]
    if "rkvc" in state:
        state["rkvc"], state["rsc"] = pad_rows(o, k, kvc, SMALL_T), pad_rows(o, k, sc, SMALL_T)
    at = pos[:1] + o.arange_like(T, pos)
    idx, blk = at % ratio, at // ratio
    old_k, old_s, pool = state["pk"], state["ps"], state["pool"]
    ok, os_ = old_k[idx], old_s[idx]
    for B in ([blk[0], blk[T - 1]] if T > 1 else [blk[0]]):
        sel = (blk == B)[:, None]
        kB, sB = k.set_rows(old_k, idx, o.where(sel, kvc, ok)), k.set_rows(old_s, idx, o.where(sel, sc, os_))
        first = B * ratio
        first = o.where(first < k.pool_cap - 1, first, k.pool_cap - 1).reshape(1)
        pool = k.put_row(pool, B, entries(kB[None], sB[None], first))
    state["pk"], state["ps"], state["pool"] = k.set_rows(old_k, idx, kvc), k.set_rows(old_s, idx, sc), pool
    return pool


def block_keys(o, keys, kpos, pos, pool, *, window: int, ratio, qb: int):
    """query blocks of a prompt chunk with the pool rows appended to every block's keys: (kw [nb, L(+n), hd], mask [nb, qb, L(+n)])"""
    idx, pp, vis = query_blocks(o, kpos, pos, window=window, qb=qb)
    kw = keys[idx]
    if pool is not None and pool.shape[0] > 0:
        nb, n = idx.shape[0], pool.shape[0]
        kw = o.concat([kw, o.broadcast(o.cast_like(pool, kw)[None], (nb, n, pool.shape[1]))], 1)
        vis = o.concat([vis, pool_visible(o, n, ratio, pp[:, :, None])], -1)
    return kw, vis


def swa_blocks(o, k, q3, keys, kpos, pos, pool, sinks, *, window: int, ratio, scale: float, qb: int):
    """swa_attend of a contiguous prompt chunk in batched query blocks of qb rows (one score / softmax / PV op over all blocks, keys per block
    bounded by window + qb). q3 [T, H, hd]; keys [n + T, hd] = [ring | chunk rows] at positions kpos [n + T], or from the position kpos on (an int);
    returns [T, H, hd]"""
    T, H, hd = q3.shape
    if isinstance(kpos, int):
        kpos = o.arange_like(keys.shape[0], pos) + kpos
    short = window - (keys.shape[0] - T)            # a block reads exactly `window` ring rows: a shorter ring gets empty slots (pos -1) in front
    if short > 0:
        keys = o.concat([k.zeros((short, hd), keys), keys], 0)
        kpos = o.concat([k.zeros((short,), kpos) - 1, kpos], 0)
    idx, pp, vis = query_blocks(o, kpos, pos, window=window, qb=qb)
    nb, L = idx.shape
    Tp = nb * qb
    kw = keys[idx]
    qp = pad_rows(o, k, q3, Tp)
    sc = k.mm(qp.reshape(nb, qb * H, hd), kw.swapaxes(1, 2)).reshape(nb, qb, H, L) * scale
    parts = [o.where(vis[:, :, None, :], sc, float("-inf"))]
    n = 0 if pool is None else pool.shape[0]
    if n:
        pv = pool_visible(o, n, ratio, pp[:, :, None])
        sp = k.mm(qp.reshape(Tp * H, hd), pool.T).reshape(nb, qb, H, n) * scale
        parts.append(o.where(pv[:, :, None, :], sp, float("-inf")))
    parts.append(o.broadcast(sinks[None, None, :, None], (nb, qb, H, 1)))
    p = o.softmax(o.concat(parts, -1), -1)
    out = k.mm(p[..., :L].reshape(nb, qb * H, L), kw).reshape(Tp, H, hd)
    if n:
        out = out + k.mm(p[..., L:L + n].reshape(Tp * H, n), pool).reshape(Tp, H, hd)
    return out[:T] if Tp > T else out


def swa_blocks_fused(o, k, q3, keys, kpos, pos, pool, sinks, *, window: int, ratio, scale: float, qb: int, dtype):
    """swa_blocks through the fused attention kernel: blocks = batch, one K = V head, bool mask [nb, 1, qb, L + n], per-head sinks. q3 [T, H, hd] any
    float dtype (cast to `dtype`, fp32 accumulation in the kernel); returns [T, H, hd] in `dtype`"""
    T, H, hd = q3.shape
    kw, vis = block_keys(o, o.cast(keys, dtype), kpos, pos, pool, window=window, ratio=ratio, qb=qb)
    nb = kw.shape[0]
    q = o.permute(o.cast(pad_rows(o, k, q3, nb * qb), dtype).reshape(nb, qb, H, hd), 0, 2, 1, 3)    # [nb, H, qb, hd] strided view
    out = k.sdpa_sinks(q, kw[:, None], kw[:, None], scale, vis[:, None], o.cast(sinks, dtype))
    return o.permute(out, 0, 2, 1, 3).reshape(nb * qb, H, hd)[:T]


def swa_pool_attn(o, k, state, c, q, kv, x, pos, sinks):
    """the SWA + pool + sink attention of one call: q [T, H*hd], kv [T, hd] (k = v), x [T, D]; returns [T, H*hd] in q's dtype (inverse rope NOT applied)"""
    T, hd, W, ratio = q.shape[0], c.head_dim, c.window, c.ratio
    c.work = k.work(q)
    k.open(state, c, q, kv, x, pos)
    kv_w = k.kv_rows(state, kv, c)
    keys, kpos = k.push(state, c, kv_w, pos)
    if "rk" in state and T <= SMALL_T and T <= (ratio or SMALL_T):          # rows kept for swa_rewind
        state["rk"], state["rpos"] = pad_rows(o, k, kv_w, SMALL_T), pad_rows(o, k, pos, SMALL_T)
    pool = compress(o, k, state, c, x, pos) if ratio else None
    scale, whole = hd ** -0.5, False
    q_raw = q.reshape(T, c.n_head, hd)
    if T <= k.step_rows:                            # decode / verify rows
        out = k.fused(q_raw, keys, kpos, pos, pool, sinks, c, scale)
        if out is not None:
            return out.reshape(T, -1)
    elif k.whole_chunk(pos, W):
        whole, out = True, k.chunk(q_raw, keys, kpos, pos, pool, sinks, c, scale)
        if out is not None:
            return o.cast_like(out.reshape(T, -1), q)
    q3, sk = o.cast(q_raw, c.work), o.cast(sinks, c.work)
    if whole:
        keys, pool = o.cast(keys, c.work), None if pool is None else o.cast(pool, c.work)       # an in-place ring keeps 16-bit rows
        out = swa_blocks(o, k, q3, keys, kpos, pos, pool, sk, window=W, ratio=ratio, scale=scale, qb=min(W, 64))
    else:
        out = swa_attend(o, q3, swa_banks(o, keys, kpos, pos, pool, window=W, ratio=ratio), sk, scale=scale, mm=k.mm)
    return o.cast_like(out.reshape(T, -1), q)


def swa_pool_attn_batch(o, k, states, c, q, kv, x, pos, sinks, rows=1):
    """N sessions x ONE row each: every session's ring / compressor update is the T = 1 update on its own state, the projections read their weights once
    and the N attentions run as one batch. None = not handled (prompt or verify rows, a fresh state): the per-session loop runs."""
    N = len(states)
    if rows != 1 or N < 2 or q.shape[0] != N:
        return None
    hd, W, ratio = c.head_dim, c.window, c.ratio
    if any(k.ring[0] not in st or (ratio and "pool" not in st) for st in states):
        return None
    c.work = k.work(q)
    q3, kv_w = o.cast(q.reshape(N, c.n_head, hd), c.work), o.cast(kv, c.work)
    pre = k.project(x, c, each_row=True) if ratio else None
    keys_l, kpos_l, pools = [], [], []
    for i, st in enumerate(states):
        ki, pi = kv_w[i:i + 1], pos[i:i + 1]
        keys, kpos = ring_push(o, st, k.ring, ki, pi, W)
        if "rk" in st:
            st["rk"], st["rpos"] = pad_rows(o, k, ki, SMALL_T), pad_rows(o, k, pi, SMALL_T)
        keys_l.append(keys)
        kpos_l.append(kpos)
        if ratio:
            pools.append(compress(o, k, st, c, x[i:i + 1], pi, rows=tuple(p[i:i + 1] for p in pre)))
    scale = hd ** -0.5
    out = k.lanes(q.reshape(N, c.n_head, hd), keys_l, kpos_l, pos, pools if ratio else None, sinks, c, scale)
    if out is not None:
        return out.reshape(N, -1)
    P = None
    if ratio and pools[0].shape[0]:
        Pn = max(int(p.shape[0]) for p in pools)    # lanes grow their pools independently
        P = o.stack([pad_rows(o, k, p, Pn) for p in pools])
    banks = swa_banks(o, o.stack(keys_l), o.stack(kpos_l), pos, P, window=W, ratio=ratio)
    return o.cast_like(swa_attend(o, q3, banks, o.cast(sinks, c.work), scale=scale, mm=k.mm).reshape(N, -1), q)


def swa_append(o, k, state, c, kv, pos):
    """context rows into the ring without attending: only the last `window` rows (+ positions) are kept"""
    open_ring(o, k, state, c, kv, pos, "float32")
    ring_push(o, state, k.ring, o.cast_like(kv, state[k.ring[0]]), pos, c.window)
    return kv


def swa_rewind(o, k, state, c, snap, keep: int) -> bool:
    """in-place rewind of one state after a T-row call (T <= SMALL_T, rows recorded by the call): back to `snap` (shallow dict copy taken before it) +
    only the first `keep` rows of that call, by the same branch-free update. False when there is no record."""
    if "rk" not in state or k.ring[0] not in snap:
        return False
    rk, rpos, rkvc, rsc = state["rk"][:keep], state["rpos"][:keep], state.get("rkvc"), state.get("rsc")
    state.clear()
    state.update(snap)
    ring_push(o, state, k.ring, rk, rpos, c.window)
    state["rk"], state["rpos"] = pad_rows(o, k, rk, SMALL_T), pad_rows(o, k, rpos, SMALL_T)
    if c.ratio:
        compress(o, k, state, c, None, rpos, rows=(rkvc[:keep], rsc[:keep]))
    return True


def rewind_state(o, state, snap, keep: int) -> bool:
    """swa_rewind of one state opened here (its kit and params are kept beside it); False when it cannot (no record)"""
    meta = _META.get(id(state))
    return meta is not None and swa_rewind(o, meta[0], state, meta[1], snap, keep)


def swa_params(*, n_head, head_dim, rope_dim, window, ratio, eps, base, yarn=None, ckv=None, cgate=None, cape=None, cnorm=None):
    """the block's params `c`"""
    return SimpleNamespace(n_head=n_head, head_dim=head_dim, rope_dim=rope_dim, window=window, ratio=ratio, eps=eps, base=base, yarn=yarn,
                           ckv=ckv, cgate=cgate, cape=cape, cnorm=cnorm)


def rope_fits(lim, head_dim: int, rope_dim: int) -> bool:
    """a kit's one-launch head norm + rope takes these widths"""
    if lim is None or head_dim <= 0 or head_dim % lim["step"] or rope_dim % lim["step"] or not lim["least"] <= rope_dim <= head_dim - lim["rest"]:
        return False
    half = rope_dim // 2
    return not lim["pow2"] or half & (half - 1) == 0


class SwaBlocks:
    """the SWA Backend blocks; a subclass sets swa_ops (OpTable name) and swa_kit"""

    def rope_head_norm(self, x, pos, *, n_head, head_dim, rope_dim, base, eps=1e-6, norm=False, inverse=False, yarn=None):
        k = self.swa_kit
        if x.ndim == 2 and x.shape[0] > 0 and x.shape[1] == n_head * head_dim and rope_fits(k.rope_limits, head_dim, rope_dim) and k.rope_on(x, pos):
            return k.rope_launch(x, pos, n_head=n_head, head_dim=head_dim, rope_dim=rope_dim, base=base, eps=eps, norm=norm, inverse=inverse, yarn=yarn)
        o = get_ops(self.swa_ops)
        rot = lambda h: rope_rows(o, k, h, k.positions(pos), rope_dim, base, yarn, inverse)
        return head_norm_rope(o, x, rot, n_head=n_head, head_dim=head_dim, work=k.work(x), rms=k.rms, eps=eps, norm=norm)

    def attn_swa_pool(self, q, kv, x, pos, *, sinks, state, **params):
        """q [T, H*hd], kv [T, hd] (k = v), x [T, D]; returns o [T, H*hd] (inverse rope NOT applied)"""
        k = self.swa_kit
        return swa_pool_attn(get_ops(self.swa_ops), k, state, swa_params(**params), q, kv, x, k.positions(pos), sinks)

    def swa_kv_append(self, kv, pos, *, window, head_dim, state):
        """context rows (DSpark) into the SWA ring without attending"""
        k = self.swa_kit
        return swa_append(get_ops(self.swa_ops), k, state, SimpleNamespace(window=window, head_dim=head_dim), kv, k.positions(pos))


class SwaBatched(SwaBlocks):
    """the batched-decode forms (graph/batch looks them up as `<block>_batch` / `_sessions`), for fixed-shape states: every session's ring has the
    same shape, so the lanes stack"""

    def rope_head_norm_sessions(self, x, pos, *, sessions, rows, **kw):
        """the rotation reads its table at each row's own position, so all sessions' rows go through ONE call"""
        return self.rope_head_norm(x, pos, **kw)

    rope_head_norm_sessions.compile_safe = True                 # pure array ops: a batched step may trace it

    def attn_swa_pool_batch(self, q, kv, x, pos, *, sinks, states, rows=1, **params):
        """see swa_pool_attn_batch (None = not handled, the per-session loop runs)"""
        k = self.swa_kit
        return swa_pool_attn_batch(get_ops(self.swa_ops), k, states, swa_params(**params), q, kv, x, k.positions(pos), sinks, rows=rows)

    attn_swa_pool_batch.compile_safe = True                     # branch-free on the decode path (no host reads): traceable
