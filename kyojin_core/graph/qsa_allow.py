"""QSA block-top-k allow descriptors and block scoring, written over an op table (`ops`)."""
from __future__ import annotations

import math

from kyojin_core.backends import caps
from kyojin_core.graph.mla_ops import round_up
from kyojin_core.graph.ops import get_ops, ops_of
from kyojin_core.graph.sparse_mla import tail_start
from kyojin_core.tune.attn_op_specs import QSA_KPAD as KPAD   # width of a per-row token list (the gathered kernels are built for it)

TOP_SEG = 2048     # blocks per segment of the two-stage block top-k


KEY_ROWS = 16      # query rows (decode / verify) a key-list selection goes to the sparse block kernels with; prompt chunks have their own routes


class DenseAllow:
    """a dense [T, S] bool allow mask (rows = the pass's queries, S = every cached key, causality included): attn_gqa reads it like a tree mask"""
    def __init__(self, mask):
        self.mask = mask


class BlockRows:
    """THE block-top-k selection of T query rows, on every backend and store: top_b [T, K] block ids (any order; an id at or past the row's completed-block
    count is ignored), q_ends [T] = position + 1, P completed blocks of r keys in all. A row sees its selected completed blocks plus its open block, or every
    key below q_end while it has <= block_topk completed blocks. The gathered kernels read the ids; `mask` ([T, S], S = the live bound), `to_dense_mask` and
    `chunk_mask` (one key range at a time: the whole mask is GiBs at 190K keys) are the bool form for the others. o: the op table of ArrayQsaOps"""
    __slots__ = ("o", "top_b", "q_ends", "P", "r", "block_topk", "S", "_cc", "_mask", "_rows")

    def __init__(self, o, top_b, q_ends, P: int, r: int, block_topk=None, *, S=None, cc=None):
        self.o, self.top_b, self.q_ends, self.P, self.r = o, top_b, q_ends, int(P), int(r)
        self.block_topk, self.S = int(top_b.shape[1] if block_topk is None else block_topk), None if S is None else int(S)
        self._cc, self._mask, self._rows = cc, None, None

    @property
    def cc(self):
        """[T] completed blocks before each row"""
        if self._cc is None:
            self._cc = (self.q_ends - 1) // self.r
        return self._cc

    @property
    def mask(self):
        if self._mask is None:
            self._mask = self.chunk_mask(0, self.S)
        return self._mask

    def to_dense_mask(self, n_tot: int, device=None):
        m = self.chunk_mask(0, int(n_tot))
        return m if device is None else self.o.to(m, device)

    def chunk_mask(self, a: int, b: int):
        """bool [T, b - a]: the keys a .. b - 1. No host sync"""
        o, r, top = self.o, self.r, self.top_b
        dev = o.device_of(top)
        cc, qe, b0 = self.cc[:, None], self.q_ends[:, None], a // r
        nb = (b - 1) // r + 1 - b0
        loc = top - b0
        keep = (loc >= 0) & (loc < nb) & (top < cc)
        sel = o.put_along(o.falses((top.shape[0], nb + 1), top), o.where(keep, loc, nb), keep, 1)       # column nb collects the rejects
        j = o.arange(a, b, dev)[None, :]
        sparse = (o.take_along(sel, j // r - b0, 1) & (j < cc * r)) | ((j >= cc * r) & (j < qe))
        return o.where(cc <= self.block_topk, j < qe, sparse)

    def token_rows(self):
        """the same selection as per-row key ids (RowIndexAllow), built once"""
        if self._rows is None:
            self._rows = RowIndexAllow(rows_from_topk(self.top_b, self.q_ends, self.r, self.block_topk))
        return self._rows


def sparse_parts(ops, allow, T: int):
    """(top_p [T, N], valid_p [T, N], pos [T], k, select_tail) of a PoolRows (rows T or broadcast 1) or a list of T of them; None for
    any other selection (bool mask, RowIndexAllow, BlockRows) or rows that do not match"""
    if isinstance(allow, (list, tuple)):
        if len(allow) != T or not allow or not all(hasattr(a, "top_p") for a in allow):
            return None
        of = getattr(allow[0], "row_of", None)
        if of is not None and of[0].top_p.shape[0] == T and all(getattr(a, "row_of", None) == (of[0], t) for t, a in enumerate(allow)):
            return sparse_parts(ops, of[0], T)                                  # the rows of one selection, in order
        if len({(int(a.k), bool(a.select_tail), int(a.top_p.shape[-1])) for a in allow}) != 1:
            return None
        return (ops.concat([a.top_p.reshape(1, -1) for a in allow], 0), ops.concat([a.valid_p.reshape(1, -1) for a in allow], 0),
                ops.concat([a.pos.reshape(-1)[:1] for a in allow], 0), int(allow[0].k), bool(allow[0].select_tail))
    if not hasattr(allow, "top_p"):
        return None
    tp, vp, pos = allow.top_p, allow.valid_p, allow.pos.reshape(-1)
    if tp.ndim == 1:
        tp, vp = tp[None], vp[None]
    if tp.shape[0] != T:
        if tp.shape[0] != 1:
            return None
        tp, vp = ops.broadcast(tp, (T, tp.shape[1])), ops.broadcast(vp, (T, vp.shape[1]))
    if pos.shape[0] != T and (pos.shape[0] != 1 or T != 1):
        return None
    return tp, vp, pos, int(allow.k), bool(allow.select_tail)


def key_mask(ops, ids, ok, S: int):
    """ids [T, K] + ok [T, K] -> bool [T, S]. Padding entries (ok False, whatever their id) land in a spare column: written in place they
    would race the real key with the same id. Fixed shapes, capture-safe."""
    T, S = ids.shape[0], int(S)
    at = ops.where(ok, ids, S)
    return ops.put_along(ops.falses((T, S + 1), ids), at, at >= 0, 1)[:, :S]


class KeyAllow:
    """the DSA selection as key ids: idx [T, K] (the best keys of each row), valid [T, K] bool (False = padding), n = the keys scored.
    `mask` / `to_dense_mask` are the dense [T, n] bool form for the attentions that only read masks."""
    __slots__ = ("ids", "_idx", "_valid", "n", "_mask")

    def __init__(self, idx, valid, n, ids=None):
        self.ids, self._idx, self._valid, self.n, self._mask = ids, idx, valid, int(n), None

    @classmethod
    def of_ids(cls, ids, n):
        """from the ids a kernel wrote: int32 [T, K] ascending, then -1 = none. The attention that reads `ids` never builds idx / valid"""
        return cls(None, None, n, ids)

    @property
    def shape(self):
        """(rows, keys per row)"""
        return tuple((self._idx if self.ids is None else self.ids).shape)

    @property
    def idx(self):
        if self._idx is None:
            o = ops_of(self.ids)
            self._idx = o.clamp_min(o.cast(self.ids, o.INDEX), 0)
        return self._idx

    @property
    def valid(self):
        if self._valid is None:
            self._valid = self.ids >= 0
        return self._valid

    @property
    def mask(self):
        if self._mask is None:
            self._mask = self.to_dense_mask()
        return self._mask

    def to_dense_mask(self, n_tot=None, device=None):
        from kyojin_core.graph.mla_ops import fit_cols
        o = ops_of(self.idx)
        idx, ok = (self.idx, self.valid) if device is None else (o.to(self.idx, device), o.to(self.valid, device))
        m = key_mask(o, idx, ok, self.n)
        return m if n_tot is None else fit_cols(o, m, int(n_tot))


def row_ids(ops, flag, k: int):
    """flag [T, N] bool -> int32 [T, k]: the columns of the first k set entries of each row, ascending, -1 padded (the inverse of key_mask).
    One cumsum and one scatter, no sort."""
    T, N, k = flag.shape[0], flag.shape[1], int(k)
    rank = ops.cumsum(ops.cast(flag, "int32"), 1) - 1
    dest = ops.where(flag & (rank < k), rank, k)                      # everything else lands in the spill column k
    out = ops.broadcast(ops.arange_like(k + 1, flag) * 0 - 1, (T, k + 1))
    return ops.cast(ops.put_along(out, dest, ops.broadcast(ops.arange_like(N, flag), (T, N)), 1)[:, :k], "int32")


def block_row_ids(ops, top_p, valid_p, pos, k: int, select_tail):
    """the key rows a block selection reads, per query row: (ids [T, N * k + k], ok). top_p / valid_p [T, N] block ids of k rows, pos [T]
    the row's position. The selected blocks before the tail block, then the tail block up to pos (sparse_mla.tail_start; select_tail None: no tail,
    [T, N * k]): distinct ids, so a gather counts each key once. Device arrays only (fixed shapes, capture-safe)."""
    T, N, k = top_p.shape[0], top_p.shape[1], int(k)
    ar = ops.arange_like(k, top_p)
    t0 = pos + 1 if select_tail is None else tail_start(pos, k, select_tail)
    blk = (top_p[:, :, None] * k + ar[None, None, :]).reshape(T, N * k)
    ok = ops.broadcast(valid_p[:, :, None], (T, N, k)).reshape(T, N * k) & (blk < t0[:, None]) & (blk >= 0)
    if select_tail is None:
        return blk, ok
    tail = t0[:, None] + ar[None, :]
    return ops.concat([blk, tail], 1), ops.concat([ok, (tail <= pos[:, None]) & (tail >= 0)], 1)


def list_width(N: int, k: int, n_tot: int) -> int:
    """THE width of the per-row key lists of N selected blocks of k rows + the row's own block, among n_tot keys: a bound from the shapes alone, so
    the ids stay in a fixed-size device buffer (-1 past each row's keys) and the per-row count is only ever read by a kernel"""
    return max(1, min(int(N) * int(k) + int(k), int(n_tot)))


class PoolRows:
    """THE k-row-block selection of T query rows (k-pool indexers, QSA decode steps), on every backend: top_p [T, N] block ids, unique per row where
    valid_p [T, N] holds, pos [T] the rows' positions, the row's own tail block by sparse_mla.tail_start(select_tail) (None: no tail), n_tot = the keys
    in all (None: a captured step, the store's width). Fixed-shape device arrays, no host sync: the step kernels read the blocks, the gathered prompt
    kernels `key_lists`, every other attention `to_dense_mask`."""
    __slots__ = ("top_p", "valid_p", "pos", "k", "select_tail", "n_tot", "_lists", "row_of")

    def __init__(self, top_p, valid_p, pos, k: int, select_tail, n_tot=None, row_of=None):
        self.top_p, self.valid_p, self.pos, self.k, self.n_tot = top_p, valid_p, pos, int(k), None if n_tot is None else int(n_tot)
        self.select_tail, self._lists, self.row_of = None if select_tail is None else bool(select_tail), None, row_of      # (the rows it was cut from, its row)

    def _ids(self, o, n_tot: int):
        ids, ok = block_row_ids(o, self.top_p, self.valid_p, self.pos.reshape(-1), self.k, self.select_tail)
        return ids, ok & (ids < n_tot)

    def rows(self) -> list:
        """one selection per query row"""
        return [PoolRows(self.top_p[t:t + 1], self.valid_p[t:t + 1], self.pos[t:t + 1], self.k, self.select_tail, self.n_tot, (self, t))
                for t in range(self.top_p.shape[0])]

    def key_lists(self):
        """(ids [T, W] int32 ascending, -1 = none; cnt [T] int32 on the device), built once. W = list_width; lazy arrays: rounded up to a multiple
        of 32, cnt None"""
        if self._lists is None:
            o, n = ops_of(self.top_p), self.n_tot
            self._lists = o.pool_key_lists(self, n) or self._sorted_lists(o, n)
        return self._lists

    def _sorted_lists(self, o, n: int):
        ids, ok = self._ids(o, n)
        s, T = o.sort(o.where(ok, ids, n), 1), ids.shape[0]
        if o.TRACES:
            pad, cnt = max(32, round_up(s.shape[1], 32)) - s.shape[1], None
            s = o.concat([s, o.broadcast(o.cast_like(o.asarray([[n]]), s), (T, pad))], 1) if pad else s
        else:
            cnt = o.cast(o.cast(s != n, "int32").sum(1), "int32")
            s = s[:, :list_width(self.top_p.shape[1], self.k, n)]
        return o.contiguous(o.cast(o.where(s < n, s, -1), "int32")), cnt

    def row_width(self) -> int:
        """the most keys a row reads (a kernel choice compares it with the band): a host int from the shapes"""
        return list_width(self.top_p.shape[1], self.k, self.n_tot)

    def to_dense_mask(self, n_tot=None, device=None):
        """bool [T, n_tot]"""
        o, n = ops_of(self.top_p), self.n_tot if n_tot is None else int(n_tot)
        m = key_mask(o, *self._ids(o, n if self.n_tot is None else min(n, self.n_tot)), n)
        return m if device is None else o.to(m, device)


def key_parts(ops, allow, T: int):
    """(idx [T, W], valid [T, W]) of a selection by key ids (KeyAllow, RowIndexAllow: rows T) or a list of T one-row ones, narrower rows padded;
    None for any other selection or rows that do not match. A KeyAllow's `valid` wins over the sign of idx (its padding ids are clamped to 0)"""
    many = isinstance(allow, (list, tuple))
    parts = list(allow) if many else [allow]
    if not parts or many and len(parts) != T or not all(hasattr(a, "idx") for a in parts):
        return None
    got = []
    for a in parts:
        idx = ops.cast(a.idx, ops.INDEX)
        ok = getattr(a, "valid", None)
        got.append((idx, idx >= 0 if ok is None else ok))
        if idx.shape[0] != (1 if many else T):
            return None
    W = max(i.shape[1] for i, _ in got)

    def pad(x):
        return x if x.shape[1] == W else ops.concat([x, ops.cast(ops.broadcast(x[:, :1] * 0, (x.shape[0], W - x.shape[1])), x.dtype)], 1)
    return ops.concat([pad(i) for i, _ in got], 0), ops.concat([pad(v) for _, v in got], 0)


def top_plan(P: int, k_sel: int, T: int) -> str:
    """block top-k route: 'all' (every block selected), 'seg' (T > 8 prompt chunk, >= 4 full segments: per-segment top-k then top-k of the union), 'plain'"""
    if k_sel >= P:
        return "all"
    return "seg" if T > 8 and P // TOP_SEG >= 4 and k_sel < TOP_SEG else "plain"


def block_scores(ops, qn, blk, cc, hd, ids=None):
    """[T, P] fp32 scores of the block keys blk [P, hd] (or [T, P, hd]: one set per row) for the query rows qn [T, H, hd], -inf on the blocks not complete
    at each row (cc [T, 1]); ids = the block ids 0 .. P - 1 when the caller holds them"""
    ids = ops.arange(0, blk.shape[-2], ops.device_of(blk)) if ids is None else ids
    dots = ops.einsum("thd,pd->thp" if blk.ndim == 2 else "thd,tpd->thp", qn, blk)
    return ops.where(ids[None, :] < cc, ops.clamp_min(dots, 0.0).sum(1) / (hd ** 0.5), -math.inf)


def top_ids(ops, sc, k_sel):
    """Indices [T, k_sel] of the k_sel best blocks per row of the scores sc [T, P]. T > 8 (prompt chunk): the top-k is two-stage (per-segment top-k, then
    top-k of the union: same set as the global top-k, cheaper than one argpartition over P). T <= 8 keeps the plain path."""
    (T, P), dev = sc.shape, ops.device_of(sc)
    plan = top_plan(P, k_sel, T)
    if plan == "all":
        return ops.broadcast(ops.arange(0, P, dev), (T, P))
    if plan == "seg":
        seg = TOP_SEG
        n = P // seg
        body = sc[:, :n * seg].reshape(T, n, seg)
        i1 = ops.top_any(body, k_sel)
        v1 = ops.take_along(body, i1, -1)
        g = (i1 + (ops.arange(0, n, dev) * seg)[None, :, None]).reshape(T, n * k_sel)
        v1 = v1.reshape(T, n * k_sel)
        if P > n * seg:
            tv = sc[:, n * seg:]
            v1 = ops.concat([v1, tv], 1)
            g = ops.concat([g, ops.broadcast(ops.arange(n * seg, P, dev)[None, :], (T, P - n * seg))], 1)
        return ops.cast(ops.take_along(g, ops.top_any(v1, k_sel), 1), ops.INDEX)
    return ops.cast(ops.top_any(sc, k_sel), ops.INDEX)


class RowIndexAllow:
    """per-row visible token ids [T, KPAD] int32 (-1 padded), the block-top-k selection of every prefill row"""
    __slots__ = ("idx",)

    def __init__(self, idx):
        self.idx = idx

    def to_dense_mask(self, n_tot: int, device=None):
        j = (self.idx if device is None else self.idx.to(device)).long()
        return key_mask(get_ops("torch"), j, (j >= 0) & (j < n_tot), n_tot)


def rows_from_topk(top_b, q_ends, r: int, block_topk: int):
    """The visible set of BlockRows as key ids: rows with cc <= block_topk see [0, qe); the others see the selected blocks < cc (r tokens each) and the tail
    [cc*r, qe). top_b [T, block_topk] block ids, q_ends [T] (position + 1). Returns [T, KPAD] int32. One Triton launch on a GPU (no host sync), else rows_from_topk_ref."""
    if caps.on_accel(top_b) and caps.on_accel(q_ends) and top_b.ndim == 2 and top_b.shape[1] * r + r <= KPAD:
        try:
            from kyojin_core.backends.triton_qsa_rows import rows_from_topk as _gpu
        except ImportError:                                           # no kernel here (CPU / Mac)
            _gpu = None
        if _gpu is not None:
            return _gpu(top_b.contiguous(), q_ends.contiguous(), r, block_topk, KPAD)
    return rows_from_topk_ref(top_b, q_ends, r, block_topk)


def rows_from_topk_ref(top_b, q_ends, r: int, block_topk: int):
    """reference of rows_from_topk over the op table (tests, CPU); no host sync"""
    o = get_ops("torch")
    T = top_b.shape[0]
    cc = ((q_ends - 1) // r)[:, None]
    qe = q_ends[:, None]
    ar = o.arange_like(r, top_b)
    sel = (o.cast(top_b, "int64") * r)[:, :, None] + ar
    ok = (o.broadcast((top_b < cc)[:, :, None], sel.shape) & (sel < qe[:, :, None])).flatten(1)
    tail = cc * r + ar
    tok = o.concat([sel.flatten(1), tail], 1)
    ok = o.concat([ok, tail < qe], 1)
    pad = o.broadcast(o.arange_like(1, tok) - 1, (T, KPAD - tok.shape[1]))             # -1 up to the kernel width
    out = o.concat([o.where(ok, tok, -1), pad], 1)
    j = o.arange_like(KPAD, tok)[None, :]
    return o.cast(o.where(cc <= block_topk, o.where(j < qe, j, -1), out), "int32")     # short rows see every key [0, qe)
