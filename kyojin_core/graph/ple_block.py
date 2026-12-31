"""PLE n-gram block over an op table (`ops`): token-tail state, host / device row hashing, gated key / value mix + dilated depthwise
conv over the hyper-connection streams. Every backend and both the per-session and batched passes share one body: `be` supplies `linear`,
the op table the arrays, the step's rows and the conv history (ArrayPleOps: the immutable-array defaults)."""
from __future__ import annotations

from typing import Any

import numpy as np

from kyojin_core.engine.batch_decode_ops import tok_ints
from kyojin_core.engine.ngram_hash import ple_advance
from kyojin_core.graph.arena import ArenaStates
from kyojin_core.graph.hc_swa_ops import KEEP_ROWS
from kyojin_core.spec.state_iface import tap_put, tap_take, taps_on
from kyojin_core.weights.pack_ops import ring_states


class FixedPleState(dict):
    """PLE state (token tail on the host, conv tail as an array of a fixed shape): safe for a compiled step (the host part is fed as program inputs).
    A pipelined plain step (device rows, `_ple_dev`) advances the token tail on the DEVICE (`dtoks`, `ahead` steps not yet on the host): every read of the
    host tail (`toks`, `ntok`) first brings it back, so the host paths (verify, snapshots, rewinds) see the current state.
    The backend subclass supplies `ops`."""
    fixed = True
    # moved by the host between two runs of ONE program, or read from the shared weights: no program is traced from them (decode_plan.state_sig)
    host_only = frozenset({"toks", "ntok", "_hash", "_ahead", "_last"})
    ops: Any = None

    def __init__(self, spec=None):
        super().__init__()
        self.spec = spec or {}
        self._ahead = 0
        self._last = 1

    def flush(self):
        a = self._ahead
        if not a:
            return
        self._ahead = 0
        dt = np.asarray(dict.__getitem__(self, "dtoks")).astype(np.int64).reshape(-1)
        v = self._dev_len - KEEP_ROWS + self._last                         # what a host step of the same rows leaves: ngram_size - 1 context + the new rows (eos-padded at a start)
        dict.__setitem__(self, "toks", dt[len(dt) - v:].copy())
        dict.__setitem__(self, "ntok", int(dict.get(self, "ntok", 0)) + a)

    def __getitem__(self, k):
        if self._ahead and k in ("toks", "ntok"):
            self.flush()
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if self._ahead and k in ("toks", "ntok"):
            self.flush()
        return dict.get(self, k, default)

    def clear(self):
        self._ahead = 0
        dict.clear(self)

    def dev_init(self, ngram_size, eos):
        """allocate the device token tail (ngram_size - 1 + KEEP_ROWS ids), present from the first compiled program on so every program sees the same state tree"""
        self._dev_len = int(ngram_size) - 1 + KEEP_ROWS
        self._dev_eos = int(eos)
        dict.__setitem__(self, "dtoks", self.ops.asarray(np.full(self._dev_len, int(eos), np.int32)))

    def dev_begin(self):
        """before a device-rows step: the device tail = the host tail when the host is current (a pipeline start); mid-pipeline the device tail stays"""
        if self._ahead:
            return
        L = self._dev_len
        h = dict.get(self, "toks")
        h = np.zeros(0, dtype=np.int64) if h is None else np.asarray(h, dtype=np.int64).reshape(-1)[-L:]
        dict.__setitem__(self, "dtoks", self.ops.asarray(np.concatenate([np.full(L - len(h), self._dev_eos, dtype=np.int64), h]).astype(np.int32)))

    def dev_launched(self, rows=1):
        self._ahead += rows
        self._last = rows


def hash_consts(state, *consts) -> tuple:
    """host int64 copies of the hash constants, kept in the state: a round does no array sync for them"""
    c = state.get("_hash")
    if c is None:
        c = state["_hash"] = tuple(np.asarray(tok_ints(a), dtype=np.int64) for a in consts)
    return c


def hash_ids(ops, tls, tok, *, ngram_size, heads_per_ngram, eos, mult, sizes, offs):
    """the device twin of ple_ids_np (same reference hash, int64 ops): tails [N, L], new int32 tokens [N, T] -> (row ids [N, T, heads], new tails)"""
    (N, T), dev, i64 = tok.shape, ops.device_of(tok), lambda a: ops.cast(a, "int64")
    ctx = int(ngram_size) - 1
    L = ctx + T
    hist = i64(ops.concat([tls[:, tls.shape[1] - ctx:], tok], 1))
    new_tls = ops.concat([tls, tok], 1)[:, -int(tls.shape[1]):]
    pos = i64(ops.arange(0, L, dev))[None, :]
    last_eos = ops.cummax(ops.where(hist == int(eos), pos, -1), 1)
    seg = pos - (ops.concat([ops.broadcast(pos[:, :1] - 1, (N, 1)), last_eos[:, :-1]], 1) + 1)
    sh = [hist]
    for k in range(1, int(ngram_size)):
        sh.append(ops.where((seg >= k) & ((pos - k) >= 0), hist[:, ops.clamp_min(pos[0] - k, 0)], int(eos)))
    mult, sizes, offs = (i64(ops.to(a if ops.is_tensor(a) else ops.asarray(a), dev)).reshape(-1) for a in (mult, sizes, offs))
    blocks = []
    for ng in range(2, int(ngram_size) + 1):
        a, b = (ng - 2) * int(heads_per_ngram), (ng - 1) * int(heads_per_ngram)
        mixed = sh[0] * mult[0]
        for i in range(1, ng):
            mixed = mixed ^ (sh[i] * mult[i])
        blocks.append(mixed[:, :, None] % sizes[None, None, a:b] + offs[None, None, a:b])
    return ops.concat(blocks, -1)[:, L - T:, :], new_tls


def ple_rows_dev(ops, states, tokens, *, table, ngram_size, heads_per_ngram, eos, mult, sizes, offs):
    """a pipelined step of N sessions x T rows: hash `tokens` from the device token tails, advance them, gather the rows from the device-resident
    table -> f32 [N * T, heads, row_dim]"""
    tls = ops.stack([dict.__getitem__(st, "dtoks") for st in states], 0)      # [N, L_dev]
    ids, new = hash_ids(ops, tls, ops.cast(tokens.reshape(len(states), -1), "int32"), ngram_size=ngram_size, heads_per_ngram=heads_per_ngram, eos=eos,
                        mult=mult, sizes=sizes, offs=offs)
    for r, st in enumerate(states):
        dict.__setitem__(st, "dtoks", new[r])
    return table.take_raw(ids.reshape(-1))


def host_rows(ops, states, toks, *, table, ngram_size, heads_per_ngram, eos, mult, sizes, offs):
    """advance the token tail of every session by its new tokens, hash their row ids and read all of them from the table at once
    -> (rows as read, see read_rows; every session's context + new ids)"""
    ids, hists = [], []
    for st, tok in zip(states, toks):
        c = hash_consts(st, mult, sizes, offs)
        i, hist = ple_advance(st, tok_ints(tok), dict(ngram_size=ngram_size, heads_per_ngram=heads_per_ngram, eos=int(eos), mult=c[0], sizes=c[1], offs=c[2]))
        ids.append(i.reshape(-1))
        hists.append(hist)
    return read_rows(ops, table, ids[0] if len(ids) == 1 else np.concatenate(ids)), hists


def read_rows(ops, table, ids):
    """the table rows of the flat `ids`, session-major [rows * heads, W]: floats, or the int16 trellis rings of an SSD table"""
    if hasattr(table, "rows"):
        on_card = hasattr(table, "rows_dev") and ops.on_card()
        return table.rows_dev(ids, ops.device) if on_card else table.rows(ids)
    if hasattr(table, "read"):
        return np.ascontiguousarray(table.read(ids)["weight"]).view(np.int16)
    return ops.gather(table, ops.as_long(ids, ops.device_of(table)), 0)


def kept(ops, state, key, w, dtype):
    """a weight in the block's dtype on its device: cast once into `state` by an eager framework (a captured step holds its address), per call in a trace"""
    if ops.TRACES:
        return ops.cast(w, dtype)
    c = state.get(key)
    if c is None or ops.device_of(c) != ops.device or c.dtype != dtype:
        c = state[key] = ops.contiguous(ops.cast(ops.to(w, ops.device), dtype))
    return c


def float_rows(ops, rows, T, heads, head_bias, state):
    """rows as read [T * heads, W] -> f32 [T, heads * row_dim]; a trellis ring (fp16 scale + words, weights/exl3_rows) decodes to codebook * scale + head bias"""
    if ops.dtype_of(rows) != "int16":
        return ops.cast(rows.reshape(T, -1), "float32")
    hb = kept(ops, state, "_dev_hb", head_bias, ops.dtype("float32")).reshape(heads, -1)
    cb, dim = ops.codebook(), hb.shape[1]
    y = ops.trellis_fused(rows, cb, hb, T)
    if y is None:
        ids, scales = ring_states(ops, rows, (rows.shape[1] - 1) * 16 // dim)
        y = (ops.cast(cb[ids], "float32") * ops.cast(scales, "float32")[:, None]).reshape(T, heads, dim) + hb[None]
    return y.reshape(T, heads * dim)


def stage_round(ops, sites, cache=None):
    """THE host read of a round's rows, before its step: sites[i] = HostRows.hash_ple of session i, [(state, table, ids [T, heads])] -> {id(state): its staged rows}.
    cache (the round's staging buffers): sessions of one token each on one table, whatever its format, share one read and one copy. None: a read per session, the requests
    HostRows.read_ahead made lane by lane (a table serves a pending read by its exact ids)."""
    out = {}
    for group, ids in _shared_reads(sites, cache):
        states, tables, _ = zip(*group)
        if ids is not None:
            staged = ops.stage_many(states, read_rows(ops, tables[0], ids), tables[0], cache)
        else:
            staged = [ops.stage_ahead(st, len(i), read_rows(ops, t, i.reshape(-1))) for st, t, i in group]
        out.update(zip(map(id, states), staged))
    return out


def _shared_reads(sites, cache):
    """the reads of a round: (sites of one read, their ids in one array), or (sites, None) = a read each"""
    one = cache is not None and len({len(s) for s in sites}) == 1 and all(len(ids) == 1 for s in sites for _, _, ids in s)
    for group in zip(*sites) if one else ([x] for s in sites for x in s):
        shared = one and all(t is group[0][1] for _, t, _ in group)
        yield group, np.concatenate([i.reshape(-1) for _, _, i in group]) if shared else None


def begin_round(sites, cache=None):
    """start the reads of stage_round(ops, sites, cache) without waiting for the drive, for the tables that can (SsdRowTable.begin)"""
    for group, ids in _shared_reads(sites, cache):
        for _, t, i in group if ids is None else [(None, group[0][1], ids)]:
            if hasattr(t, "begin"):
                t.begin(i.reshape(-1))


def ple_feed(ops, sites):
    """stage_round as program inputs of a compiled step: the rows of every (session, node), in the order of `sites`: f32 [T, heads * row_dim], or trellis
    rings as stored, int16 [T * heads, W]: the step decodes them, it has their head bias (step_rows)"""
    staged = stage_round(ops, sites)
    rows = [(staged[id(st)], ids) for s in sites for st, _, ids in s]
    return [r if ops.dtype_of(r) == "int16" else float_rows(ops, r, len(ids), ids.shape[1], None, None) for r, ids in rows]


def step_rows(be, ops, states, tokens, T, *, head_bias, **hp):
    """the n-gram rows [N * T, R] of a step of N sessions x T rows: hashed and gathered on the device (pipelined step), staged before the step, or
    read here (one session; None for several = per session)"""
    N, heads = len(states), (int(hp["ngram_size"]) - 1) * int(hp["heads_per_ngram"])
    if getattr(be, "_ple_dev", False) and all("dtoks" in st for st in states):
        rows = ple_rows_dev(ops, states, tokens, **hp)
    else:
        rows = ops.staged(be, states, T)
        if rows is None and N > 1:
            return None
        if rows is None:
            ht = getattr(be, "_host_tokens", None)
            rows, (hist,) = host_rows(ops, states, [ht if (ht is not None and len(ht) == T) else tokens], **hp)
            rows = ops.stage(states[0], T, rows)
            if taps_on(ops, rows):                                                 # marks: the n-gram context after row r (the conv rows: _mix)
                ctx = int(hp["ngram_size"]) - 1
                states[0]["_tap_ok"] = 1
                states[0]["_ple_taps"] = [(mk, r, hist[r:r + ctx].copy()) for mk, r in tap_take(states[0], T)]
    return float_rows(ops, rows, N * T, heads, head_bias, states[0])


def gate(ops, linear, x, rows, *, eps, key, value, norm_key, norm_query, norm_conv):
    """row-wise part of the PLE mix, x [NT, n, D], rows [NT, R]: the gated value gv and its normed conv input nv, both [NT, n * D] in x's dtype"""
    NT, n, D = x.shape
    f32 = "float32"

    def grms(t, w):
        tf = ops.cast(t.reshape(NT, n, D), f32)
        return ops.cast((ops.rms(tf, eps) * (1.0 + ops.cast(w.reshape(n, D), f32))).reshape(NT, n * D), x.dtype)

    ks = ops.cast(grms(linear(rows, weight=key), norm_key).reshape(NT, n, D), f32)
    vs = ops.cast(linear(rows, weight=value), f32)
    qs = ops.cast(grms(x.reshape(NT, n * D), norm_query).reshape(NT, n, D), f32)
    g = ops.ssum(ks * qs) / (D ** 0.5)
    g = ops.sign(g) * ops.sqrt(ops.clamp_min(abs(g), 1e-6))
    gv = ops.cast((ops.sigmoid(g) * vs[:, None, :]).reshape(NT, n * D), x.dtype)
    return gv, grms(gv, norm_conv)


class ArrayPleOps:
    """the PLE primitives of immutable arrays, mixed into an op table: the conv history is a new array per step and keeps KEEP_ROWS extra rows, rows read
    before a step are its program inputs. An in-place backend overrides them."""
    conv_spare = KEEP_ROWS

    def on_card(self) -> bool:
        """are host-side row tables decoded on the device of the step"""
        return False

    def staged(self, be, states, T):
        """the rows read before this step (session-major), or None"""
        pr = getattr(be, "_ple_rows", None)                                   # compiled step: the Stepper read them on the host
        if pr is None or any(id(st) not in pr for st in states):
            return None
        return pr[id(states[0])] if len(states) == 1 else self.concat([pr[id(st)] for st in states], 0)

    def stage(self, state, T, rows):
        """rows as read -> an array of the step"""
        return rows if self.is_tensor(rows) else self.asarray(np.asarray(rows, None if rows.dtype == np.int16 else np.float32))

    def stage_ahead(self, state, T, rows):
        """`stage` before the step runs (stage_round)"""
        return self.stage(state, T, rows)

    def trellis_fused(self, rows, cb, hb, T):
        """one kernel for the trellis decode; None = not available"""
        return None

    def conv_silu(self, seq, w, dil, T):
        """silu (fp32) of the dilated depthwise conv: seq [N, st + T, C], w [C, K] -> [N, T, C] in seq's dtype"""
        y = seq[:, 0:T, :] * w[None, None, :, 0]
        for j in range(1, w.shape[1]):
            y = y + seq[:, j * dil:j * dil + T, :] * w[None, None, :, j]
        y = self.cast(y, "float32")
        return self.cast(self.sigmoid(y) * y, seq.dtype)

    def conv_fused(self, x, gv, nv, hist, w, dil):
        """one kernel for x + gv + silu(conv) of a long chunk (advances `hist` in place); None = not available"""
        return None


def _mix(be, ops, x, rows, states, *, T, eps, ngram_size, conv_k, key, value, norm_key, norm_query, norm_conv, conv1d):
    """gated mix + conv of N = len(states) sessions of T rows: x [N*T, n, D], rows [N*T, R] -> out; advances every state["conv"].
    One session also serves its snapshot marks ("_ple_taps": the history after row r) and per-row rewind records ("_crec")."""
    NT, n, D = x.shape
    N, C = len(states), n * D
    gv, nv = gate(ops, be.linear, x, rows, eps=eps, key=key, value=value, norm_key=norm_key, norm_query=norm_query, norm_conv=norm_conv)
    nv = nv.reshape(N, T, C)
    dil, K = int(ngram_size), int(conv_k)
    st = (K - 1) * dil
    keep = st + ops.conv_spare
    chs = [ops.zeros((keep, C), nv.dtype, ops.device) if s.get("conv") is None else ops.to(s["conv"], ops.device_of(nv)) for s in states]   # to: a history restored on the host
    w = kept(ops, states[0], "_dev_wc", conv1d, nv.dtype).reshape(C, K)
    if N == 1:
        for mk, rr, tk in states[0].pop("_ple_taps", None) or ():
            cv = nv[0][rr - st:rr] if rr >= st else ops.concat([chs[0][chs[0].shape[0] - st + rr:], nv[0][:rr]], 0)
            tap_put(states[0], mk, {"toks": tk, "conv": ops.own_copy(ops.cast(cv, chs[0].dtype))})
        y = ops.conv_fused(x.reshape(T, C), gv, nv[0], chs[0], w, dil)
        if y is not None:
            states[0]["conv"] = chs[0]
            return y.reshape(NT, n, D)
    full = ops.concat([chs[0][None] if N == 1 else ops.stack(chs, 0), nv], 1)
    seq = full[:, keep - st:, :]
    if N == 1 and st and 2 <= T <= 8 and "_crec" in states[0] and states[0]["_crec"].shape[0] >= T:
        for t in range(T - 1):
            states[0]["_crec"][t] = seq[0, t + 1:t + 1 + st]
    y = ops.conv_silu(seq, w, dil, T)
    for s, conv in zip(states, ops.overwrite(chs, full[:, T:, :])):                         # the last `keep` rows of (history, new rows)
        s["conv"] = conv
    return x + (gv + y.reshape(NT, C)).reshape(NT, n, D)


def ple_ngram(be, ops, x, tokens, *, hc, eps, ngram_size, heads_per_ngram, eos_token_id, conv_k, key, value, norm_key, norm_query, norm_conv, conv1d,
              head_bias=None, head_offsets=None, head_vocab_sizes=None, layer_multipliers=None, table=None, state=None):
    T = x.shape[0]
    if T == 0:
        return x
    rows = step_rows(be, ops, [state], tokens, T, table=table, ngram_size=ngram_size, heads_per_ngram=heads_per_ngram, eos=eos_token_id,
                     mult=layer_multipliers, sizes=head_vocab_sizes, offs=head_offsets, head_bias=head_bias)
    return _mix(be, ops, x, ops.cast(rows, x.dtype), [state], T=T, eps=eps, ngram_size=ngram_size, conv_k=conv_k,
                key=key, value=value, norm_key=norm_key, norm_query=norm_query, norm_conv=norm_conv, conv1d=conv1d)


def ple_ngram_batch(be, ops, x, tokens, *, states, rows, hc, eps, ngram_size, heads_per_ngram, eos_token_id, conv_k, key, value, norm_key, norm_query,
                    norm_conv, conv1d, head_bias=None, head_offsets=None, head_vocab_sizes=None, layer_multipliers=None, table=None):
    """ple_ngram over N sessions x `rows` rows in ONE pass (one row fetch, single key / value projections, batched grms + dilated depthwise
    conv). None = per-session ple_ngram() fallback."""
    N, T = len(states), int(rows)
    if isinstance(states, ArenaStates):
        heads = (int(ngram_size) - 1) * int(heads_per_ngram)
        rows_f = ops.cast(float_rows(ops, states.staged, N * T, heads, head_bias, states.t), x.dtype)
        return arena_mix(be, ops, x, rows_f, states, T=T, eps=eps, ngram_size=ngram_size, conv_k=conv_k,
                         key=key, value=value, norm_key=norm_key, norm_query=norm_query, norm_conv=norm_conv, conv1d=conv1d)
    if N < 2 or T <= 0 or x.ndim != 3 or x.shape[0] != N * T:
        return None
    rows_f = step_rows(be, ops, states, tokens, T, table=table, ngram_size=ngram_size, heads_per_ngram=heads_per_ngram, eos=eos_token_id,
                       mult=layer_multipliers, sizes=head_vocab_sizes, offs=head_offsets, head_bias=head_bias)
    if rows_f is None:
        return None
    return _mix(be, ops, x, ops.cast(rows_f, x.dtype), states, T=T, eps=eps, ngram_size=ngram_size, conv_k=conv_k,
                key=key, value=value, norm_key=norm_key, norm_query=norm_query, norm_conv=norm_conv, conv1d=conv1d)


def arena_mix(be, ops, x, rows, A, *, T, eps, ngram_size, conv_k, key, value, norm_key, norm_query, norm_conv, conv1d):
    """_mix of the slot arena's rows: the conv histories are one tensor [slots, keep, C] read and written through the slot table"""
    NT, n, D = x.shape
    gv, nv = gate(ops, be.linear, x, rows, eps=eps, key=key, value=value, norm_key=norm_key, norm_query=norm_query, norm_conv=norm_conv)
    hist = A.take("conv")
    st, keep = (int(conv_k) - 1) * int(ngram_size), hist.shape[1]
    full = ops.concat([hist, nv.reshape(NT // T, T, n * D)], 1)
    w = kept(ops, A.t, "_dev_wc", conv1d, nv.dtype).reshape(n * D, int(conv_k))
    seq = full[:, keep - st:, :]
    if "_crec" in A.t:                                            # a verify: the history after every row but the last, in the slot (the rewind)
        for t in range(T - 1):
            A.record("_crec", t, seq[:, t + 1:t + 1 + st])
    y = ops.conv_silu(seq, w, int(ngram_size), T)
    A.put("conv", full[:, T:, :])
    return x + (gv + y.reshape(NT, n * D)).reshape(NT, n, D)


class PleBlocks:
    """the entries of the block. Hook: ple_ops(x), the op table (OpTable + ArrayPleOps + the backend's launches) of a step on x"""

    def ple_ngram(self, x, tokens, **kw):
        return ple_ngram(self, self.ple_ops(x), x, tokens, **kw)

    def ple_ngram_batch(self, x, tokens, **kw):
        """N sessions x `rows` rows (graph.batch.run_batch); None = the per-session loop"""
        return ple_ngram_batch(self, self.ple_ops(x), x, tokens, **kw)

    ple_ngram_batch.compile_safe = True
    ple_ngram_batch.arena = True
    ple_ngram_batch.arena_verify = lambda be: True
