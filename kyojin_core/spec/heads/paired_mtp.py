# SPDX-License-Identifier: MIT
"""The paired MTP drafter, written ONCE: a trunk MTP layer fed (token, tap row) pairs, its draft chain and the rewind of the chain's KV rows.

Pair j = (ids[j + TOKEN_SHIFT], pend row j) at position j: TOKEN_SHIFT 0 pairs (tok_j, h_{j-1}) (nextn layers: h_{-1} = 0 is the first
pending row), 1 pairs (tok_{j+1}, h_j) (a layer that reads the row predicting the token). `pend` = tap rows not yet paired, `mv` = pairs
committed to the layer's KV. A drafter supplies OPS ("mlx" | "torch"), its head and KV (_on: mtp_head, one call for every pass: head.lanes) and _mtp_fill.

ResumableMtp continues a cached prefix from kept taps (head hooks: _kv_why / _rewind_to / _block_ok / _rewind_block / _set_committed); SlotMtp adds
prefix marks, the clone into another slot (_copy_head) and the round's pairs as one block (pending).

One propose (_take the pending pairs, _draft them) and one round body (_run_chain: fill, chain, rows taken back), eager or captured. A captured head (CapturedMtp) makes _draft one graph; its head runner supplies
_graph_env / _can_graph_rows. ConfStages is the confidence surface: one open chain, eager or as graphs
(CapturedConf, with the warm-up); BatchMTPDraft is the round of N drafters, eager or captured. MtpDrafter keeps its KV in an Executor's state, spec/heads/head_prefix.HeadKv in the head."""
from __future__ import annotations

import contextlib
import sys
import time
from math import lcm
from types import SimpleNamespace
from typing import Any

from kyojin_core.backends import caps
from kyojin_core.engine.graph_decode_ops import fix_state_n
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.verify_ahead import accepted_path
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import head_ops as HO, tree
from kyojin_core.spec.drafters import Drafter
from kyojin_core.spec.heads.head_prefix import MARKS_KEEP, KvRewind, pool_scratch
from kyojin_core.spec.state_iface import clone_prefix, reset_states, restore_states, rewind_states, snapshot_states, verify_pass
from kyojin_core.spec.tap_prompt import TapPromptState


def spec_depth(depth, default) -> int:
    """the draft depth of a head: the caller's, else KYOJIN's spec_depth, else the head kind's default"""
    return int(depth or _flags.value("spec_depth") or default)


def tap_rows(default: int) -> int:
    """rows of verified taps a drafter keeps for a prefix-hit resume: reach back 4096 rows instead of a head's 256 / 512. A hit below the live end of
    the previous request (a bench rep, a sibling turn: cached = 150-300 rows behind its end, the prefix cache snapshots at chunk points) otherwise finds the tap of
    row cached-1 already dropped and the whole request decodes plain. Exact: the same bit-exact resume, only more rows held (by reference, ~D x 2 bytes each).
    Never below the built-in window."""
    return max(int(default), 4096)


def pooled_block_rows(states) -> int:
    """rows per pooled block of a head's indexer states (k-pool group, QSA block ratio; lcm when both): a state rewound to a multiple of it has no
    partial block to lose, its pooled rows below stay valid (never rewritten). 0 = the head has no such state"""
    B = 1
    for st in states.values():
        if not isinstance(st, dict):
            continue
        for key in ("gt_buf", "tail_k"):
            if getattr(st.get(key), "shape", None) is not None:
                B = lcm(B, int(st[key].shape[0]))
    return B if B > 1 else 0


WARMUP_MAX_STEPS = 32


def settle_warmup(step, live, what, limit=None, first=False):
    """run step() until live() (-> the GraphFn now in charge, or None = eager chain) has settled, at most `limit` (WARMUP_MAX_STEPS) times: a handle
    that never replays (stale key, eager-only path) used to spin warm-up forever. On the bound: one WARN, and the key is marked eager-only. -> settled"""
    limit = WARMUP_MAX_STEPS if limit is None else limit
    for i in range(limit):
        gf = live()
        if gf is not None and gf.settled():
            return True
        if gf is None and not (first and i == 0):
            return True
        step()
    gf = live()
    if gf is None or gf.settled():
        return True
    print("[warmup] WARN: %s not settled after %d steps; eager for this key" % (what, limit), file=sys.stderr, flush=True)
    gf._eager_keys.add(gf.key_fn())
    return False


# ---- the batch's row packing --------------------------------------------------------------------------------------------------------
def pad_rows(o, pend, R: int) -> list:
    """every session's pending hidden rows padded to R by repeating its last one (the batched draft has one shape); pend: (toks, H [R_i, D], P0)"""
    return [H if int(H.shape[0]) == R else o.concat([H] + [H[-1:]] * (R - int(H.shape[0])), 0) for _, H, _ in pend]


def pack_batch_mtp_indices(pend, R: int, C: int, *, total_slots: int | None = None, contig: bool = False):
    """padded `(toks, pos, posc, ridx)` index lists of a batch / arena draft of the sessions' pending() (pure Python)"""
    n = len(pend)
    B = n if total_slots is None else int(total_slots)
    toks: list[int] = []
    pos: list[int] = []
    posc: list[list[int]] = [[0] * B for _ in range(C)]
    ridx: list[int] = []
    for i, (tk, H, P0) in enumerate(pend):
        r = int(H.shape[0])
        toks += list(tk) + [tk[-1]] * (R - r)
        pos += list(range(P0, P0 + R)) if contig else list(range(P0, P0 + r)) + [P0 + r - 1] * (R - r)
        if contig:
            ridx.append(i * R + r - 1)
        for s in range(C):
            posc[s][i] = P0 + r + s
    if B > n:
        toks += [0] * ((B - n) * R)
        pos += [0] * ((B - n) * R)
    return toks, pos, posc, ridx


class PairedMtp:
    OPS = "torch"
    TOKEN_SHIFT = 0
    KV_APPENDS = True                                            # the KV grows by the rows a pass feeds; False: position-indexed, rows past the committed length are scratch
    ids: list
    pend: list
    mv: int
    stats: Any = None                                            # {"calls", "drafted"} of a drafter that counts
    head: Any
    ex: Any

    # ---- layer hooks ----
    def _on(self) -> tuple:
        """(the head, what holds this drafter's KV in it: its Executor, or a head that keeps its own)"""
        return self.head, self.ex

    def _mtp_state(self) -> dict:
        return self.ex.state

    def _mtp_fill(self, toks, h, pos0: int) -> None:
        """commit pairs whose layer output is dropped"""
        raise NotImplementedError

    def _body_begin(self, n: int) -> None:
        """a pass that starts at row n of the layer's KV (a graph body starts at 0, its positions are inputs)"""

    def _settle(self) -> None:
        """evaluate the layer's state after a chain"""

    def _close(self) -> None:
        """drop an open conf chain (ConfStages)"""

    def _batch_capturable(self) -> bool:
        """may this lane of a KV that appends draft in a captured batched chain (BatchMTPDraft)?"""
        return False

    # ---- pairing ----
    def _reset_pairs(self, ids) -> None:
        self.ids, self.pend, self.mv = [int(t) for t in ids], [], 0

    def _pend_cat(self):
        if not self.pend:
            return None
        return self.pend[0] if len(self.pend) == 1 else get_ops(self.OPS).concat(self.pend, 0)

    def _ready(self):
        """(n, rows) when every pending row has its token (the last one = the token being verified), else (0, None)"""
        rows = self._pend_cat()
        if rows is None:
            return 0, None
        n = int(rows.shape[0])
        return (n, rows) if n > 0 and self.mv + n + self.TOKEN_SHIFT == len(self.ids) else (0, None)

    def _toks(self, n: int) -> list:
        a = self.mv + self.TOKEN_SHIFT
        return self.ids[a:a + n]

    def _consume(self, n: int, rows):
        """take the first n pending pairs off the queue: they are the layer's now -> (tokens, their tap rows, the first position)"""
        out = self._toks(n), rows[:n], self.mv
        self.mv += n
        self.pend = [rows[n:]] if int(rows.shape[0]) > n else []
        return out

    def _queue(self, taps) -> None:
        """append the tap rows of `taps` to pend"""
        self.pend.append(taps)

    def feed(self, taps, pos0: int | None = None) -> None:
        if taps is None or int(taps.shape[0]) <= 0:
            return
        self._queue(taps)
        if pos0 is not None:                                     # prompt ingestion, chunk by chunk
            self._absorb()

    def push(self, toks) -> None:
        self.ids.extend(int(t) for t in toks)

    def _absorb(self, keep: int = 1) -> None:
        """prompt ingestion: commit every pair whose token is known but the last `keep` pending rows. 1: the state after a chunk is the prompt state
        of its end (the prefix cache keeps it)"""
        rows = self._pend_cat()
        if rows is None:
            return
        n = min(int(rows.shape[0]) - keep, len(self.ids) - self.TOKEN_SHIFT - self.mv)
        if n > 0:
            self._mtp_fill(self._toks(n), rows[:n], self.mv)
            self._consume(n, rows)
        else:
            self.pend = [rows]

    def _before_absorb(self, rows) -> None:
        """hook: the pending rows are about to be committed"""

    def _pay(self, bound: int) -> int:
        """a queue longer than `bound` rows: commit every pair but the last now -> the pairs committed"""
        rows = self._pend_cat()
        if rows is None or int(rows.shape[0]) <= bound:
            return 0
        mv = self.mv
        self._before_absorb(rows)
        if get_ops(self.OPS).TRACES:
            self._pay_pieces(rows, bound)
        else:
            self._absorb()
        return self.mv - mv

    def _pay_pieces(self, rows, bound: int) -> None:
        """a backend that builds its kernels per row count: the backlog in power-of-two pieces, `bound` rows or fewer left to the next draft. A plain
        stretch may leave any number of rows, and each new count built 10-14 kernels (100-740 ms on a Mac, against 5 ms a pass once built)"""
        while (n := int(rows.shape[0])) > bound:
            known = min(n - 1, len(self.ids) - self.TOKEN_SHIFT - self.mv)
            if known <= 0:
                break
            r = 1 << (known.bit_length() - 1)
            self._mtp_fill(self._toks(r), rows[:r], self.mv)
            self._consume(r, rows)
            rows = self._pend_cat()

    # ---- the draft chain ----
    def _mtp_step(self, tok, h, pos, row=None):
        """rows (tok, h) at the positions pos, committed -> (the last row's logits [1, V], that row [1, D]); row: the index [1] of another one"""
        head, kv = self._on()
        return head.lanes([kv], tok, h, pos, row)

    def _mtp_pick(self, lg):
        """the draft token [1] of a step's logits"""
        return lg.argmax(-1)

    def _eager_args(self, toks, H, P0: int, n: int):
        """_run_chain's arguments for R pairs at P0 and n drafts, outside a graph"""
        R = len(toks)
        self._body_begin(P0)
        return toks, H, range(P0, P0 + R), range(P0 + R, P0 + R + n), n

    def _scratch(self):
        """context around the chain steps: what their rows overwrite in place is put back"""
        return contextlib.nullcontext()

    def _run_chain(self, tok, h, pos, posc, n: int, pick, restore: bool = False, hold: bool = False, row=None) -> list:
        """fill the committed pairs at `pos` (None: tok / h are the last draft and its hidden row, at posc[0]), then the chain -> mtp_chain's list.
        restore: the chain's rows leave the KV again (a graph needs none: they are scratch past its committed length); hold: they stay until
        _close, which takes them back to the length the fill left; row: the pair the chain starts from (None: the last)"""
        if pos is not None:
            first = self._mtp_step(tok, h, pos, row)
        keep = self._snapshot() if restore or hold else None
        if hold:
            self._kept = keep
        with self._scratch():
            if pos is None:
                first, posc = self._mtp_step(tok, h, posc[0:1]), posc[1:]
            out = mtp_chain(lambda t, y, j: self._mtp_step(t, y, posc[j:j + 1]), first, n, pick)
        if restore:
            get_ops(self.OPS).eval(*(d[0] for d, _ in out))                      # lazy arrays: the drafts are read before their rows go
            if n > 1:
                self._drop_chain(keep)
        return out

    def _chain_rows(self, tok, h, pos, posc, n: int, restore: bool = False):
        """the n drafts [n] of _run_chain"""
        out = self._run_chain(tok, h, pos, posc, n, lambda s: (self._mtp_pick(s),), restore)
        return get_ops(self.OPS).concat([d[0] for d, _ in out], 0)

    def _snapshot(self):
        """the layer's KV as it is, for _drop_chain"""
        return snapshot_states(self._mtp_state())

    def _drop_chain(self, snap, keep: int = 0) -> bool:
        """the chain's rows leave the layer's KV: only verified pairs stay (`keep` = the rows past the snapshot that do). False: a slot kind
        without in-place rewind, back at the snapshot"""
        st = self._mtp_state()
        if rewind_states(st, snap, keep):
            return True
        restore_states(st, snap)
        return False

    def _count(self, n: int, calls: int = 1) -> None:
        if self.stats is not None:
            self.stats["calls"] += calls
            self.stats["drafted"] += n

    def _take(self, bound: int | None = None):
        """the pairs the next draft fills, consumed: (toks, H [R, D], P0); None: not every pending row has its token. bound: a queue of more rows
        is committed first, all but its last pair"""
        n, rows = self._ready()
        if not n:
            return None
        if bound is not None and self._pay(bound):
            rows = self._pend_cat()
        else:
            self._before_absorb(rows)
        return self._consume(int(rows.shape[0]), rows)

    def _chain_len(self, k: int) -> int:
        """drafts one propose(k) computes"""
        return int(k)

    def propose(self, depth: int) -> list:
        self._close()
        if depth <= 0:
            return []
        p = self._take()
        if p is None:
            return []
        out = [int(t) for t in self._draft(*p, self._chain_len(depth)).tolist()[:int(depth)]]      # one host read of the drafts
        self._count(len(out))
        return out

    def _draft(self, toks, H, P0: int, depth: int):
        """commit the pairs, draft `depth` tokens, take the chain's rows back -> the drafts (a captured head runs one graph instead)"""
        out = self._chain_rows(*self._eager_args(toks, H, P0, int(depth)), restore=True)
        self._settle()
        return out


# ---- the captured round --------------------------------------------------------------------------------------------------------------
def draft_buffers(o, dev, R: int, C: int, D: int, dt, n_conf: int = 0, extra: int = 0, top: int = 0):
    """the fixed buffers of one captured draft graph: one device id row [tok R | pos R | posc C | extra] with its host twin, the hidden rows [R, D],
    and (n_conf) the host block the drafts and probabilities of n_conf steps are read back through"""
    pin, n = o.pinned_ok(dev), 2 * R + C + extra
    meta, hmeta = o.zeros(n, "int64", dev), o.host_zeros(n, "int64", pin)
    b = SimpleNamespace(meta=meta, hmeta=hmeta, tok=meta[:R], pos=meta[R:2 * R], posc=meta[2 * R:2 * R + C], extra=meta[2 * R + C:],
                        h=o.zeros((R, D), dt, dev), hposc=hmeta[2 * R:2 * R + C])
    if n_conf:
        b.hboth = o.host_zeros((2 + 2 * top, n_conf), "float32", pin)
    return b


def load_ids(o, b, *parts) -> None:
    """the id row of draft_buffers <- parts (tok, pos, posc, extra), in one upload"""
    b.hmeta.copy_(o.as_long([i for p in parts for i in p], None))
    b.meta.copy_(b.hmeta, non_blocking=True)


def mtp_chain(step, first, n: int, pick) -> list:
    """HO.draft_chain over a captured head: n picks from `first` = (what pick reads, the hidden row [1, D]); step(draft, hidden, j) is the same
    pair one row later -> [(pick(...) = (draft, ...), the hidden row those read)]"""
    return HO.draft_chain(lambda s: (pick(s[0]), s[1]), lambda t, s, j: step(t[0][0], s[1], j), first, n)


class CapturedMtp(PairedMtp):
    """fill + draft chain of a drafter as one captured graph per (rows, chain length): the graphs `_g` {key: (GraphFn, buffers)}, the replay of
    one round and the graph body. The head runner supplies: _graph_env, _can_graph_rows and, where its store needs them, the hooks below."""
    dev: Any
    depth: int
    D: int
    _g: dict

    # ---- head runner hooks ----
    def _graph_env(self):
        """(capacity key, the state dicts, GraphFn options) of a captured head graph"""
        raise NotImplementedError

    def _can_graph_rows(self, R: int) -> bool:
        raise NotImplementedError

    def _reserve_round(self, P0: int, R: int, k: int) -> None:
        """room for R pairs at P0 and a k chain, outside any capture"""

    def _before_replay(self, P0: int, R: int, k: int) -> None:
        """what the eager forward would have done on the host and a replay does not"""

    def _after_replay(self, P0: int, R: int, k: int) -> None:
        """the same, after: the pairs are committed, the chain rows are not"""

    # ---- the graphs ----
    def _captured(self, key, dt, R: int, C: int, body, n_conf: int = 0, extra: int = 0):
        """(graph of body(buffers), its buffers) under `key`, rebuilt when the hidden dtype changes"""
        top = tree.tops(self) if n_conf else 0
        key = (key, "tops", top) if top else key
        o, g = get_ops(self.OPS), self._g.get(key)
        if g is None or g[1].h.dtype != dt:
            b = draft_buffers(o, self.dev, R, C, self.D, dt, n_conf, extra, top)
            caps, states, kw = self._graph_env()
            g = self._g[key] = (o.graph_fn(lambda: body(b), caps, states, **kw), b)
        return g

    def _replay(self, graph, toks, H, P0: int):
        """load one round (R pairs at P0, chain positions after them) into the static buffers of graph = (gf, b) and replay it (one upload of the ids)"""
        o, (gf, b) = get_ops(self.OPS), graph
        R, C = len(toks), int(b.hposc.shape[0])
        load_ids(o, b, toks, range(P0, P0 + R), range(P0 + R, P0 + R + C))
        b.h.copy_(H)
        return gf.run()

    def _graph(self, R: int, k: int, dt):
        """(captured graph, buffers) of one fill of R pairs + the k - 1 chain"""
        def body(b):
            self._body_begin(0)
            return self._chain_rows(b.tok, b.h, b.pos, b.posc, k)
        return self._captured((R, k), dt, R, max(1, k - 1), body)

    # ---- the round ----
    def _chain_len(self, k: int) -> int:
        return min(int(k), self.depth)

    def _draft(self, toks, H, P0: int, k: int | None = None):
        k, R = self.depth if k is None else k, len(toks)
        self._reserve_round(P0, R, k)
        if not self._can_graph_rows(R):
            return super()._draft(toks, H, P0, k)
        self.hdtype = H.dtype
        self._before_replay(P0, R, k)
        d = self._replay(self._graph(R, k, H.dtype), toks, H, P0)
        self._after_replay(P0, R, k)
        return d


class ResumableMtp(PairedMtp):
    """PairedMtp of a drafter that keeps its verified trunk taps: it continues from a cached prefix by rewinding its layer and recommitting from
    them, and pays a long backlog ahead of the next draft. Row j = the trunk tap h_j; the first pending row is h_{mv + TOKEN_SHIFT - 1}.
    When a prefix hit cannot be reused (cached <= hb or prefix mismatch / missing taps), cold_resume(ids, base) restarts the head on prompt
    rows >= base in a shifted frame (head row 0 = prompt row base, stored in self.hb); subsequent turns with cached > self.hb reuse in that frame."""
    tap_window = 512                                             # trunk tap rows kept (tap_rows may keep more)
    cold_start = True                                            # a prefix hit without kept context arms in a shifted frame (cold_resume)
    hb: int = 0                                                  # head frame base: head row 0 = prompt row hb
    depth: int
    _taps: list                                                  # [(row0, [T, D])] the kept verified taps, rows ascending, by reference

    def _reset_pairs(self, ids) -> None:
        super()._reset_pairs(ids)
        self._taps = []
        self.hb = 0
        self._marks = {}                                         # pos (head coords) -> (prefix_ids, h_last [1, D])
        self.__dict__.pop("_mtaps", None)                        # pos (head coords) -> (row0, prefix_ids, taps of last pooled block)
        self.__dict__.pop("_qsnaps", None)                       # head committed len -> (prefix_ids, QSA tail_k)

    def cold_resume(self, ids, base: int) -> None:
        """Restart the head on prompt rows >= `base` in a shifted frame (head row 0 = prompt row `base`)."""
        base = int(base)
        self.reset(list(ids)[base:])
        self.hb = base

    def _frame(self, ids: list, cached: int):
        """Translate prompt-coordinate (ids, cached) into the head's frame (starting at self.hb).
        Returns (ids_local, cached_local) or None when cached is outside this frame."""
        cached, hb = int(cached), int(self.hb)
        if not hb:
            return (ids, cached) if 0 < cached < len(ids) else None
        if cached <= hb or cached >= len(ids):
            return None
        return ids[hb:], cached - hb

    def _backlog(self) -> int:
        """pending rows the next draft fills itself; a longer queue is paid ahead (absorb)"""
        return self.depth + 1

    def absorb(self) -> int:
        """a long backlog (off / cooling rounds): commit every pair but the last now, so the next draft pays only its own rows; returns the rows
        committed (0: short or nothing pending). GraphSpec calls it outside the policy's draft clock, so a probe is not charged the catch-up"""
        return self._pay(self._backlog())

    def queued(self):
        """the pending rows [R, D] when the next draft can fill them (the token of the last one is pushed), else None"""
        rows = self._pend_cat()
        if rows is None:
            return None
        self.pend = [rows]                                      # one concat per round, however often the queue is read
        return rows if self.mv + int(rows.shape[0]) + self.TOKEN_SHIFT <= len(self.ids) else None

    # ---- kept taps ----
    def _keep_taps(self, row0: int, rows) -> None:
        HO.keep_taps(self._taps, row0, rows, tap_rows(self.tap_window))

    def _row_at(self, j: int):
        """the verified tap of row j [1, D] (queued or kept; j = -1: the zero row), None = not held"""
        off = j - (self.mv + self.TOKEN_SHIFT - 1)
        if off >= 0:
            for t in self.pend:
                if off < int(t.shape[0]):
                    return t[off:off + 1].reshape(1, -1)
                off -= int(t.shape[0])
        if j >= 0:
            return HO.tap_row(self._taps, j)
        if not self._taps:
            return None
        like = self._taps[0][1]
        return get_ops(self.OPS).zeros((1, int(like.shape[-1])), like.dtype, like)

    def _rows_at(self, a: int, b: int):
        """the verified taps of rows a .. b - 1 [b - a, D], None = one of them is not held"""
        rows = [self._row_at(j) for j in range(a, b)]
        return None if any(x is None for x in rows) else get_ops(self.OPS).concat(rows, 0)

    def _own(self, t):
        return get_ops(self.OPS).own_copy(t)

    # ---- prefix reuse ----
    # The layer holds `mv` pairs; a continuation at `cached` needs cached - TOKEN_SHIFT pairs and the queued row h_{cached-1}. Exact: rewind the
    # layer in place, or commit the missing pairs from the held taps. Soft (a layer that cannot rewind that far): rewind to the last pooled-block
    # boundary (no partial block to lose) and recommit from the taps: the same state a miss builds.
    def _same_prefix(self, ids: list, cached: int) -> bool:
        return len(self.ids) >= cached and self.ids[:cached] == [int(t) for t in ids[:cached]]

    def _h_at(self, ids, cached: int):
        """h_{cached-1} [1, D] for a continuation at `cached` (head coords): a saved mark or the kept/queued verified tap of row cached - 1
        when the drafter's tokens are ids[:cached] (a row's tap depends only on the tokens up to it). None = not held."""
        mk = self.__dict__.get("_marks", {}).get(cached)
        if mk is not None and mk[0] == list(ids[:cached]):
            return mk[1]
        if cached <= 0 or not self._same_prefix(ids, cached):
            return None
        return self._row_at(cached - 1)

    def mark_prefix(self, pos: int, h_last):
        """Record the trunk's last tap hidden state at prefix length `pos` (10 KB) so a follow-up turn with a prefix hit reuses MTP KV bit-exactly."""
        pos_loc = int(pos) - int(self.hb)
        if pos_loc <= 0 or h_last is None or int(h_last.shape[0]) == 0:
            return
        if len(self.ids) < pos_loc:
            return
        marks = self.__dict__.setdefault("_marks", {})
        marks[pos_loc] = (list(self.ids[:pos_loc]), self._own(h_last[-1:].reshape(1, -1)))
        self._mark_block_taps(pos_loc)
        while len(marks) > MARKS_KEEP:
            marks.pop(next(iter(marks)))

    def _mark_block_taps(self, pos: int):
        """keep the verified taps of the last pooled block below `pos` (rows rb .. pos - 1) with the mark: the kept-tap window moves on, but a later
        prefix hit at `pos` (another request, a longer prompt) still needs them to recommit that block after the head KV / k-pool ring has moved past it (soft resume)."""
        B, S = pooled_block_rows(self._mtp_state()), self.TOKEN_SHIFT
        n = pos - S
        if B <= 0 or n <= 0:
            return
        rb = (n // B) * B + S - 1
        rows = self._rows_at(rb, pos)
        if rows is None:
            self.__dict__.get("_mtaps", {}).pop(pos, None)
            return
        mt = self.__dict__.setdefault("_mtaps", {})
        mt[pos] = (rb, list(self.ids[:pos]), self._own(rows))
        while len(mt) > MARKS_KEEP:
            mt.pop(next(iter(mt)))

    def _mark_taps_for(self, ids, cached: int, a: int):
        v = self.__dict__.get("_mtaps", {}).get(int(cached))
        if v is None or v[1] != list(ids[:cached]) or v[0] > a:
            return None
        return v[2][a - v[0]:]

    def _adopt_marks(self, src, cached: int):
        self._marks = {k: (list(v[0]), self._own(v[1])) for k, v in src.__dict__.get("_marks", {}).items() if k <= cached}
        self._taps = []

    # head hooks of the rewind (a head's own KV layout)
    def _kv_why(self, ids, cached: int, n: int):
        """why the layer's KV cannot be brought to `n` pairs in place, else None"""
        raise NotImplementedError

    def _rewind_to(self, ids, cached: int, n: int, mv_was: int) -> bool:
        """bring the layer (holding >= n pairs, `mv_was` before the missing ones were committed) to n pairs"""
        raise NotImplementedError

    def _block_ok(self, r: int) -> bool:
        return True

    def _rewind_block(self, r: int) -> bool:
        """bring the layer to the pooled-block boundary r"""
        raise NotImplementedError

    def _set_committed(self, n: int) -> None:
        """the head's own committed length, where it keeps one"""

    def _exact_refusal(self, ids: list, cached: int):
        """None if the layer can continue bit-exactly from `cached`, else why not (a short string)"""
        f = self._frame(ids, cached)
        if f is None:
            return f"cached {int(cached)} <= head frame base {int(self.hb)}" if int(self.hb) and int(cached) <= int(self.hb) else "cached out of range"
        ids, cached = f
        if not self._same_prefix(ids, cached):                   # first: a drafter never reset holds no taps to read
            return "drafter tokens differ from the prefix"
        n = cached - self.TOKEN_SHIFT
        miss = [j for j in range(min(self.mv + self.TOKEN_SHIFT - 1, cached - 1), cached - 1) if self._row_at(j) is None]
        if self._h_at(ids, cached) is None or miss:
            return f"no kept tap / mark: kept taps miss rows {(miss or [cached - 1])[:3]} (keep {self.tap_window}; tap_rows keeps more)"
        return self._kv_why(ids, cached, n)

    def _soft_plan(self, ids: list, cached: int):
        """(r, H [cached - r - TOKEN_SHIFT + 1, D]) when the layer can rewind to the pooled-block boundary r <= cached - TOKEN_SHIFT and the
        kept taps cover rows r + TOKEN_SHIFT - 1 .. cached - 1. None = no such plan (soft_why says why)."""
        self.soft_why = ""
        f = self._frame(ids, cached)
        if f is None:
            self.soft_why = f"cached {int(cached)} <= head frame base {int(self.hb)}" if int(self.hb) and int(cached) <= int(self.hb) else "cached out of range"
            return None
        ids, cached = f
        S = self.TOKEN_SHIFT
        n = cached - S
        B = pooled_block_rows(self._mtp_state())
        if B <= 0 or n <= 0:
            self.soft_why = f"no block structure / tap resume off (B={B})"
            return None
        if not self._same_prefix(ids, cached):
            self.soft_why = "drafter tokens differ from the prefix"
            return None
        r = (n // B) * B
        if self.mv < r:                                                  # the head lags (its last verified rows are still queued as taps): rewind to the boundary it does hold
            r = (self.mv // B) * B
            if r <= 0:
                self.soft_why = f"head committed only {self.mv} < first boundary"
                return None
        if not self._block_ok(r):
            return None
        a = r + S - 1
        H = self._rows_at(a, cached)
        if H is None:
            H = self._mark_taps_for(ids, cached, a)
            if H is None or int(H.shape[0]) != cached - a:
                held = [(q0, q0 + int(G.shape[0])) for q0, G in self._taps][-4:]
                queued = (self.mv, sum(int(t.shape[0]) for t in self.pend)) if self.pend else None
                self.soft_why = (f"taps missing for rows {[j for j in range(a, cached) if self._row_at(j) is None][:3]}.. of {a}..{cached - 1} "
                                 f"(drafter seq {len(self.ids)}, mn {self.mv}, kept tap ranges {held}, queued {queued})")
                return None
        return r, H

    def reuse_refusal(self, ids: list, cached: int):
        """None if the layer can continue from `cached` (exactly, or by the soft plan), else why not"""
        why = self._exact_refusal(ids, cached)
        if why is None or self._soft_plan(ids, cached) is not None:
            return None
        return f"{why}; soft resume: {self.soft_why}"

    def can_reuse_prefix(self, ids: list, cached: int) -> bool:
        return self.reuse_refusal(ids, cached) is None

    def reuse_prefix(self, ids: list, cached: int) -> bool:
        """rewind the layer to `cached` and queue h_{cached-1}, so the next draft continues the prefix
        (in the head's own frame when self.hb > 0 and cached > self.hb; self.hb stays unchanged)."""
        f = self._frame(ids, cached)
        if f is None:
            return False
        ids_loc, c_loc = f
        if self._exact_refusal(ids, cached) is not None:
            soft = self._soft_plan(ids, cached)
            if soft is None or not self._rewind_block(soft[0]):
                return False
            self._resume_at(ids_loc, c_loc, *soft)
        else:
            n, S, mv_was = c_loc - self.TOKEN_SHIFT, self.TOKEN_SHIFT, self.mv
            h_last = self._own(self._h_at(ids_loc, c_loc))           # before the commit below consumes the queue it may come from
            if mv_was < n:
                self._recommit(list(ids_loc), mv_was, n, self._rows_at(mv_was + S - 1, n + S - 1))
            if not self._rewind_to(ids_loc, c_loc, n, mv_was):
                return False
            self._continue_at(ids_loc, c_loc, h_last)
        self._drop_past(c_loc)
        return True

    def _resume_at(self, ids: list, cached: int, r: int, H) -> None:
        """the layer holds r pairs: commit pairs r .. cached - TOKEN_SHIFT - 1 from the taps H (rows r + TOKEN_SHIFT - 1 .. cached - 1)"""
        H, n = self._own(H), cached - self.TOKEN_SHIFT
        self._set_committed(r)
        if n > r:
            self._recommit(list(ids), r, n, H[:-1])
            self._set_committed(n)
        self._continue_at(ids, cached, self._own(H[-1:]))

    def _recommit(self, ids: list, r: int, upto: int, rows) -> None:
        """the layer holds r pairs: commit pairs r .. upto - 1 from their tap rows [upto - r, D]"""
        if upto > r:
            self._mtp_fill(ids[r + self.TOKEN_SHIFT:upto + self.TOKEN_SHIFT], rows, r)

    def _continue_at(self, ids: list, cached: int, h_last) -> None:
        """the layer holds cached - TOKEN_SHIFT pairs; row cached - 1 is queued, so the next draft fills from there"""
        self.ids, self.mv, self.pend = list(ids), cached - self.TOKEN_SHIFT, [h_last]

    def _drop_past(self, cached: int):
        """drop the marks, block taps, QSA snapshots, and kept taps of rows >= cached (they were other tokens')"""
        self._marks = {k: v for k, v in self.__dict__.get("_marks", {}).items() if k <= cached}
        if "_mtaps" in self.__dict__:
            self._mtaps = {k: v for k, v in self._mtaps.items() if k <= cached}
        if "_qsnaps" in self.__dict__:
            lim = cached - self.TOKEN_SHIFT
            self._qsnaps = {k: v for k, v in self._qsnaps.items() if k <= lim}
        self._taps = [(q0, G[:cached - q0]) for q0, G in self._taps if q0 < cached]


CATCH_UP = (4, 32, 8, 16, 64)                                    # backlogs the warm-up builds, the ones a request meets first: BreakEven's plain measure (4 tokens), its first stretch (32)
PREFILL_TAP_KEEP = 64                                            # taps of the last rows of each prefill chunk kept (>= a pooled block)


class SlotMtp(ResumableMtp):
    """ResumableMtp of a head a slot engine drives: trunk prefill chunk by chunk, prefix marks, a clone into another slot, and the pairs of a
    round handed out as one block (pending). The head keeps its KV position-indexed: the hook _copy_head copies it."""
    ext = 0                                                      # deep-tier drafts past `depth` (set by the spec policy)
    state: Any                                                   # .n_ctx: the trunk position of the next fed row

    def _reset_pairs(self, ids) -> None:
        super()._reset_pairs(ids)
        self._anchor = True                                      # the next feed starts at state.n_ctx
        self._hold_at = None                                     # mark at a chunk end: prefill_chunk keeps row pos-1 queued (= the hit path)

    # ---- the trunk's taps ----
    def _queue(self, taps) -> None:
        o = get_ops(self.OPS)
        if o.is_tensor(taps):
            self.hdtype = taps.dtype
        if self._anchor:
            self.mv, self._anchor = int(self.state.n_ctx), False
        self.pend.append(self._own(taps.reshape(int(taps.shape[0]), -1)))      # graph outputs are static buffers: overwritten by the next replay

    def _snap_head(self, n: int) -> None:
        """hook: remember what the head cannot rewind to at length n"""

    def prefill_chunk(self, taps, start):
        """trunk prefill chunk rows start .. start + T - 1 (not the last chunk: every pair token is a prompt token)"""
        T = int(taps.shape[0])
        if get_ops(self.OPS).is_tensor(taps):
            self.hdtype = taps.dtype
        hold, self._hold_at = self._hold_at == start + T, None             # a prefix mark at this chunk's end (graph_spec.prefill splits at mark_at)
        if self.mv + sum(int(t.shape[0]) for t in self.pend) != start or not self.pend:
            self.mv, self.pend = start, []
        self.pend.append(taps.reshape(T, -1))
        H = self._pend_cat()
        self.pend, m = [H], min(int(H.shape[0]), PREFILL_TAP_KEEP)         # the last rows of every prefill chunk stay as kept taps: a prefix hit at a turn mark
        self._keep_taps(start + T - m, self._own(H[-m:]))                  # recommits the rows of its last pooled block from them (soft resume)
        # hold: miss == hit. A later prefix hit at the mark rewinds the head KV to end - 1 and queues the saved h_{end-1} for the first draft round's fill
        # (reuse_prefix). Its row is queued here the same way, so it is computed in the same batch (the fill) on a miss and on a hit: same head KV,
        # same head p, same drafts.
        self._absorb(int(hold))
        self._anchor = not hold
        if hold:
            self.pend = [self._own(self.pend[0])]
            self._snap_head(self.mv)

    # ---- the round's pairs ----
    def _backlog(self) -> int:
        return self.depth + int(self.ext) + 1

    def _before_absorb(self, rows):
        self._keep_taps(self.mv, rows)

    def _ready(self):
        H = self.queued()
        return (0, None) if H is None else (int(H.shape[0]), H)

    def _take(self, bound: int | None = None):
        return super()._take(self._backlog() if bound is None else bound)

    pending = _take                                              # R <= depth + 1 pairs after the eager commit of a long backlog (prefill tail, plain rounds)

    # ---- prefix marks ----
    def mark_prefix(self, pos: int, h_last):
        super().mark_prefix(pos, h_last)
        pos_loc = int(pos) - int(self.hb)
        if pos_loc in self.__dict__.get("_marks", {}):
            self._hold_at = pos_loc

    def reuse_prefix(self, ids: list, cached: int) -> bool:
        self._hold_at = None
        return super().reuse_prefix(ids, cached)

    def _continue_at(self, ids: list, cached: int, h_last) -> None:
        super()._continue_at(ids, cached, h_last)
        self._anchor = False

    # ---- clone into another slot ----
    def _copy_head(self, src, ids: list, cached: int, n: int, block: bool = False) -> bool:
        """hook: this head <- the first n pairs of src's head (src untouched); block: n is a pooled-block boundary src moved past"""
        raise NotImplementedError

    def can_reuse_prefix_exact(self, ids: list, cached: int) -> bool:
        """bit-exact continuation only (a clone of this state into another slot, a disk dump of it): no soft resume"""
        return self._exact_refusal(ids, cached) is None

    def clone_from(self, src, ids: list, cached: int) -> bool:
        """Clone MTP prefix state (KV up to cached - TOKEN_SHIFT + saved h_{cached-1}) from `src` without mutating `src`."""
        cached, S = int(cached), self.TOKEN_SHIFT
        self._hold_at = None
        if src is None:
            return False
        f = src._frame(ids, cached) if hasattr(src, "_frame") else (ids, cached)
        if f is None:
            return False
        ids_loc, c_loc = f
        if not getattr(src, "can_reuse_prefix_exact", lambda *_: False)(ids, cached):
            return self._clone_soft(src, ids, cached, ids_loc, c_loc)
        n = c_loc - S
        n_have = min(n, int(src.mv))
        if not self._copy_head(src, ids_loc, c_loc, n_have):
            return False
        if n_have < n:
            rows = src._rows_at(n_have + S - 1, n + S - 1)
            if rows is None or len(src.ids) < c_loc:
                return False
            self._recommit(src.ids, n_have, n, rows)
            self._set_committed(n)
        self.hb = int(getattr(src, "hb", 0) or 0)
        self._continue_at(ids_loc, c_loc, self._own(src._h_at(ids_loc, c_loc)))
        self._adopt_marks(src, c_loc)
        return True

    def _clone_soft(self, src, ids: list, cached: int, ids_loc: list, c_loc: int) -> bool:
        """Clone when `src` can only resume softly (its state moved past the cache point, see _soft_plan): copy its first r rows
        (no partial group at a pooled-block boundary, so the copy is exact), then recommit from its kept taps, as reuse_prefix does in place."""
        plan = getattr(src, "_soft_plan", None)
        soft = plan(ids, cached) if plan is not None else None
        if soft is None or not self._copy_head(src, ids_loc, c_loc, soft[0], block=True):
            return False
        self.hb = int(getattr(src, "hb", 0) or 0)
        self._resume_at(ids_loc, c_loc, *soft)
        self._adopt_marks(src, c_loc)
        return True


class ConfStages(PairedMtp):
    """the confidence surface of the measured-depth policy (spec/policy.py): propose_conf takes the pending pairs and opens a chain, extend_conf
    continues the same one; both -> (drafts, top-1 probabilities), one host read per device run.

    `_ext` is the open chain: tok / h = its last draft and the hidden row that drafted it, pos = the position of the next step, left = the steps it
    may still take (None: no bound), d / ps = drafts read and not served yet. A chain that stays in the layer's KV leaves it at _close"""
    ext = 0                                                      # deep-tier drafts past the head's own depth (set by the spec policy)
    _ext: Any = None
    _tops, _tops_at = [], -1                                     # the open chain's alternatives per drafted position, the text length they are for
    _kept: Any = None                                            # the layer's KV before the open chain's rows
    ahead: Any = None                                            # (token under verify, the chain's drafts on the device, launch) -> engine/verify_ahead.Ahead | None: host work for the wait

    def feed(self, taps, pos0: int | None = None) -> None:
        self._close()                                            # an open chain's rows leave the KV before new pairs arrive
        super().feed(taps, pos0)

    def _close(self) -> None:
        c, keep, self._ext, self._kept = self._ext, self._kept, None, None
        if keep is not None and (c is None or c.pos > self.mv):
            self._drop_chain(keep)
            self._settle()

    def _chain_len(self, k: int) -> int:
        """an open chain has no depth of its own (a captured first stage does: CapturedMtp)"""
        return int(k)

    def _conf_pick(self, lg):
        """(draft [1], its top-1 probability [1]) of a step's logits"""
        o = get_ops(self.OPS)
        return (*HO.top1_conf(o, lg), *HO.top_pairs(o, lg, tree.tops(self)))

    def tree_sources(self, depth: int):
        """the candidates read with the open chain's drafts, for the text they were drafted for (spec/tree.widen)"""
        return (self._tops[:depth] if self._tops_at == len(self.ids) else []), []

    def _conf_block(self, out):
        """mtp_chain's list -> ([drafts, probabilities, then a tree's alternatives (HO.top_pairs)] [2 + .., n] in one block, the last draft [1], its hidden [1, D])"""
        o = get_ops(self.OPS)
        return o.stack([o.cast(o.concat([d[i] for d, _ in out], 0), "float32") for i in range(len(out[0][0]))]), out[-1][0][0], out[-1][1]

    def _conf_own(self, k: int) -> int:
        """drafts of the first stage (the k asked are its first ones; the deep tier starts after them)"""
        return k

    def conf_open(self) -> int:
        """drafts the first stage computes whatever is asked: 1 = each draft is paid alone, so a policy buys them one by one"""
        return max(1, int(self._conf_own(1)))

    def _conf_first(self, toks, H, P0: int, n: int):
        """fill + n steps, the chain left open -> (their _conf_block, steps read ahead, steps left after them)"""
        return self._conf_block(self._run_chain(*self._eager_args(toks, H, P0, n), self._conf_pick, hold=True)), 0, None

    def _conf_next(self, c, n: int):
        """n more steps of the open chain -> their _conf_block"""
        return self._conf_block(self._run_chain(c.tok, c.h, None, range(c.pos, c.pos + n), n, self._conf_pick))

    def whole_ok(self) -> bool:
        """a verify pass may be launched behind the drafts before they are read (propose_conf's `whole`): only a head that pays each draft alone gains"""
        return self.ahead is not None and get_ops(self.OPS).TRACES and self.conf_open() == 1 and not tree.tops(self)

    def _conf_read(self, c, block, n: int, launch: bool = False) -> None:
        """the one host read of a run of n steps"""
        both, c.tok, c.h = block
        a = None
        if self.ahead is not None and get_ops(self.OPS).TRACES:
            c.chain.append(both[0])
            get_ops(self.OPS).async_eval(both)
            a = self.ahead(self.ids[-1], c.chain, launch)
        d, ps, *more = both.tolist()
        c.read += [int(x) for x in d]
        if a is not None:
            a.ids = [self.ids[-1], *c.read]
        self._tops = self._tops + tree.levels_of(more)
        c.d, c.ps, c.pos = [int(x) for x in d], ps, c.pos + n

    def propose_conf(self, k: int, whole: bool = False):
        """whole: the round verifies all k drafts, so their pass starts before anyone reads them"""
        self._close()
        p = self._take() if k > 0 else None
        if p is None:
            return [], []
        toks, H, P0 = p
        self._tops, self._tops_at = [], len(self.ids)
        k, n = self._chain_len(k), self._conf_own(int(k))
        block, ahead, left = self._conf_first(toks, H, P0, n)
        c = self._ext = SimpleNamespace(tok=None, h=None, pos=P0 + len(toks) - 1, left=left, d=[], ps=[], chain=[], read=[])
        self._conf_read(c, block, n + ahead, whole and n + ahead == k)
        out = c.d[:k], c.ps[:k]
        c.d, c.ps = c.d[n:], c.ps[n:]
        self._count(k)
        return out

    def extend_conf(self, n: int):
        c, n = self._ext, int(n)
        if c is None or n <= 0:
            return [], []
        if not c.d and c.left != 0:
            m = n if c.left is None else min(c.left, n)
            self._conf_read(c, self._conf_next(c, m), m)
            c.left = None if c.left is None else c.left - m
        out = c.d[:n], c.ps[:n]
        c.d, c.ps = c.d[n:], c.ps[n:]
        self._count(len(out[0]), calls=0)
        return out


class CapturedConf(CapturedMtp, ConfStages):
    """ConfStages of a captured head: the head's own depth in one graph (drafts + probabilities, one host read), up to `ext` more steps in a graph
    per length, the warm-up of every shape. Runner hooks on top of CapturedMtp: _reserve / _ensure_pos, _reset_head."""
    graph = True

    def _reserve(self, need: int) -> None:
        raise NotImplementedError

    def _ensure_pos(self, need: int) -> None:
        """device position tables, up to `need`"""

    def _reset_head(self) -> None:
        raise NotImplementedError

    def _reserve_round(self, P0: int, R: int, k: int) -> None:
        self._reserve(P0 + R + self.depth + 1)

    # ---- the two stages ----
    def _conf_body(self, tok, h, pos, posc, n: int):
        """a graph body with the probabilities"""
        self._body_begin(0)
        return self._conf_block(self._run_chain(tok, h, pos, posc, n, self._conf_pick))

    def _conf_own(self, k: int) -> int:
        return self.depth

    def _graph_conf(self, R: int, dt):
        return self._captured(("c", R), dt, R, max(1, self.depth - 1), lambda b: self._conf_body(b.tok, b.h, b.pos, b.posc, self.depth),
                              n_conf=self.depth)

    def _graph_ext(self, n: int, dt):
        """(captured graph, buffers) of n more chain steps after propose_conf"""
        return self._captured(("x", n), dt, 1, n, lambda b: self._conf_body(b.tok, b.h, None, b.posc, n), n_conf=n)

    def _conf_first(self, toks, H, P0: int, n: int):
        R, ext = len(toks), int(self.ext)
        self._reserve(P0 + R + n + ext + 2)
        if not self._can_graph_rows(R):                          # no graph for these rows: the deep tier is read ahead, no chain stays open
            return self._conf_block(self._run_chain(*self._eager_args(toks, H, P0, n + ext), self._conf_pick, restore=True)), ext, 0
        self.hdtype = H.dtype
        graph = self._graph_conf(R, H.dtype)
        return self._conf_host(graph[1], self._replay(graph, toks, H, P0)), 0, ext

    def _conf_next(self, c, n: int):
        self._ensure_pos(c.pos + n + 1)
        gf, b = self._graph_ext(n, c.h.dtype)
        b.tok.copy_(c.tok)
        b.h.copy_(c.h)
        b.hposc.copy_(get_ops(self.OPS).arange(c.pos, c.pos + n, None))
        b.posc.copy_(b.hposc, non_blocking=True)
        return self._conf_host(b, gf.run())

    @staticmethod
    def _conf_host(b, block):
        """a replay's block, its drafts and probabilities in the graph's host buffer"""
        b.hboth.copy_(block[0])
        return (b.hboth, *block[1:])

    # ---- warm-up ----
    def _dt(self, dt=None):
        """the hidden dtype a graph is built for: the caller's, else the last fed one"""
        return dt if dt is not None else (get_ops(self.OPS).dtype("float16") if self.hdtype is None else self.hdtype)

    def _graph_rows_cap(self) -> int:
        """the most fill rows one graph takes"""
        return 1 << 30

    def warmup(self, p: int = 64):
        """capture the draft graph of every R (1 .. depth + 1) on dummy rows; the next reset() clears the head's KV -> {R: seconds per draft}"""
        from kyojin_core.spec.policy import policy_enabled
        if not self.graph:
            return {}
        o, dt = get_ops(self.OPS), self._dt()
        ext = max(0, int(self.ext))
        self._reserve(p + 2 * self.depth + ext + max(1, ext) + 3)
        r_cap, cost = self._graph_rows_cap(), {}

        def zeros(R):
            return o.zeros((R, self.D), dt, self.dev)

        def timed(run) -> float:
            o.sync_device()
            t0 = time.time()
            for _ in range(5):
                run()
            return (time.time() - t0) / 5

        def fake(h, R: int):
            self.pend, self.mv, self.ids = [h], p, [0] * (p + R + 1)
            self.propose_conf(self.depth)

        for R in range(1, min(self.depth + 2, r_cap + 1)):
            gf, _ = self._graph(R, self.depth, dt)
            h = zeros(R)
            settle_warmup(lambda: self._draft([0] * R, h, p).tolist(), lambda: gf, "draft R=%d" % R)
            cost[R] = timed(lambda: self._draft([0] * R, h, p).tolist())
        if ext > 0 or policy_enabled():
            for R in range(1, min(self.depth + ext + 2, r_cap + 1)):
                gf, _ = self._graph_conf(R, dt)
                h = zeros(R)
                settle_warmup(lambda: fake(h, R), lambda: gf, "conf R=%d" % R)
            h1 = zeros(1)
            for st in range(1, ext + 1):
                def _step(st=st):
                    fake(h1, 1)
                    self.extend_conf(st)
                settle_warmup(_step, lambda st=st: (self._g.get(("x", st)) or (None,))[0], "ext st=%d" % st, first=True)

            def whole():
                fake(h1, 1)
                if ext > 0:
                    while self.extend_conf(ext)[0]:
                        pass
            cost["conf1+ext"] = timed(whole)
            self.pend, self.ids, self.mv, self._anchor = [], [], 0, True
        self._reset_head()
        return cost


def head_capture_ok(mex) -> bool:
    """the head Executor's OWN capture verdict (planned here if its first run has not come yet): a backend with capture_safe_for(graph) judges
    the head graph on its own weights (torch_rocm: Hy4's nextn bf16 experts -> eager propose); one with only capture_safe() is asked as is;
    none: True"""
    if getattr(mex, "_wplan", None) is not None:
        mex._plan_weights()
    f = getattr(mex.be, "capture_safe_for", None)
    if callable(f):
        return bool(f(mex.g))
    f = getattr(mex.be, "capture_safe", None)
    return bool(f()) if callable(f) else True


def graph_states_ok(states) -> bool:
    """every live slot is a KV or an index of one key per row (n-only rewind), or a static k-pool (gt / ik buffers saved and restored inside the graph)"""
    for st in states.values():
        if not isinstance(st, dict) or not st or set(st) <= {"spec"}:
            continue
        if "n" not in st or not ("kk" in st or "ikbuf" in st or ("k" in st and "ring" not in st and "pk" not in st) or ("pk" in st and "gt_buf" in st and "ik_buf" in st)):
            return False
    return True


class MtpDrafter(KvRewind, CapturedMtp, ResumableMtp, TapPromptState, Drafter):
    """per-session drafter over a trunk's MTP layer head (spec/heads/mtp_head.MTPHead) whose KV is an Executor's state (self.ex.state, any registered
    kind), on every backend: the rewind goes through the state kinds. The pairing is the head's `shift`: 0 starts with the null pair h_{-1} = 0
    pending, so its prompt state at q tokens has mv = q; 1 has mv = q - 1 (spec/tap_prompt). Fill + chain are one captured graph per (rows, depth)
    where the arrays are static buffers a device graph can replay (_graph_ok), else the eager chain"""
    name = "mtp"
    slot_head = True                                             # one Executor per lane: per-slot isolated KV, pending() + BatchMTPDraft
    ext = 0
    needs_taps = True
    inner_marks = False                                          # no mark at a row inside a trunk prefill forward (a mark needs the pairs up to it committed): one head call per forward
    _nt = 0                                                      # the trunk row of the next fed tap
    _head_cap: Any = None                                        # head_capture_ok, asked once

    def __init__(self, head, depth=None):
        self.head = head
        self.OPS, self.TOKEN_SHIFT = head.OPS, head.shift
        self.ex = head.new_executor()
        self.depth, self.D, self.tap_names = int(depth or head.depth or 4), head.dim, (head.tap,)
        self.dev = getattr(head.be, "dev", None) or get_ops(self.OPS).device_of(head.w["enorm"])
        self.state = SimpleNamespace(n_ctx=0)
        self._g = {}
        self._reset_pairs([])
        self.stats = {"calls": 0, "drafted": 0, "rows": 0, "graph_calls": 0}

    def reset(self, ids) -> None:
        self._fresh_layer()
        self._reset_pairs(ids)

    def _fresh_layer(self) -> None:
        """an empty layer KV: static buffers stay (captured graphs point at them), lazy arrays are values (a kept prompt state may hold them)"""
        if get_ops(self.OPS).TRACES:
            self.ex = self.head.new_executor()
            self.ex.rope_delta = self.rope_delta
        else:
            reset_states(self.ex.state)

    # ---- the captured round ----
    def _scratch(self):
        return pool_scratch(self.ex.state, clone=True)

    def _batch_capturable(self) -> bool:
        """the lone chain's conditions, over every lane in one graph: no pooled index (its open group would keep the pad and chain rows)"""
        multi, states = getattr(self.head.be, "capture_safe_multi", None), self.ex.state
        return bool(self.D) and self._graph_ok() and graph_states_ok(states) and (multi is None or bool(multi())) \
            and not any(isinstance(st, dict) and "pk" in st for st in states.values())

    _pool = None

    def _graph_env(self):
        return (lambda: get_ops(self.OPS).state_caps(self.ex.state)), (lambda: [self.ex.state]), {"pool": self._capture_pool}

    def _capture_pool(self):
        """one memory pool for this drafter's graphs (they replay one at a time). With a pool a slot keeps the graph of the other side of the token
        index's top-K beside the current one (Round._vacate): the next reply swaps it back in, no capture"""
        self._pool = get_ops(self.OPS).capture_pool(self.dev, self._g, self._pool)
        return self._pool

    def _graph_ok(self) -> bool:
        if get_ops(self.OPS).TRACES or not (caps.current().accel and caps.on_accel(self.dev)):
            return False
        if not caps.expandable_active():
            # without expandable_segments the drafter's first replay after a long prefill faults on Strix (hy4 -c 65536, 1342 then 8214-token
            # prompts: hipErrorIllegalAddress at the MTP GraphFn replay; no allocator trim = clean): eager chain there
            return False
        if self._head_cap is None:
            self._head_cap = head_capture_ok(self.ex)
        return self._head_cap

    def _can_graph_rows(self, R: int) -> bool:
        return bool(self.D) and self._graph_ok() and R <= self.depth + 1 and graph_states_ok(self.ex.state)

    def _reserve_round(self, P0: int, R: int, k: int) -> None:
        self.stats["rows"] += R + k - 1

    def _before_replay(self, P0: int, R: int, k: int) -> None:
        from kyojin_core.backends.cuda.graph_decode import _grow_state
        for st in self.ex.state.values():
            _grow_state(st, P0, P0 + R + k)

    def _after_replay(self, P0: int, R: int, k: int) -> None:
        """the committed length is P0 + R (the eager path's rewind)"""
        from kyojin_core.backends.cuda.graph_decode import _fix_state_n
        _fix_state_n(self.ex.state, P0 + R)
        self.stats["graph_calls"] += 1

    # ---- the queue ----
    def _reset_pairs(self, ids) -> None:
        super()._reset_pairs(ids)
        self.state.n_ctx = self._nt = 0

    @property
    def catch_up_rows(self) -> tuple:
        return CATCH_UP if get_ops(self.OPS).TRACES else ()

    def _take(self, bound: int | None = None):
        return super()._take(self._backlog() if bound is None and get_ops(self.OPS).TRACES else bound)

    def feed(self, taps, pos0: int | None = None) -> None:
        if pos0 is not None:
            self._nt = int(pos0)
        super().feed(taps, pos0)

    prefill_chunk = feed

    def _queue(self, taps) -> None:
        o = get_ops(self.OPS)
        if self.mv == 0 and not self.pend and not self.TOKEN_SHIFT:
            self.pend.append(o.zeros((1, *taps.shape[1:]), taps.dtype, taps))        # h_{-1} = 0
        self.pend.append(self._own(taps))                                            # graph outputs are static buffers
        self._keep_taps(self._nt, self.pend[-1])
        self._nt += int(taps.shape[0])

    # ---- prefix reuse, marks, clone & host park ----
    def pending(self):
        """the pairs a batched draft fills, consumed: (toks, H [R, D], P0), a longer backlog committed first; None: a token is missing"""
        self._close()
        return self._take(self._backlog())

    def mark_prefix(self, pos: int, h_last):
        super().mark_prefix(pos, h_last)
        pos_loc = int(pos) - int(self.hb)
        if pos_loc > 0 and self.mv == pos_loc - self.TOKEN_SHIFT:
            self._snap_head(self.mv)

    def continues(self, ids) -> int:
        """the longest prefix of `ids` reuse_prefix can continue from this drafter's live state, 0 = none"""
        self._close()
        hb = int(self.hb)
        end = self.mv + self.TOKEN_SHIFT - 1 + sum(int(t.shape[0]) for t in self.pend)
        if end != self._nt or len(ids) <= hb + 1:
            return 0
        top = min(end, len(self.ids), len(ids) - 1 - hb)
        n_loc = next((i for i in range(top) if self.ids[i] != int(ids[hb + i])), top)
        n = hb + n_loc
        return n if n_loc > 0 and self.can_reuse_prefix(ids, n) else 0

    def _continue_at(self, ids: list, cached: int, h_last) -> None:
        super()._continue_at([int(t) for t in ids], cached, h_last)
        self.state.n_ctx = self._nt = cached

    def _clone_state_to(self, ids: list, cached: int):
        """Clone this drafter's layer state at `cached` (exact or soft) into a fresh Executor without mutating `self`.
        Returns (ex, c_loc, h_last, hb) or None."""
        self._close()
        f = self._frame(ids, cached)
        if f is None:
            return None
        ids_loc, c_loc = f
        n, S = c_loc - self.TOKEN_SHIFT, self.TOKEN_SHIFT
        if n < 0:
            return None
        exact = self._exact_refusal(ids, cached) is None
        tmp = self.head.new_executor()
        tmp.rope_delta = self.rope_delta
        if exact:
            n_have = min(n, int(self.mv))
            psnap = None
            if n_have > 0 and self.mv > n_have:
                qtail = self._qsa_snap_at(ids_loc, c_loc)
                if qtail is not None:
                    qslots = {k: ("hook", "qsa_static", (n_have, self._own(qtail), st["blk_k"][:n_have // int(st["tail_k"].shape[0])].clone()))
                              for k, st in self.ex.state.items() if isinstance(st, dict) and "tail_k" in st and "blk_k" in st}
                    if qslots:
                        psnap = {k: qslots.get(k) for k in self.ex.state}
            if n_have == 0 or clone_prefix(self.ex.state, tmp.state, n_have, src_pos=int(self.mv), psnap=psnap):
                if n_have < n:
                    rows = self._rows_at(n_have + S - 1, n + S - 1)
                    if rows is None or len(self.ids) < c_loc:
                        return None
                    self.head.rows(tmp, list(self.ids)[n_have + S:n + S], rows, n_have, fill=True)
                h_last = self._h_at(ids_loc, c_loc)
                if h_last is None:
                    return None
                return tmp, c_loc, self._own(h_last), int(self.hb)
            tmp = self.head.new_executor()
            tmp.rope_delta = self.rope_delta
        soft = self._soft_plan(ids, cached)
        if soft is None:
            return None
        r, H = soft
        if r > 0 and not clone_prefix(self.ex.state, tmp.state, r, src_pos=int(self.mv)):
            return None
        H = self._own(H)
        if n > r:
            self.head.rows(tmp, list(ids_loc)[r + S:n + S], H[:-1], r, fill=True)
        return tmp, c_loc, self._own(H[-1:]), int(self.hb)

    def clone_from(self, src, ids: list, cached: int) -> bool:
        """Clone MTP prefix state (KV up to cached - TOKEN_SHIFT + h_{cached-1}) from `src` without mutating `src`."""
        if not isinstance(src, MtpDrafter) or src.head is not self.head:
            return False
        got = src._clone_state_to(list(ids), int(cached))
        if got is None:
            return False
        tmp, c_loc, h_last, hb = got
        self._close()
        if hasattr(self, "_behind"):
            self._behind = None
        self._g.clear()
        self.ex = tmp
        self.rope_delta = tmp.rope_delta
        self.hb = hb
        self._continue_at(list(ids)[hb:], c_loc, h_last)
        self._adopt_marks(src, c_loc)
        return True

    def park_dump(self, prefix):
        """Host-park payload of this drafter's layer state at len(prefix) via TapPromptState.prompt_state."""
        from kyojin_core.engine.stepper_ops import snapshot_state_map
        prefix = list(prefix)
        n = len(prefix)
        got = self._clone_state_to(prefix + [0], n)
        if got is None:
            return None
        tmp, c_loc, h_last, hb = got
        n_loc = c_loc - self.TOKEN_SHIFT
        if n_loc <= 0:
            return None
        snap = {"q": c_loc, "mv": n_loc, "h": h_last, "st": snapshot_state_map(tmp.state)}
        marks = {k: (list(v[0]), self._own(v[1])) for k, v in self.__dict__.get("_marks", {}).items() if k <= c_loc}
        return {"ctx": snap, "n": n, "hb": hb, "ids": [int(t) for t in prefix[hb:]], "marks": marks}

    def park_load(self, payload, ids, n: int) -> bool:
        """Restore a host-parked state from park_dump via TapPromptState.prompt_restore, cut to n <= payload['n']."""
        from kyojin_core.engine.kv_disk_adapters import _to_device
        from kyojin_core.engine.runtime_iface import array_to_device
        snap = payload.get("ctx") if isinstance(payload, dict) else None
        hb = int(payload.get("hb", 0)) if isinstance(payload, dict) else 0
        dumped_n = int(payload.get("n", 0)) if isinstance(payload, dict) else 0
        n = int(n)
        if not isinstance(snap, dict) or "st" not in snap or not (hb < n <= dumped_n):
            return False
        ids_list = [int(t) for t in ids]
        saved_ids = payload.get("ids")
        if saved_ids is not None and ids_list[hb:n] != saved_ids[:n - hb]:
            return False
        self._close()
        if hasattr(self, "_behind"):
            self._behind = None
        self._g.clear()
        dev = self.dev
        st = _to_device(snap["st"], dev) if dev not in (None, "cpu") else snap["st"]
        h = array_to_device(snap["h"], dev) if dev not in (None, "cpu") else snap["h"]
        self.hb = hb
        self.ids = ids_list[hb:] if n == dumped_n else list(saved_ids if saved_ids is not None else ids_list[hb:dumped_n])
        self._marks = {int(k): (list(v[0]), array_to_device(v[1], dev) if dev not in (None, "cpu") else self._own(v[1]))
                       for k, v in (payload.get("marks") or {}).items()}
        self._taps = []
        self.prompt_restore({"q": int(snap["q"]), "mv": int(snap["mv"]), "h": h, "st": st})
        if n < dumped_n:
            probe = ids_list if len(ids_list) > n else ids_list[:n] + [0]
            if not self.reuse_prefix(probe, n):
                self._fresh_layer()
                self._reset_pairs([])
                return False
            self.ids = ids_list[hb:]
        return True

    # ---- the layer ----
    def _mtp_fill(self, toks, h, pos0: int) -> None:
        self.stats["rows"] += len(toks)
        self.head.rows(self.ex, toks, h, pos0, fill=True)
        self._settle_lanes([self])

    @staticmethod
    def _settle_lanes(lanes) -> None:
        """evaluate the lanes' layer state, one eval over all of them (lazy arrays: an unevaluated slice_update chain keeps every previous buffer
        alive, GLM MTP layer: +190 MiB per spec round, 176 -> 188 GiB over one request)"""
        settle = getattr(lanes[0].head.be, "draft_settle", None)
        if settle is not None:
            settle([d.ex.state for d in lanes])


class Reads:
    """the host copies of a run of chain steps, each queued behind its own step: tolist() waits for them and gives _conf_block's rows"""

    def __init__(self, reads):
        self.reads = list(reads)

    def tolist(self) -> list:
        return [[v for part in rows for v in part] for rows in zip(*(r() for r in self.reads))]


class ConfMtpDrafter(ConfStages, MtpDrafter):
    slot_head = True                                             # one per lane of a served batch: pending() + BatchMTPDraft over its Executor
    """MtpDrafter of a head with a confidence: the chain stays open for the measured-depth policy, lanes draft as one batch.

    Captured (_can_graph_rows), each draft is still paid alone: one graph per fill of R pairs with its first draft, one graph of one more step, replayed.
    The rows of a chain are scratch past the committed length. The next fill may be queued behind a verify pass nobody has read (draft_behind): the
    pair of verified row i is (the target's token after it, its tap) up to the last kept row, whatever was drafted, so the fill takes every row
    and the device says which one the chain starts from."""
    hdtype: Any = None                                           # the tap dtype the warm-up captures for (GraphSpec.warmup)
    _behind: Any = None                                          # the first draft of the next round, queued behind this round's verify pass
    _replays = False                                             # the open chain runs as graphs

    def pending(self):
        """the pairs a batched draft fills, consumed: (toks, H [R, D], P0), a longer backlog committed first; None: a token is missing"""
        self._close()
        return self._take(self._backlog())

    # ---- the captured chain ----
    def _fill_graph(self, R: int, dt):
        def body(b):
            return self._conf_block(self._run_chain(b.tok, b.h, b.pos, b.posc, 1, self._conf_pick, row=b.extra if R > 1 else None))
        return self._captured(("fill", R), dt, R, 1, body, n_conf=1, extra=1)

    def _step_graph(self, dt):
        return self._captured("step", dt, 1, 1, lambda b: self._conf_block(self._run_chain(b.tok, b.h, None, b.posc, 1, self._conf_pick)), n_conf=1)

    def _can_graph_rows(self, R: int) -> bool:
        """a pooled index stays eager: its open group would keep the rows of a chain that runs as several graphs"""
        states = self.ex.state
        return bool(self.D) and R <= self.depth + int(self.ext) + 1 and self._graph_ok() and graph_states_ok(states) \
            and not any(isinstance(st, dict) and "pk" in st for st in states.values())

    def _conf_first(self, toks, H, P0: int, n: int):
        R, held, self._behind = len(toks), self._behind, None
        self._replays = self._can_graph_rows(R)
        if not self._replays:
            return super()._conf_first(toks, H, P0, n)
        self.stats["rows"] += R + n - 1
        self.head._ran = self
        if held is not None and held.ids is self.ids and held.P0 == P0 and held.start() == [R, int(toks[-1])]:
            read, tok, h = held.read, held.tok, held.h
        else:
            o, (gf, b) = get_ops(self.OPS), self._fill_graph(R, H.dtype)
            self._before_replay(P0, R, n)
            load_ids(o, b, toks, range(P0, P0 + R), [0], [R - 1])
            b.h.copy_(H)
            both, tok, h = gf.run()
            read = get_runtime(self.OPS).read_later(both)
        self._after_replay(P0, R, n)
        reads, tok, h = self._steps(tok, h, P0 + R, n - 1)
        return (Reads([read, *reads]), tok, h), 0, None

    def _conf_next(self, c, n: int):
        if not self._replays:
            return super()._conf_next(c, n)
        reads, tok, h = self._steps(c.tok, c.h, c.pos, n)
        return Reads(reads), tok, h

    def _steps(self, tok, h, pos: int, n: int) -> tuple:
        """n more steps from the draft `tok` and its hidden row at pos -> (their host copies on the way, the last draft, its hidden row)"""
        reads = []
        if n > 0:
            self._before_replay(pos, 1, n)
            gf, b = self._step_graph(h.dtype)
            for i in range(n):
                b.tok.copy_(tok)
                b.h.copy_(h)
                b.posc.fill_(pos + i)
                both, tok, h = gf.run()
                reads.append(get_runtime(self.OPS).read_later(both))
                self._after_replay(self.mv, 0, 1)
        return reads, tok, h

    def draft_behind(self, shape, target, taps, p0: int) -> None:
        """the fill of the next round and its first draft, queued behind the verify pass at row p0 whose tokens `target` [T] and `taps` [T, D] nobody has
        read (shape: spec/tree.shape of its rows). Only over a chain, in step with the text"""
        T, P0 = int(taps.shape[0]), self.mv
        chain = [max(i - 1, 0) for i in range(T)]
        if self.pend or P0 + self.TOKEN_SHIFT != len(self.ids) or p0 != len(self.ids) - 1 or list(shape[1]) != chain or not self._can_graph_rows(T):
            return
        o = get_ops(self.OPS)
        with o.nograd():
            path, k = accepted_path(o, o.send_long(shape, self.dev), target)
            gf, b = self._fill_graph(T, taps.dtype)
            self._before_replay(P0, T, 1)
            last = o.gather(path, (k - 1).reshape(1))
            b.tok.copy_(target)
            b.pos.copy_(o.arange(P0, P0 + T, self.dev))
            b.extra.copy_(last)
            b.h.copy_(taps)
            both, tok, h = gf.run()
            fix_state_n(self.ex.state, P0)                       # not committed: the round may keep less, or end the request
            rt = get_runtime(self.OPS)
            self._behind = SimpleNamespace(ids=self.ids, P0=P0, start=rt.read_later(o.concat([k.reshape(1), o.gather(target, last)], 0)), read=rt.read_later(both),
                                           tok=tok, h=h)

    def warmup(self, p: int = 64) -> dict:
        """every graph of the chain captured, its launches built, before a round is timed: a first step that pays a one-off would price every deeper
        draft out of the rounds -> {R: seconds per first draft}"""
        o, cost = get_ops(self.OPS), {}
        dt = o.dtype("float16") if self.hdtype is None else self.hdtype

        def fake(R: int, at: int = p):
            self._close()
            fix_state_n(self.ex.state, at)
            self.pend, self.mv, self.ids = [o.zeros((R, self.D), dt, self.dev)], at, [0] * (at + R + self.TOKEN_SHIFT)
            self.propose_conf(1)
        fake(1, 0)                                               # row 0 first: a layer that starts past it keeps a growing store, which no graph can replay
        graphs = self._can_graph_rows(1)
        for R in range(1, self.depth + int(self.ext) + 2 if graphs else 2):
            settle_warmup(lambda: fake(R), lambda: self._fill_graph(R, dt)[0] if graphs else None, "fill R=%d" % R, first=True)
            o.sync_device()
            t0 = time.time()
            fake(R)
            cost[R] = time.time() - t0

        def step():
            fake(1)
            self.extend_conf(1)
        for _ in range(1 if graphs else 3):
            settle_warmup(step, lambda: self._step_graph(self._ext.h.dtype)[0] if graphs else None, "step", first=True)     # a chain's row, not a tap: its own dtype
        self.reset([])
        return cost

    @classmethod
    def batch_propose(cls, drafters, depth: int):
        """batched spec rounds: the drafts of N lanes over ONE shared head -> (tokens per lane, top-1 probabilities per lane); None when the
        lanes do not share a head (the caller loops). One host read for the block. A lane out of step (no pending taps, or a row without its
        next token) drafts nothing."""
        h, depth = drafters[0].head, int(depth)
        if any(getattr(d, "head", None) is not h for d in drafters):
            return None
        toks, ps, live = [[] for _ in drafters], [[] for _ in drafters], []
        for i, d in enumerate(drafters):
            d._close()
            p = d._take(depth + 1) if depth > 0 else None
            if p is not None:
                live.append((i, d, p))
        if live:
            bd = BatchMTPDraft([d for _, d, _ in live], depth=depth, conf=True)
            bd.graphs = h.__dict__.setdefault("_batch_graphs", {})      # this batch lives one round: the head keeps its graphs
            out = bd.run([p for *_, p in live]).tolist()
            for (i, d, _), t, p in zip(live, *out):
                d._count(depth)
                toks[i], ps[i] = [int(v) for v in t], p
        return toks, ps

    def _settle_open(self) -> None:
        self._close()

    def reset(self, ids) -> None:
        self._ext = self._kept = self._behind = None             # the chain was in the executor reset() drops
        super().reset(ids)

    def _settle(self) -> None:
        """the last drafted row's state write is lazy (no token reads it)"""
        self._settle_lanes([self])


# ---- the batch ------------------------------------------------------------------------------------------------------------------------
class BatchMTPDraft:
    """the draft round of N drafters over one head as ONE chain: their pending pairs packed into one pass of N x R rows (pad_rows /
    pack_batch_mtp_indices), then one row per drafter per chain step, every row on its own drafter's KV (head.lanes).

    A KV that grows by the rows a pass feeds (KV_APPENDS: an Executor's state) gives the pad rows back before the chain and the chain's rows after
    it. Where its lanes can be captured (_batch_capturable) the positions are inputs instead: pad and chain rows are scratch past the committed
    length, and the round is one graph per (lanes' stores, padded rows), freed with this batch. A position-indexed KV is captured the same way: over the
    drafters' own KV, or over one head arena of `bucket` rows (any subset of its sessions, the rest of the bucket drafts on the dummy slot;
    run() then takes the round's drafters and their slots). conf: the drafts come with their top-1 probabilities."""
    OPS = "torch"
    SUBSET = True
    MAX_SUB = 8
    MAX_GRAPHS = 16                             # captured chains of an appending KV a batch keeps, the least recently used dropped
    fixed = False                               # the pass running now takes its positions as inputs (an appending KV in a captured chain)

    def __init__(self, drafters, graph=None, warmups=2, arena=None, bucket=None, depth=None, conf=False):
        self.all_drs = list(drafters)
        self.drs = [d for d in drafters if d is not None]
        self._live_idx = [i for i, d in enumerate(drafters) if d is not None]
        self._sub, self.graphs = {}, {}                                 # graphs: the captured chains of an appending KV, shared with the subsets
        d0 = self.drs[0]
        self.OPS, self.ha, self.conf = d0.OPS, arena, conf
        self.head, self.group = d0._on()[0], [d._on()[1] for d in self.drs]
        self.appends, self.dev = d0.KV_APPENDS, getattr(d0, "dev", None)
        self.depth, self.warmups = int(depth or d0.depth), int(warmups)
        self.N, self.R = len(self.drs) if arena is None else int(bucket), self.depth + 1
        o = get_ops(self.OPS)
        self.graph = not self.appends and (arena is not None or (o.pinned_ok(self.dev) if graph is None else bool(graph)))
        if self.graph and arena is None:
            why = next(filter(None, (d._batch_refusal() for d in self.drs)), None)
            if why:
                raise ValueError(why)
        self.contig = None if arena is None else False                  # the KV appends contiguous rows (an Executor's, a packed store; an arena never): no padded positions
        self.b = None                                                   # tok / h / pos of the N x R rows, posc of the chain steps, extra: the drafting rows (contig), an arena's slots
        self.gf = None
        if arena is not None:
            self.ctx_b = 1024                                           # arena rows the attention reads: doubled as positions grow (graph key)
            self.gf = o.graph_fn(self._fn, lambda: (self.N, self.ctx_b), lambda: [], warmups=self.warmups)

    def _caps(self):
        return tuple(get_ops(self.OPS).state_caps(m.state) for m in self.group)

    def _load(self, pend, slots=None) -> None:
        o, N, n = get_ops(self.OPS), self.N, len(pend)
        self.rs = [int(H.shape[0]) for _, H, _ in pend]
        R = self.R = max(self.rs) if self.appends and not self.fixed else self.R   # one shape for a captured graph, else no more pads than this round needs
        toks, pos, posc, ridx = pack_batch_mtp_indices(pend, R, max(1, self.depth - 1), total_slots=N, contig=bool(self.contig))
        posc, hs = [q for row in posc for q in row], pad_rows(o, pend, R)
        if self.appends and not self.fixed:
            self.b = SimpleNamespace(tok=o.as_long(toks, self.dev), h=o.concat(hs, 0), pos=pos, posc=posc, extra=ridx)
            return
        if self.b is None:
            self.b = draft_buffers(o, self.dev, N * R, len(posc), hs[0].shape[-1], hs[0].dtype, extra=N)
        extra = ridx if self.contig else [0] * N
        if self.ha is not None:
            if n * R < self.b.h.shape[0]:
                self.b.h[n * R:].zero_()                                # only the unused pad sessions' rows
            while self.ctx_b < max(pos) + self.depth + 2:
                self.ctx_b *= 2
            extra = list(slots) + [self.ha.dummy] * (N - n)
        o.cat_into(hs, self.b.h[:n * R])
        load_ids(o, self.b, toks, pos, posc, extra)

    def _open(self):
        """the group the forward runs on, its KV at the rows committed so far"""
        g = self.ha
        if g is not None:
            g.B, g.slots, g.ctx_b = self.N, self.b.extra, self.ctx_b
            return g
        for d in self.drs:
            d._body_begin(0)
        return self.group

    def _snaps(self) -> list:
        return [d._snapshot() for d in self.drs] if self.appends else []

    def _drop_pads(self) -> None:
        for d, snap, r, p in zip(self.drs, self.kept, self.rs, self.pend):
            if r < self.R and not d._drop_chain(snap, r):                # a slot kind that cannot drop them: restored, and filled alone
                d._mtp_fill(*p)

    def _pick(self, lg) -> tuple:
        """the draft of every drafter [N] from its logits row, then what is read back with it"""
        return HO.top1_conf(get_ops(self.OPS), lg) if self.conf else (lg.argmax(-1),)

    def _fn(self):
        """-> the drafts [N, depth]; conf: [drafts, probabilities] [2, N, depth] fp32"""
        o, b, N, g = get_ops(self.OPS), self.b, self.N, self._open()
        back = not self.fixed                                           # rows of an appending KV are taken out again; inputs as positions: nothing to take
        self.kept = self._snaps() if back else []
        pads = back and self.appends and min(self.rs) < self.R
        # pad rows come back out: the slots keep their per-row records. Fixed: decode rows however many, each with the weight copy a lane alone reads
        with verify_pass() if pads or not back else contextlib.nullcontext():
            first = self.head.lanes(g, b.tok, b.h, b.pos, b.extra if self.contig else None)
        if pads:
            self._drop_pads()
        if back:
            self.kept = self._snaps()
        else:                                                           # the warm-up runs are eager: their chain appends after each lane's own pairs
            for m, (_tk, _h, P0), r in zip(self.group, self.pend, self.rs):
                fix_state_n(m.state, P0 + r)
        out = mtp_chain(lambda t, y, j: self.head.lanes(g, t, y, b.posc[j * N:(j + 1) * N]), first, self.depth, self._pick)
        cols = [o.stack([d[k] for d, _ in out], 1) for k in range(len(out[0][0]))]
        return cols[0] if len(cols) == 1 else o.stack([o.cast(c, "float32") for c in cols])

    def run(self, pend, drs=None, slots=None):
        """pend: per session (toks, H [R_i, D], P0) from its drafter's pending() (arena: with its drafters and slots; subset: drs = list of slot indices)
        -> _fn's drafts of the sessions (a static device tensor in graph mode)"""
        if drs is not None and drs and isinstance(drs[0], int):
            who = list(drs)
            if who != self._live_idx:
                key = tuple(who)
                sub = self._sub.pop(key, None)
                if sub is None:
                    while len(self._sub) >= self.MAX_SUB:
                        self._sub.pop(next(iter(self._sub)))
                    sub_drs = [self.all_drs[i] for i in who]
                    o = get_ops(self.OPS)
                    ref = pend[0][1] if pend else None
                    use_graph = (bool(self.graph) and not (ref is not None and o.is_tensor(ref) and o.capturing(ref))
                                 and not any(d._batch_refusal() for d in sub_drs))
                    sub = BatchMTPDraft(sub_drs, graph=use_graph, warmups=self.warmups, depth=self.depth, conf=self.conf)
                self._sub[key] = sub
                sub.graphs = self.graphs
                sub.took = self.__dict__.get("took")
                return sub.run(pend)
            drs = None
        elif drs is None and len(self.drs) != len(self.all_drs) and len(pend) == len(self.all_drs):
            pend = [pend[i] for i in self._live_idx]
        drs, self.pend = self.drs if drs is None else drs, pend
        for d, (_tk, H, P0) in zip(drs, pend):
            d.reserve_rows(P0 + int(H.shape[0]) + self.depth + 1)
        if self.ha is not None:
            self.ha.sync(slots, [d._on()[1] for d in drs])             # a store that grew just now: its new address, before the replay
        if self.ha is None:
            c = self.appends or any(d._kv_packed() for d in self.drs)
            if c != self.contig:
                self.contig, self.gf = c, None
        if self.appends and self.ha is None:
            out = self._run_fixed(pend)
            if out is not None:
                return out
            self.gf = None
        self._load(pend, slots)
        if self.graph:
            if self.gf is None:
                self.gf = get_ops(self.OPS).graph_fn(self._fn, self._caps, lambda: [m.state for m in self.group], warmups=self.warmups)
            if (took := self.__dict__.get("took")) is not None:
                took(self.gf)
            out = self.gf.run()
            return out if self.ha is None else out[:len(drs)]
        out = self._fn()
        if self.appends:
            get_ops(self.OPS).eval(out)                                  # lazy arrays: the drafts are read before their rows go
            if self.depth > 1:
                for d, snap in zip(self.drs, self.kept):
                    d._drop_chain(snap)
            self.drs[0]._settle_lanes(self.drs)
        return out

    def _run_fixed(self, pend):
        """the round of an appending KV as one captured graph, None: eager. Positions are inputs, so the graph reads and writes each lane's own store by
        pointer: it is keyed by those stores, and each lane's committed length is set on the host after the replay, as the eager rewinds leave it.
        Every round fills depth + 1 rows a lane, the pads being scratch like the chain's rows: one graph a set of lanes, not one (a warm-up run and a
        capture, each dearer than a round) for every backlog length a round happens to bring"""
        o, drs, R = get_ops(self.OPS), self.drs, self.depth + 1
        if o.TRACES or max(int(H.shape[0]) for _, H, _ in pend) > R or o.capturing(pend[0][1]) or not all(d._batch_capturable() for d in drs):
            return None
        for d, (_tk, _h, P0) in zip(drs, pend):
            d._before_replay(P0, R, self.depth)                         # room for the pad and chain rows, outside the graph
        H = pend[0][1]
        key = (R, self.depth, self.conf, H.dtype, tuple((o.state_caps(m.state), getattr(m, "rope_delta", 0)) for m in self.group))
        kept = self.graphs
        e = kept.pop(key, None)
        if e is None:
            while len(kept) >= self.MAX_GRAPHS:
                kept.pop(next(iter(kept)))
            b = draft_buffers(o, self.dev, len(drs) * R, max(1, self.depth - 1) * len(drs), int(H.shape[-1]), H.dtype, extra=len(drs))
            who = [None]                                                # the round replaying it: no drafter is held between rounds
            gf = o.graph_fn(lambda: who[0]._fn(), lambda: who[0]._caps(), lambda: [m.state for m in who[0].group], warmups=self.warmups)
            e = SimpleNamespace(b=b, who=who, gf=gf)
        kept[key] = e
        self.R, self.b, self.fixed, e.who[0], self.gf = R, e.b, True, self, e.gf
        try:
            self._load(pend)
            if (took := self.__dict__.get("took")) is not None:
                took(e.gf)
            out = e.gf.run()
        finally:
            self.b, self.fixed, e.who[0] = None, False, None
        for d, (_tk, h, P0) in zip(drs, pend):
            d._after_replay(P0, int(h.shape[0]), self.depth)
        return out
