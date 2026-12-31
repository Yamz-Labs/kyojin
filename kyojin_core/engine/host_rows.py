# SPDX-License-Identifier: MIT
"""The host-read table rows of a graph (engram / engram_qk / PLE n-gram nodes): which nodes read them, their row ids and THE read-ahead of every backend."""
from __future__ import annotations

import collections
import threading
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

from kyojin_core.engine.batch_decode_ops import tok_ints
from kyojin_core.engine.ngram_hash import ENGRAM_HP, engram_compute_ids, engram_peek_ids, ple_advance, ple_advance_many, ple_peek_ids

BLOCKS = ("ple_ngram", "engram_qk", "engram")
WARM_ROWS = 512                     # prompt rows of one background read: 60 ms of the drive a table


class _Background:
    """iterators of started reads, drained one read at a time, the first iterator first"""

    def __init__(self):
        self.todo, self.lock, self.busy = collections.deque(), threading.Lock(), False

    def add(self, reads) -> None:
        with self.lock:
            self.todo.append(reads)
            if self.busy:
                return
            self.busy = True
        self._next()

    def _next(self, _done=None) -> None:
        while True:
            with self.lock:
                if not self.todo:
                    self.busy = False
                    return
                reads = self.todo[0]
            try:
                fut = next(reads, None)
            except Exception:                                                  # noqa: BLE001  (a head start only: the pass that needs these rows reads them itself)
                fut = None
            if fut is not None:
                fut.add_done_callback(self._next)
                return
            with self.lock:
                self.todo.popleft()


_WARM = _Background()


class HostRows:
    def __init__(self, ex: Any) -> None:
        g = getattr(ex, "g", None) or getattr(getattr(ex, "p", None), "graph", None)
        self.ex, self._ple = ex, {}
        self.nodes = {b: [n for n in getattr(g, "nodes", ()) if n.block == b and n.state and "table" in n.weights] for b in BLOCKS}
        self.any = any(self.nodes.values())

    def ple_args(self, n: Any) -> dict[str, Any]:
        """the table and the hash parameters of a PLE node (host copies of its constants, made once)"""
        c = self._ple.get(n.state)
        if c is None:
            w, p = self.ex.w, n.params
            src = [w(n.weights[k]) for k in ("layer_multipliers", "head_vocab_sizes", "head_offsets")]
            host = [np.asarray(tok_ints(a), dtype=np.int64) for a in src]
            c = self._ple[n.state] = dict(table=w(n.weights["table"]), ngram_size=p["ngram_size"], heads_per_ngram=p["heads_per_ngram"],
                                          eos=int(p["eos_token_id"]), src=src, **dict(zip(("mult", "sizes", "offs"), host)))
        return c

    def _peek(self, block: str, n: Any, chunks: list[np.ndarray]) -> tuple[Any, list[np.ndarray]]:
        """(the table to read, the row ids of each chunk); only engram_qk advances (its state keeps the prepared ids of the first chunk for the run)"""
        st = self.ex.state.get(n.state)
        if block == "ple_ngram":
            a = self.ple_args(n)
            return a["table"], ple_peek_ids(st, chunks, a) if hasattr(a["table"], "prefetch") else []
        tb = self.ex.w(n.weights["table"])
        if block == "engram":
            return tb, engram_peek_ids(st, chunks, n.params) if hasattr(tb, "prefetch") else []
        if tb is None or not hasattr(st, "prepare"):
            return None, []
        ids = [st.prepare(chunks[0], tb.token_map)] + [st.peek(c, tb.token_map) for c in chunks[1:]]
        col = st.layer_ids.index(int(n.params["layer"]))
        return tb.rows, [np.ascontiguousarray(i[:, col]) for i in ids]

    def read_ahead(self, part: Any, nxt: Any = ()) -> None:
        """start the table reads of the forward about to run on `part` and of the one after it, `nxt` (empty = none), so they overlap the device
        work. Submitted chunk by chunk, then in layer order: a FIFO worker reads what the pass needs first. Rows already asked for by the previous
        forward are still pending in the table, which keeps the one request."""
        if not self.any:
            return
        chunks = [np.asarray(c, dtype=np.int64).reshape(-1) for c in (part, nxt) if c is not None and len(c)]
        if not chunks:
            return
        reads = []
        for block, nodes in self.nodes.items():
            for n in nodes:
                try:
                    table, ids = self._peek(block, n, chunks)
                except Exception:                                              # noqa: BLE001  (a peek that fails only costs the later synchronous read)
                    if block == "engram_qk":                                   # its history may have moved: not a peek
                        raise
                    continue
                reads += [(i, table, r) for i, r in enumerate(ids)]
        for _, table, r in sorted(reads, key=lambda x: x[0]):
            table.prefetch(r)

    def _reader(self, block: str, n: Any, ids: Any) -> tuple[Any, Callable[[int, int], np.ndarray]]:
        """(the table, rows(a, b) = the row ids of the positions a .. b of the prompt `ids`): from the prompt alone, no state is advanced"""
        if block == "engram_qk":
            tb = self.ex.w(n.weights["table"])
            return tb.rows, self.ex.state[n.state].reader(ids, tb.token_map, int(n.params["layer"]))
        ple = block == "ple_ngram"
        hp = self.ple_args(n) if ple else n.params
        before, peek = int(hp["ngram_size" if ple else "ngram"]) - 1, ple_peek_ids if ple else engram_peek_ids
        return hp["table"] if ple else self.ex.w(n.weights["table"]), \
            lambda a, b: peek({"toks": np.asarray(ids[max(0, a - before):a], dtype=np.int64)}, [np.asarray(ids[a:b], dtype=np.int64)], hp)[0]

    def warm(self, ids: Any, start: int, at: Callable[[], int | None], share: int = 1) -> None:
        """Bring the table rows of the prompt rows start .. of `ids` into the tables' row caches while other prompts are read: the drive (145K random reads a
        second, 24 to 48 of them a prompt row) is the slower half of a cold pass. In pieces, one at a time and in the order the prompts came, on the
        tables' own read-ahead thread: a pass asks there too, so no row is read twice, and it waits for one piece at most. at() = the first row the
        prompt has still to read, None once it is gone: the pieces behind it are left out. share: prompts that may wait at once, each takes its part of the caches"""
        jobs = []
        for block, nodes in self.nodes.items():
            for n in nodes if start < len(ids) else ():
                table, rows = self._reader(block, n, ids)
                if (most := getattr(table, "warm_rows", int)()):
                    jobs.append((table, rows, start + most // (rows(start, start + 1).size * max(1, share))))

        def reads():
            for a in range(start, min(len(ids), max(end for *_, end in jobs)), WARM_ROWS):
                b = min(len(ids), a + WARM_ROWS)
                for table, rows, end in jobs:
                    if (now := at()) is None:
                        return
                    if now < b <= end:
                        r = rows(a, b)
                        yield table.warm(r, r.size * (min(end, len(ids)) - b) // (b - a))
        if jobs:
            _WARM.add(reads())

    def hash_ple(self, tok: Any) -> list[tuple]:
        """advance every PLE node by the rows `tok` -> [(state, table, row ids [T, n_heads])]"""
        out = []
        for n in self.nodes["ple_ngram"]:
            st, a = self.ex.state[n.state], self.ple_args(n)
            out.append((st, a["table"], ple_advance(st, tok, a)[0]))
        return out

    def hash_engram(self, tok: Any, take=lambda st: True, step: bool = False) -> list[tuple]:
        """advance every `engram` node (whose state `take`s it) by the rows `tok` and start all their reads
        -> [(node, state, table, row ids, validity)]
        step: a decode / verify step, whose rows are waited for at once: every site's missing rows are asked of the drive here, before any wait
        (table.begin), so it serves them together instead of a site after the other"""
        out = []
        for n in self.nodes["engram"]:
            st = self.ex.state.get(n.state)
            if not isinstance(st, dict) or not take(st):
                continue
            tbl = self.ex.w(n.weights["table"])
            ids, valid = engram_compute_ids(tok, st, **{k: n.params[k] for k in ENGRAM_HP})
            if hasattr(tbl, "prefetch") and not (step and hasattr(tbl, "begin") and tbl.begin(ids)):
                tbl.prefetch(ids)
            out.append((n, st, tbl, ids, valid))
        return out


def host_rows(ex: Any) -> HostRows:
    """the HostRows of an executor, made once"""
    h = ex.__dict__.get("_host_rows")
    if h is None:
        try:
            owner = weakref.proxy(ex)                               # its owner: a strong reference is a cycle, and a closed session keeps its KV
        except TypeError:                                           # an owner without weak references (a SimpleNamespace before Python 3.14)
            owner = ex
        h = ex._host_rows = HostRows(owner)
    return h


def _one_hash(a: dict, b: dict) -> bool:
    """do two PLE nodes hash alike into one table (the same weight objects)"""
    return (a is b or all(a[k] == b[k] for k in ("ngram_size", "heads_per_ngram", "eos")) and a["table"] is b["table"]
            and all(x is y for x, y in zip(a["src"], b["src"])))


def hash_ple_round(exs: list, toks: list) -> list[list[tuple]]:
    """[host_rows(ex).hash_ple(t)] of a round: a node the executors share is hashed once for all of them when they read as many tokens"""
    hs = [host_rows(ex) for ex in exs]
    nodes = [h.nodes["ple_ngram"] for h in hs]
    if len(hs) < 2 or len({len(t) for t in toks}) > 1 or len({len(n) for n in nodes}) > 1:
        return [h.hash_ple(t) for h, t in zip(hs, toks)]
    cols = []
    for ns in zip(*nodes):
        sts, args = [h.ex.state[n.state] for h, n in zip(hs, ns)], [h.ple_args(n) for h, n in zip(hs, ns)]
        if all(_one_hash(args[0], a) for a in args[1:]):
            ids = ple_advance_many(sts, toks, args[0])
        else:
            ids = [ple_advance(st, t, a)[0] for st, t, a in zip(sts, toks, args)]
        cols.append([(st, a["table"], i) for st, a, i in zip(sts, args, ids)])
    return [list(s) for s in zip(*cols)] if cols else [[] for _ in hs]


def read_ahead_lanes(exs: list, parts: list, joined: bool = True) -> None:
    """read_ahead of a batched pass, executor i about to run the rows parts[i]. Executors that share their engram_qk tables: ONE request per table
    of all their ids in lane order when the pass runs that block once for all of them (`joined`), else one a lane: a table hands a read-ahead over for
    the very ids it was asked for, anything else is read from the drive a second time."""
    hs = [host_rows(ex) for ex in exs]
    qk = hs[0].nodes["engram_qk"]
    sites = lambda h: [(n.state, id(h.ex.w(n.weights["table"]))) for n in h.nodes["engram_qk"]]  # noqa: E731
    if len(hs) < 2 or not qk or any(h.nodes["engram"] for h in hs) or any(sites(h) != sites(hs[0]) for h in hs[1:]):
        for h, part in zip(hs, parts):
            h.read_ahead(part)
        return
    if not parts[0]:
        return
    for n in qk:
        got = [h._peek("engram_qk", n, [np.asarray(part, dtype=np.int64).reshape(-1)]) for h, part in zip(hs, parts)]
        if all(table is not None for table, _ in got):
            for r in [np.concatenate([ids[0] for _, ids in got])] if joined else [ids[0] for _, ids in got]:
                got[0][0].prefetch(r)
