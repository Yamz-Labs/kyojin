"""THE batched decode body of every backend: one program state machine (Programs.call: warm -> build under a state snapshot -> pinned eager on failure ->
bounded LRU), used by the two ways a round becomes a program:
  captured graphs  Round records the eager step once and replays it over static buffers; solo / batch / arena / mix / call are its row layouts
                   (`self.o` is the backend's op table: its graph, RNG and allocator primitives)
  compiled rounds  a lazy-array backend traces the round (program_round: the step, launch and verify of 1..N lanes)
Both walk the graph with graph/batch.run_batch. No array library here."""
import copy
import collections
import contextlib
import functools
import sys
import threading
import time
import weakref

import numpy as np

from kyojin_core.graph.ops import ops_of
from kyojin_core.graph.token_guard import token_argmax
from kyojin_core.graph.tree_rows import TREE, TreeRows
from kyojin_core.engine.gc_gate import no_gc
from kyojin_core.engine import ced, decode_plan
from kyojin_core.engine.decode_plan import row_room
from kyojin_core.engine.lanes import is_oom
from kyojin_core.engine.batch_decode_ops import split_rows, tok_ints
from kyojin_core.engine.late_rows import LateRows
from kyojin_core.engine.decode_plan import (
    can_pool_qsa_tail, cap_sig, compute_seg_offsets, flush_pool_state, lane_ok, restore_state, row_positions,
    shared_ple_nodes, shared_row_tables, collect_arrays, taps_concat)
from kyojin_core.engine.host_rows import BLOCKS as HOST_BLOCKS, hash_ple_round, host_rows, read_ahead_lanes
from kyojin_core.graph import head_screen
from kyojin_core.graph.flat_rows import FlatRows, grid_width, layout as flat_layout, total_for, verify_totals
from kyojin_core.kv import own_rows, shared_rows
from kyojin_core.spec.state_iface import head_pick

def rollback(states, snap):
    """snapshot the mutable state containers -> undo() puts them back in place (a failed trace / capture leaves no half-written state)"""
    snaps = [snap(st) for st in states]

    def undo():
        for sn in snaps:
            restore_state(sn)
    return undo


class Programs:
    """THE program state machine of every backend (a captured graph or a traced function is one "program") over the owner's dicts: live {key: program
    entry} (insertion-ordered LRU), seen {key: eager runs}, pinned {keys that stay eager: their build failed}. oom = the back-off of builds that ran out of memory, apart from `seen` (whose `max_seen` trim
    clears it); an owner that makes a Programs per call passes a dict it keeps. `owner` names it in /health."""

    def __init__(self, live, seen, pinned, owner: str = "graph", *, oom: dict | None = None):
        self.live, self.seen, self.pinned, self.owner = live, seen, pinned, owner
        self.oom = {} if oom is None else oom

    def admit(self, key, after: int, *, no_key=None, max_seen: int = None, has_existing: bool = False, once: bool = False) -> str:
        """what a key with no live program does now: "pinned" (`no_key`, default the key, failed to build: eager for good), "warm" (run it eagerly:
        one of its first `after` uses, recorded here) or "build". once: a key warms only the first time it is ever seen"""
        k = key if no_key is None else no_key
        if k in self.pinned:
            return "pinned"
        wait = self.oom.get(("wait", k), 0)
        if wait > 0:                                                   # a build ran out of device memory: eager for a while, then built again
            self.oom[("wait", k)] = wait - 1
            return "pinned"
        n = self.seen.get(key, 0) + 1
        if n <= max(0, after) and not has_existing:
            if max_seen and len(self.seen) >= max_seen:
                self.seen.clear()
            self.seen[key] = n
            return "warm"
        if not once:
            self.seen.pop(key, None)
        return "build"

    def keep(self, key, entry, cap: int) -> None:
        self.live.pop(key, None)
        self.live[key] = entry
        while len(self.live) > cap:
            self.live.pop(next(iter(self.live)))

    def call(self, key, *, run, build, eager, after: int = 0, no_key=None, states=None, snap=None, keep_max: int | None = None, siblings=None,
             msg: str = "", **warm):
        """THE step of every program -> (its result, True) or (eager(warm), False).
          live key    run(entry)
          new key     admit(): eager while it warms (warm = this run is its warm-up) or once its build failed, else build() -> (entry, result)
          a failed build (a capture, or a lazy trace at its first call) puts back the `states()` it half wrote, counts its reason (/health), pins
          `no_key` (default the key) eager and drops the live programs siblings(key, entry) names; the step then runs eagerly.
        keep_max: the LRU bound of the live programs; None = run / build keep the entry themselves (a captured round: its slot)"""
        entry = self.live.get(key)
        if entry is not None:
            if keep_max is not None:
                self.keep(key, entry, keep_max)                 # LRU: a hit is the last used
            return run(entry), True
        todo = self.admit(key, after, no_key=no_key, **warm)
        if todo != "build":
            return eager(todo == "warm"), False
        undo = rollback(states(), snap) if states is not None else None
        failed = False
        try:
            entry, out = build()
        except Exception as e:                      # noqa: BLE001 - counted and reported; the eager step raises again if the build was not the cause
            failed = True
            if undo is not None:
                undo()
            k = key if no_key is None else no_key
            if e.oom if isinstance(e, Unwound) else is_oom(e):
                fails = self.oom.get(("fails", k), 0) + 1
                self.oom[("fails", k)] = fails
                self.oom[("wait", k)] = min(OOM_RETRY_USES << min(fails - 1, 16), OOM_RETRY_MAX)
            else:
                self.pinned.add(k)
            if not isinstance(e, Unwound):
                record_fallback(self.owner, e)
                if msg:
                    print(msg.format(exc_type=type(e).__name__, exc_msg=str(e)[:300]), flush=True)
            for k in [k for k, v in self.live.items() if siblings is not None and siblings(k, v)]:
                self.live.pop(k)
        if failed:                                  # outside the handler: the traceback no longer holds the failed build's arrays
            return eager(False), False
        if keep_max is not None:
            self.keep(key, entry, keep_max)
        return out, True


class Unwound(Exception):
    """a build that failed and has already undone and counted itself (capture_into)"""

    def __init__(self, key, oom: bool = False):
        super().__init__(key)
        self.oom = oom


OOM_RETRY_USES, OOM_RETRY_MAX = 8, 1024        # eager uses of a key before its build is tried again after an OOM, doubled per failure


_MIX_STATE = threading.local()
CAPTURE_FALLBACKS = collections.Counter()      # owner class -> graph captures that failed and fell back to eager (GET /health: graph_capture_fallbacks)
_LAST_CAPTURE_ERROR: list = [None]
INJECT_SEEN = collections.Counter()
INJECT = {}                                    # test hook: {(owner, n): "head" | "body"} makes the n-th capture of that owner fail (empty in production)
CAPTURE_WARMUPS = collections.Counter()        # owner class -> eager runs of a NEW capture key before its capture (GET /health: graph_capture_warmups)
CAPTURE_WARMUP_MS = collections.Counter()


def inject_fault(owner: str, nth: int):
    """-> None, "head" (the capture fails before the body runs) or "body" (the capture is invalidated, then the body still runs, so the first
    launch that sees the invalidated capture is whatever the body launches first, native kernels included); read from `INJECT`"""
    return INJECT.get((owner, nth))


def next_fault(owner: str):
    INJECT_SEEN[owner] += 1
    return inject_fault(owner, INJECT_SEEN[owner])


def record_warmup(owner, ms):
    CAPTURE_WARMUPS[owner] += 1; CAPTURE_WARMUP_MS[owner] += ms


def record_fallback(owner, err) -> str:
    """count a step that could not be captured / traced, and say it in the server log: /health alone is read by nobody while it serves"""
    CAPTURE_FALLBACKS[owner] += 1
    _LAST_CAPTURE_ERROR[0] = f"{owner}: {type(err).__name__}: {(str(err).splitlines() or [''])[0][:200]}"
    print(f"graph capture failed, step runs eager: {_LAST_CAPTURE_ERROR[0]}", file=sys.stderr, flush=True)
    return _LAST_CAPTURE_ERROR[0]


def capture_warmups() -> dict:
    """per-new-key warm-up counters for /health: {"enabled", "count", "ms_total", "ms_mean", "by_owner": {owner: [count, ms_total]}}"""
    n = sum(CAPTURE_WARMUPS.values()); ms = sum(CAPTURE_WARMUP_MS.values())
    return {"enabled": True, "count": n, "ms_total": round(ms, 2), "ms_mean": round(ms / n, 2) if n else None,
            "by_owner": {k: [CAPTURE_WARMUPS[k], round(CAPTURE_WARMUP_MS[k], 2)] for k in CAPTURE_WARMUPS}}


def capture_fallbacks() -> dict:
    """failed-capture counters for /health: {"count": total, "by_owner": {...}, "last_error": str | None}"""
    return {"count": sum(CAPTURE_FALLBACKS.values()), "by_owner": dict(CAPTURE_FALLBACKS), "last_error": _LAST_CAPTURE_ERROR[0]}


def in_mix_graph() -> bool:
    """True inside the body of a mix Round (both eager warmup and CUDA graph capture) so kernels match between warmup and capture."""
    return bool(getattr(_MIX_STATE, "active", False))


@contextlib.contextmanager
def mix_graph_scope():
    prev = getattr(_MIX_STATE, "active", False)
    _MIX_STATE.active = True
    try:
        yield
    finally:
        _MIX_STATE.active = prev


def _rec_key(st, k):
    """(rows, pointer) of a per-row verify record: a disarm + re-arm (state_iface.disarm_states) reallocates it at the same rows -> recapture"""
    t = st.get(k)
    return (int(t.shape[0]), t.data_ptr()) if t is not None else 0


def index_side(st, rows):
    from kyojin_core.backends.tokidx_static import side
    return side(st, rows)


# the stores a captured step reads and writes by pointer, every state kind (the per-row verify records: _rec_key)
STORES = ("kk", "vv", "sk", "sv", "k", "v", "ks", "base", "tq_kw", "pk", "gt_buf", "ik_buf", "blk_k", "tail_k", "conv", "rec", "hist", "S")


def store_key(st):
    """where the stores of one state are: a buffer replaced at the same capacity (a slot arena adopts the state, a clone, a shrink) is another capture key.
    A graph replayed on the old one writes into memory the allocator may have given to another state"""
    return tuple(st[k].data_ptr() for k in STORES if hasattr(st.get(k), "data_ptr"))


def state_caps(states, rows=None):
    """the capture key of a session's states; rows: the rows it runs in the pass, None = unknown"""
    caps, at = [], []
    for st in states.values():
        if not isinstance(st, dict):
            continue
        at.append(store_key(st))
        if "ikbuf" in st:
            caps.append(("ikbuf", st["ikbuf"].shape[0], st["ikbuf"].data_ptr(), index_side(st, rows)))     # read by pointer in the captured step
        elif "kk" in st:
            caps.append(("kk", st["kk"].shape[1]))
        elif "_tqfmt" in st:                                          # TurboQuant store (kv/tq_static.py): the pool capacity sets the split grid
            caps.append(("tq", st["tq_kw"].shape[2]))
        elif "k" in st and "n" in st:
            caps.append(("k", st["k"].shape[0]))
        elif "pk" in st and "gt_buf" in st:
            caps.append(("pk", st["pk"].shape[0], _rec_key(st, "_grec"), int(st.get("_qcap", 0))))   # the score window is baked into the graph
        elif "blk_k" in st and "tail_k" in st:
            caps.append(("blk_k", st["blk_k"].shape[0], _rec_key(st, "_trec"), int(st.get("_qcap", 0))))   # the score window is baked into the graph
        elif "ring_buf" in st and "pool" in st:
            caps.append(("swa_pool", st["ring_buf"].shape[0], st["pool"].shape[0], st["ring_buf"].data_ptr(), st["pool"].data_ptr(),
                         int(st["_rrec"].shape[0]) if "_rrec" in st else 0))
        elif "hist" in st and "S" in st:
            caps.append(("kda", _rec_key(st, "_hrec"), _rec_key(st, "_srec"), _rec_key(st, "_zrec")))
        elif "conv" in st and "rec" in st and "_zrec" in st:
            caps.append(("gdn", _rec_key(st, "_zrec")))                  # a one-session graph settles the kept rows it was captured with
        elif "conv" in st and "toks" in st:
            caps.append(("ple", _rec_key(st, "_crec")))
    caps.append(("at", *at))
    caps.extend(pos_tables())
    return tuple(caps)


def pos_tables():
    """position tables a captured step reads by pointer (glue_triton rope cos / sin): a regrown table changes the key -> recapture"""
    mod = sys.modules.get("kyojin_core.backends.cuda.glue_triton")       # only once loaded (no triton import for a torch-ref state)
    return (("rope", mod.table_key()),) if mod is not None and hasattr(mod, "table_key") else ()


def window_free(key):
    """a capture key without its score-window fields (`_qcap`, the last item of a ('pk' | 'blk_k', ...) entry) and without the side of the top-K its token
    index was on (the last item of an ('ikbuf', ...) entry; trunk state_caps and head PackMTPDrafter.state_caps alike): two keys equal here address the same buffers, so a graph captured for either stays valid"""
    if isinstance(key, tuple):
        if key and isinstance(key[0], str) and key[0] in ("pk", "blk_k", "ikbuf"):
            return key[:-1]
        return tuple(window_free(k) for k in key if not (isinstance(k, tuple) and k[:1] == ("head_pick",)))      # the screened head reads the same state buffers
    return key


def passing_key(key) -> bool:
    """a key taken while a token index crosses its top-K, rows unknown (('ikbuf', ...) entries whose side is a count, index_side): each count holds for one
    round of one reply, so a program built for it is not run again. Such a step runs eagerly and the program in the slot stays. A side of 0 or
    MOST_ROWS (all one way or the other) and a yes / no side (rows known) come back with every reply: those are captured"""
    if not isinstance(key, tuple):
        return False
    if key[:1] == ("ikbuf",):
        from kyojin_core.backends.tokidx_static import MOST_ROWS
        return type(key[-1]) is int and 0 < key[-1] < MOST_ROWS
    return any(passing_key(k) for k in key)


def set_window(st, need, ratio):
    """score window of a block-pooled indexer state (QSA blk_k, k-pool pk): `_qcap` = the live length (+ rows) in blocks, rounded up to a power-of-two bucket of
    QSA_WINDOW_BLOCKS at least and capped at the buffer. Part of the capture key (state_caps): a replay can never outgrow it."""
    buf = st["blk_k"] if "blk_k" in st else st["pk"]
    need_p = int(need) // int(ratio) + 2
    win = QSA_WINDOW_BLOCKS
    while win < need_p:
        win *= 2
    st["_qcap"] = min(int(buf.shape[0]), win)


def set_index_window(st, need):
    """score window of a block-pooled indexer state (k-pool pk + gt_buf, QSA blk_k + tail_k), trunk or head, for positions < `need`: the captured step scores the first `_qcap`
    blocks, not the whole buffer, which is sized for the served ctx (reserve_floor). `_qcap` is part of the capture key (state_caps; a head: PackMTPDrafter.state_caps),
    so a replay can never outgrow it. Any other state: untouched."""
    if not isinstance(st, dict):
        return
    if "pk" in st and "gt_buf" in st:
        set_window(st, need, int(st["gt_buf"].shape[0]))
    elif "blk_k" in st and "tail_k" in st:
        set_window(st, need, int(st["tail_k"].shape[0]))


def fix_state_n(states, end_n):
    for st in states.values():
        if not isinstance(st, dict):
            continue
        if ("kk" in st or "k" in st or "pk" in st or "blk_k" in st or "_tqfmt" in st or "ikbuf" in st) and "n" in st:
            st["n"] = end_n
        if "ring_buf" in st and "n" in st:
            st["n"] = end_n
            r_p = int(st.get("_ratio") or 0)
            if r_p > 0:
                st["np"] = end_n // r_p
        if "_tqfmt" in st:
            st["tq_hi"] = end_n                                       # the captured step wrote the ring up to end_n
        if "ring" in st and isinstance(st.get("p"), dict):
            for off in list(st["p"].keys()):
                st["p"][off] = end_n


QSA_WINDOW_BLOCKS = 8192            # smallest score window (blocks; 32K positions at r=4), doubling above: a bucket crossing recaptures every captured width (~0.4 s), so few and late.
#                                     Not more: past 8192 scores a row the one-launch top-n (ext/portable_glue.try_portable_topn) hands over to a sort
# graphs a slot keeps per score-window bucket (Round._park): requests of alternating lengths (8K / 10K) used to recapture every verify width + the
# draft chain (fn Strix Halo: 0.66-0.77 s inside each request's decode, 12 %); 0 = recapture on each window change (the old behaviour)
GRAPH_WINDOW_KEYS = 3


def graph_of(ex):
    return getattr(ex, "g", None) or getattr(getattr(ex, "p", None), "graph", None)


def argmax_pick(logits):
    """Device-only greedy sampler: rows [R, V] (or one row) -> long ids on the same accelerator, so it is capture-safe; no host read, the
    caller reads the static output once."""
    return token_argmax(logits)


def capture_into(o, g, fn, pool=None, owner="graph", states=()):
    """capture fn() into the graph g of op table `o` -> fn's outputs, or None when the capture failed (an op not permitted while capturing, an
    invalidated capture, ...). The graph context's own exit skips restoring the caller's stream when capture_end raises, and the allocator then
    keeps routing allocations into the graph pool: every later request on the engine fails (the 4u@8K cascade down to an OOM). Here a failure is
    fully unwound instead: the capture is ended, the stream restored, the pool routing ended, the device synced, the error counted. The body is
    real Python, so the host state it touched is put back too: `states` (dicts, e.g. every executor's .state, a drafter's head state) are
    snapshotted before and restored on failure, and the device RNG state is restored (a capture advances it), so the eager rerun the caller does
    next sees exactly the pre-capture host + RNG state. Never raises for a capture error; the caller reruns the step eagerly and keeps that
    capture key eager-only."""
    undo = rollback([st for st in states if isinstance(st, dict)], lambda st: decode_plan.snap_state(st, o.tensor_type))
    rng = o.rng_state()
    ctx = o.graph_scope(g, pool)
    clear_blas = getattr(o, "clear_blas_workspaces", None)
    inject = next_fault(owner)
    _MIX_STATE.capture_oom = False
    quiet = no_gc()                                 # a gc pass during the capture, on any thread, can free a cycle holding an older graph: its reset
    quiet.__enter__()                               # invalidates the capture ('function reset'), and on ROCm its destructor ends the process
    try:
        if clear_blas is not None:                  # clear cached BLAS workspaces so this graph allocates its own in its pool
            clear_blas()
        try:
            ctx.__enter__()
        except Exception:                           # it had switched to the capture's stream before the begin that failed
            with contextlib.suppress(Exception):
                ctx.stream_ctx.__exit__(None, None, None)
            raise
        err = out = None
        try:
            if inject == "head":
                o.synchronize()                     # test hook: a real op not permitted while capturing (invalidates this capture)
            elif inject == "body":
                try:
                    o.synchronize()                 # invalidates the capture; the body then runs on the invalidated stream
                except Exception:                   # noqa: BLE001
                    pass
            out = fn()
        except Exception as e:                      # noqa: BLE001 - any failure inside the capture: unwind, then eager
            err = e
            o.unwind_queues()                       # the body may have died with a side queue open (graph/side_queue)
        try:
            g.capture_end()
        except Exception as e:                      # noqa: BLE001
            err = err or e
        finally:
            ctx.stream_ctx.__exit__(None, None, None)
    finally:
        if clear_blas is not None:                  # drop the captured workspace ref so ScratchPool sees no leftover and later graphs do not alias it
            with contextlib.suppress(Exception):
                clear_blas()
        quiet.__exit__(None, None, None)
    if err is None:
        return out
    out = None
    _MIX_STATE.capture_oom = is_oom(err)
    for cleanup in (lambda: o.end_pool_routing(g), o.synchronize):    # the routing is already ended after a Python error
        try:
            cleanup()
        except Exception:                           # noqa: BLE001
            pass
    undo()
    o.reset_generator_capture()
    try:
        o.set_rng_state(rng)
    except Exception as e:                          # noqa: BLE001 - reported, the eager rerun is then a valid sample, not an identical one
        print(f"graph capture fallback: RNG state not restored: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    record_fallback(owner, err)
    return None


class Round:
    """THE captured round: one warm / capture / fallback / replay over static buffers, on a ROW LAYOUT (self.seg = rows per session). Built by
      solo        one session, T == 1 decode or a verify of `rows` rows (the executor's own pass; run(tok, p) -> the graph outputs)
      batch       N sessions x `rows`: row block i = session i at its own position, row-wise blocks once on all rows, stateful blocks per session
      slot_arena  a batch over the slot arena (graph/arena.py): ONE capture per row bucket, whatever sessions fill it (rows_meta = execs, slots,
                  deltas); a join / leave / KV grow never recaptures
      mix         decode rows of the running sessions + one prefill slice of a joiner (seg_lens). No padding: a padded slice row would advance the
                  joiner's recurrent state, so a layout is captured only after it repeats (`warmups`)
      call        a callable over STATIC device buffers (inputs written by the caller before run()); key_fn() -> hashable: a change recaptures
    `o` (the backend's op table) gives the graph, RNG, allocator and buffer primitives."""
    o = None
    tree_in = None                                                  # (depths, ancestors) of a draft tree's rows
    _parked = {}                                                    # empty default, never mutated (slots built without __init__); _park makes its own
    n_swap = 0
    n_capture = 0
    last_replayed = False
    graphs = True
    at = None                                                       # arena: the slot of a one-row step (SlotArena.lone)
    flat = None                                                     # graph/flat_rows.FlatRows: every session its own number of drafts, `total` rows in all
    _late = None                                                    # engine/graph_decode_inputs.LateRows of the step being run

    def __init__(self, kind: str, owner: str, warmups=2, pool=None):
        self.kind, self._owner, self.pool = kind, owner, pool         # pool: () -> graph pool handle, shared by graphs that never replay concurrently
        self.warm, self.seen = int(warmups), 0
        self.g = self.key = self.out = self.outs = None
        self.n_eager = self.n_replay = self.n_capture = self.n_swap = 0
        self.last_replayed = False
        self._eager_keys = set()                                    # capture keys whose capture failed: those steps run eager (graph_capture_fallbacks)
        self._warm_keys = {}                                        # capture keys already run eagerly once (_may_warm)
        self._parked = {}                                           # key -> (graph, out) kept across score-window buckets (_park)

    _rd = None                                                        # the rope delta input of a layout (_layout)

    def _layout(self, execs, seg, wrap=None, dev=None, pin=True, stages=True, total=None):
        """static step inputs of the row layout `seg` over `execs` + the host stages of the rows a capture cannot fetch itself. total: the pass runs
        that many flat rows, shared out anew at each run (seg = the most rows a session may have)"""
        o = self.o
        self.execs, self.seg = list(execs), seg
        self.N, self.rows = len(self.execs), seg[0]
        self.wrap = wrap or contextlib.nullcontext                   # context of every eager / captured run (spec verify: state_iface.verify_pass)
        G, dev = sum(seg), o.dev if dev is None else dev
        S = self.total = G if total is None else int(total)
        if total is None:
            self.tok, self.pos, shape = o.zeros(S, dev), o.zeros(S, dev), (2, S)
        else:                                                        # one buffer, one copy: gi, the grid's positions, fi, the rows' positions, their tokens
            shape = (3 * G + 3 * S,)
            ix = self._ix = o.zeros(shape[0], dev)
            self.flat = FlatRows(seg[0], ix[:G], ix[2 * G:2 * G + S], ix[G:2 * G], query=ix[2 * G + 3 * S:])
            self.pos, self.tok = ix[2 * G + S:2 * G + 2 * S], ix[2 * G + 2 * S:2 * G + 3 * S]
        self._ar = o.arange(S, dev)
        self._h, self._h2 = o.pinned(shape, pin=pin), o.pinned(shape, pin=pin)
        self._rd = o.rope_delta(graph_of(self.execs[0]), S, dev)
        self._stage, self._estage, self._ple_bufs = [], None, {}
        if stages:
            self._stage = [st for st in (o.row_stage(ex, self.rows, dev) for ex in self.execs) if st.active]     # engram / PLE rows per session
            es = o.row_stage(self.execs[0], S, dev, embed=True)      # host-gathered embed rows of the whole step (else the capture copies unpinned host rows)
            self._estage = es if es.active else None
        return self

    @classmethod
    def solo(cls, ex, warmups=2, rows=1, wrap=None, pool=None, pick=None, tree=False):
        """tree: the rows are a draft tree (spec/tree.py), its depths and ancestor mask two more static inputs"""
        r = cls("solo", "GraphDecode", warmups, pool)
        r.ex, r.pick = ex, pick                                      # pick: device sampler (logits [rows, V] -> [rows] long) captured with the layers
        r._layout([ex], [int(rows)], wrap, str(getattr(getattr(ex, "be", None), "dev", None) or cls.o.dev))
        r.tree_in = r.o.tree_buffers(r.pos, r.rows) if tree else None
        return r

    @classmethod
    def batch(cls, execs, warmups=2, rows=1, wrap=None, total=None):
        execs = list(execs)
        return cls("batch", "BatchGraphDecode", warmups)._layout(execs, [int(rows)] * len(execs), wrap, total=total)

    @classmethod
    def slot_arena(cls, ex0, arena, bucket, warmups=2, rows=1, wrap=None, total=None):
        body = copy.copy(ex0)                                        # its graph and weights only: a bucket outlives the session it was built from, whose stores must go with it
        body.state = {}
        body.rope_delta = 0                                          # nor its delta: a step feeds its rows' own (RopeDelta)
        r = cls("arena", "ArenaGraphDecode", warmups)._layout([body] * int(bucket), [int(rows)] * int(bucket), wrap, total=total)
        r.arena, r.rows_meta, r.n_live = arena, None, 0
        r._stage = []                                                # its rows are the live sessions' (_stage_arena): the template shares session 0's row hashes
        r.slots, r._hs, r._hs2 = r.o.slots(r.N, arena.dummy), r.o.pinned_i32(r.N), r.o.pinned_i32(r.N)
        r.ctx_b = 1024                                               # host bound on every row's length (pow2): sizes the attention split grid, part of the capture key
        return r

    @classmethod
    def mix(cls, execs, seg_lens, warmups=2, device=None, pool=None, keep_rows=False):
        r = cls("mix", "MixGraphDecode", warmups, pool)
        dev = cls.o.device(device or cls.o.dev)
        r.graphs = dev.type == cls.o.dev                             # CPU: the same static-buffer path, always eager (tests)
        r.dev, r.keep_rows = dev, bool(keep_rows)
        r._layout(execs, [int(x) for x in seg_lens], mix_graph_scope, dev, pin=r.graphs, stages=False)
        r.hidx = cls.o.tensor([e - 1 for e in compute_seg_offsets(r.seg)[0][1:]], dev)
        return r

    @classmethod
    def call(cls, fn, key_fn=None, warmups=2, states=None, pool=None):
        from kyojin_core.spec.state_iface import draft_fn
        kf = key_fn or (lambda: None)

        def scoped():                                                # trunk-staged embed rows are not this call's rows (state_iface.draft_fn)
            with draft_fn():
                return fn()
        r = cls("call", "GraphFn", warmups, pool)
        r.body, r.key_fn = scoped, (lambda: (kf(), pos_tables()))    # a regrown rope table recaptures here too
        r.states_fn = states or (lambda: ())                         # -> the host state dicts fn mutates (restored if a capture fails)
        return r

    _h2 = _hs2 = None

    def turn(self) -> None:
        """the host input buffers by turns: a run may be queued while the one before it still reads its own (launch-ahead, one step in flight)"""
        if self._h2 is not None:
            self._h, self._h2 = self._h2, self._h
        if self._hs2 is not None:
            self._hs, self._hs2 = self._hs2, self._hs

    def feeds_itself(self) -> bool:
        """a captured round whose every input row can stay on the device: the tokens of the last run may feed the next one unread"""
        return self.g is not None and self.inputs_stay()

    def inputs_stay(self) -> bool:
        """no input row of this layout is staged from the host (engram / PLE rows, a host embed table), captured or not"""
        return not self._stage and (self._estage is None or not self._estage.host_embed())

    # ---- what the layout decides: the capture key, the states a capture mutates, the eager body
    def _caps(self):
        if self.kind == "call":
            return self.key_fn()
        rope = self._rd.key() if self._rd else ()
        if self.kind == "arena":
            return (("arena", self.arena.version, self.N, self.rows, self.ctx_b, self.at),) + tuple(pos_tables()) + head_screen.key() + rope
        return tuple(c for ex, n in zip(self.execs, self.seg) for c in state_caps(ex.state, n)) + head_screen.key() + rope

    def _states(self):
        if self.kind == "call":
            return self.states_fn()
        return [] if self.kind == "arena" else [ex.state for ex in self.execs]

    def _eager(self):
        """the body of a step, run eagerly or recorded by a capture: solo -> the graph outputs, call -> fn's, else (logits, every graph output)"""
        if self.kind == "call":
            return self.body()
        with self.wrap():
            if self.kind == "solo":
                out = self.ex.run(tokens=self.tok, pos=self.pos, head_rows="last" if self.rows == 1 else "all", **self._rd.feed(self.pos),
                                  **({} if self.tree_in is None else {TREE: TreeRows(self.pos, *self.tree_in)}))
                return out if self.pick is None else self.o.with_picked(out, self.pick, self.rows, self.tok.device)
            if self.kind == "mix":
                return self._walk(len(self.seg), seg_lens=self.seg, head_idx=self.hidx, keep_rows=self.keep_rows)
            if self.kind == "arena":
                self.arena.max_kv, self.arena.at = self.ctx_b, self.at
                return self._walk(self.total, rows=self.rows, arena=self.arena, slots=self.slots, flat=self.flat)
            return self._walk(self.total, rows=self.rows, flat=self.flat)

    def _walk(self, n_out, **more):
        """the one walker over this round's static tokens / positions -> (logits [n_out, V], every graph output)"""
        from kyojin_core.graph.batch import run_batch
        o = run_batch(self.execs, tokens=self.tok, pos=self.pos, **more, **self._rd.feed(self.pos))
        return o["logits"].reshape(n_out, -1), o

    # ---- one step
    def _stage_rows(self, toks, ks=None):
        """engram / PLE rows of every session (host-hashed) and host-table embed rows into static device buffers, before the step. -> the call that ends it,
        right before the launch (stage_ple), or None. ks: the embed rows are the flat ones, a session's own block is staged whole"""
        emb = self._estage is not None and self._estage.host_embed()
        if not (self._stage or emb):
            return None
        M, tv = self.rows, tok_ints(toks)
        by_ex = {id(st.ex): st for st in self._stage}
        stages = [by_ex.get(id(ex)) for ex in self.execs]
        work = [(st, tv[i * M:(i + 1) * M]) for i, st in enumerate(stages) if st is not None]
        ple = [(st, t) for st, t in work if st._ple_nodes]
        rest = None
        if ple:
            rest = self.o.stage_ple(*zip(*ple), None if self.kind == "solo" or len(ple) < len(stages) else self._ple_bufs)
        if getattr(self, "graphs", False) and hasattr(getattr(self, "o", None), "in_capture"):   # a graph that can be cut: each table's rows are waited for where they are read
            self._late = late = LateRows(work)
            for node_id in late.nodes:
                arrive = functools.partial(self._arrive, node_id)
                for state in late.states(node_id):
                    state["_arrive"] = arrive
        else:
            started = [(st, st._start_engram(t)) for st, t in work]  # every lane's reads are under way before the first one is waited for
            for st, sites in started:
                st._finish_engram(sites)
        if emb:
            self._estage._prepare_embed(tv if ks is None else [tv[g] for g in flat_layout(ks, M, self.total)[1]])
        return rest

    def _arrive(self, node_id):
        """the rows of a table node, now: a capture is cut here and every replay waits at the same place; an eager pass just waits"""
        late = self._late
        if late is None or node_id in late.done:
            return
        if self.o.in_capture():
            me = weakref.ref(self)                                    # the graph is ours: a strong reference back would keep both until a gc pass
            self.g.cut(lambda: me()._arrive(node_id))
        else:
            late.finish(node_id)

    def _start_late(self) -> None:
        """an eager pass or a capture reads the rows where it pleases: they are asked for before it (a failed capture rolls the hash state back)"""
        if self._late is not None:
            self._late.start()

    def _stage_arena(self, execs, toks, ks=None):
        """the host-read rows of the arena's step: one static buffer per node, row i = bucket row i (graph/arena.ArenaStates.staged)"""
        nodes = host_rows(execs[0]).nodes["ple_ngram"]
        if not nodes:
            return
        from kyojin_core.graph.ple_block import read_rows
        M, tv = self.rows, tok_ints(toks)
        parts = [tv[i * M:(i + 1) * M] for i in range(len(execs))]
        if ks is not None:                                            # flat rows: the grid the blocks see repeats a session's last draft (graph/flat_rows)
            parts = [[part[min(j, int(k))] for j in range(M)] for part, k in zip(parts, ks)]
        sites = hash_ple_round(execs, parts)
        ops = self.o.ple_ops(self.tok.device)
        for n, col in zip(nodes, zip(*sites)):
            rows = read_rows(ops, col[0][1], np.concatenate([ids.reshape(-1) for _, _, ids in col]))
            self.arena.staged[n.state] = ops.stage_prefix(self._ple_bufs, n.state, rows, self.N * M * col[0][2].shape[1])

    def _stage_rest(self, rest):
        """the capture key of the step, then the end of its row staging (which the key does not read)"""
        key = self._caps()
        if rest is not None:
            rest()
        return key

    def run(self, toks=None, poss=None, reserve=None, ks=None):
        """one step. solo: (token(s), position) -> dict of the graph outputs; batch / arena: (N * rows tokens, one first position per session) ->
        logits [N * rows, V]; mix: (flat tokens, flat positions, KV reserve per session) -> logits of each segment's last row; call: () -> fn's
        outputs. After a capture the outputs are static tensors: read them before the next run.
        ks (a round of `total` flat rows): the drafts of every session. toks still holds N * rows, of session i the first ks[i] + 1 are read ->
        logits [total, V], session after session"""
        kind = self.kind
        self.last_replayed = False
        c0 = self.n_capture
        if kind == "call":
            out, replayed = self._step_graph(self._caps(), pool=self.pool)
            self.last_replayed = bool(replayed) and self.n_capture == c0
            return out
        o, execs = self.o, self.execs
        staged = self._stage or self._estage is not None
        try:
            rest = self._stage_rows(toks, ks) if staged else None
            if kind == "solo":
                if self.tree_in is not None:
                    o.feed_tree(self.tree_in, toks, self.pos)
                    toks = getattr(toks, "ids", toks)                # a tree built on the device feeds its own tokens
                p0s = o.feed(self, toks, [poss], window=True)
                out, replayed = self._step_graph(self._stage_rest(rest), pool=self.pool, pre_sync=o.drain_stream)
                self.last_replayed = bool(replayed) and self.n_capture == c0
            else:
                if kind == "batch":
                    p0s = o.feed(self, toks, poss, ks=ks)
                elif kind == "mix":
                    p0s = o.feed(self, toks, flat=poss, reserve=reserve)
                else:
                    (execs, slots, deltas), self.rows_meta = self.rows_meta, None      # of this step only: a kept row holds the K/V of a closed session
                    self.n_live = len(execs)
                    self.at = self.arena.lone(self.N, slots)
                    self._stage_arena(execs, toks, ks)
                    p0s = o.feed(self, toks, poss, execs=execs, slots=slots, deltas=deltas, dummy=self.arena.dummy, grow=bool(self.arena.stores), ks=ks)   # a packed pool is reserved whole
                    self.arena.sync(execs, slots)
                    while self.ctx_b < max(p0s) + self.rows:         # a row passed the bound: the next pow2 (a recapture every doubling, never in between)
                        self.ctx_b *= 2
                (out, self.outs), replayed = self._step_graph(self._stage_rest(rest), pool=self.pool, graphs=self.graphs)
                self.last_replayed = bool(replayed) and self.n_capture == c0
                if kind == "arena":
                    self.arena.mark(execs)
            # state ints after the step (a capture records, it never ran the host updates); a batch keeps the length a spec driver rewinds from
            if replayed or kind in ("batch", "arena"):
                for ex, p, n in zip(execs, p0s, self.seg):
                    fix_state_n(ex.state, p + n)
            return out
        finally:
            if staged:
                late, self._late = self._late, None
                try:
                    if late is not None:
                        late.drain()
                finally:                                              # a read that fails leaves no row marked ready for the next pass
                    for st in self._stage:
                        st._clear_staged_flags()
                    if self._estage is not None:
                        self._estage._clear_staged_flags()

    def outputs(self):
        """every graph output of the last batch / mix run (static tensors after the capture), rows session- / segment-major"""
        return self.outs

    def step(self, tok, p):
        return self.run(tok, p)["logits"]

    def step_tokens(self, tok, p):
        """the sampled token ids of the whole step (device tensor [rows] long, captured with the layers): valid until the next run.
        Requires `pick` on this graph (e.g. argmax_pick); one host read of the static tensor per step."""
        with head_pick():
            out = self.run(tok, p)
        if "tokens" not in out:
            raise RuntimeError("GraphDecode.step_tokens needs pick= (a device sampler such as graph_decode.argmax_pick)")
        return out["tokens"]

    def settled(self) -> bool:
        """warm-up loops stop here: a graph replayed, or the current key's capture failed (eager-only: it will never replay) or is never built (passing_key)"""
        return self.n_replay > 0 or (key := self._caps()) in self._eager_keys or passing_key(key)

    # ---- the program slot
    def _new_graph(self):
        return self.o.new_graph()

    def _may_warm(self) -> bool:
        """run every NEW capture key eagerly once before capturing it (tests may patch this). A capture records kernels without running them,
        so a lazy device cache first built inside a capture (a derived weight / table for a new shape) would hold never-computed memory =
        silent wrong outputs; a first launch inside the capture (JIT / module load of a new specialisation) invalidates it."""
        return True

    def _fence(self, sync):
        if sync:
            self.o.synchronize()
        self.o.empty_cache()

    def holds(self, at=None) -> bool:
        """is the next step of these rows a replay: the program of its capture key exists (at: the slot of an arena's one-row step, see `at`)"""
        if not self.graphs or self.seen < self.warm:
            return False
        was, self.at = self.at, at
        try:
            key = self._caps()
        finally:
            self.at = was
        return (self.g is not None and key == self.key) or key in self._parked

    def _programs(self) -> Programs:
        if "_parked" not in self.__dict__:                          # a slot built without __init__
            self._parked = {}
        return Programs(self._parked, self.__dict__.get("_warm_keys"), self.__dict__.get("_eager_keys"), self._owner,
                        oom=self.__dict__.setdefault("_oom_keys", {}))

    def _clear_graph(self):
        self.g = self.out = self.outs = None                        # everything the graph's pool backs

    def _warm(self, fn):
        """the eager warm-up of a new capture key, timed (synchronised: a rare step) and counted for /health"""
        self.o.synchronize()
        t0 = time.perf_counter()
        r = fn()
        self.o.synchronize()
        record_warmup(self._owner, (time.perf_counter() - t0) * 1000.0)
        return r

    def live(self) -> bool:
        """does this slot hold a captured graph (current or parked)? Pool providers count these before handing out a new pool"""
        return self.g is not None or bool(self._parked)

    def _park(self):
        """keep the current graph under its key and free the slot: a later run whose key differs from it only in the score window
        (window_free) swaps it back without a recapture. LRU, GRAPH_WINDOW_KEYS graphs per slot."""
        if self.g is not None and self.key is not None and GRAPH_WINDOW_KEYS > 0:
            self._programs().keep(self.key, (self.g, self.out), GRAPH_WINDOW_KEYS)
        self._clear_graph(); self.key = None

    def retire(self, new_key):
        """the slot's key is about to become `new_key`: park the graph when only the score window changes, drop everything otherwise
        (a capacity / buffer change: the parked graphs address the old buffers)"""
        if self.g is not None and self.key is not None and window_free(self.key) == window_free(new_key):
            self._park()
        else:
            self._clear_graph(); self.key = None
            self._parked = {}

    def _vacate(self, key, pool):
        """the slot's graph gives way to `key`: parked when only the score window moved (shared pool), else freed with everything its pool backs"""
        if self._parked:
            wf = window_free(key)
            for k in [k for k in self._parked if window_free(k) != wf]:
                del self._parked[k]                                 # another capacity / buffer: never valid again
        if pool is not None and self.g is not None and self.key is not None and window_free(self.key) == window_free(key):
            self._park()
        self._clear_graph(); self.key = None

    def _capture(self, pool):
        """the step captured into a new graph -> its outputs, None when the capture failed. With no pool of the caller's it goes into the stream's
        shared one (o.scratch_pool); a step that leaves anything but its outputs there is captured again, in a pool of its own."""
        o, states = self.o, self._states()
        self.g = self._new_graph()
        shared = o.scratch_pool() if pool is None and hasattr(o, "scratch_pool") else None
        if shared is None:
            return capture_into(o, self.g, self._eager, pool, self._owner, states=states)
        undo = rollback([st for st in states if isinstance(st, dict)], lambda st: decode_plan.snap_state(st, o.tensor_type))
        rng = o.rng_state()

        def step():
            out = self._eager()
            o.drop_memos()                                            # they would stay in the shared pool
            return out

        out, clean = shared.capture(self.g, step, lambda body, p: capture_into(o, self.g, body, p, self._owner, states=states))
        if clean:
            return out
        out = None
        undo()                                                        # the second capture starts where the first did
        if self._late is not None:
            self._late.again()                                        # the rows too: a graph is only cut where they still have to come
        o.set_rng_state(rng)
        self.g = self._new_graph()
        return capture_into(o, self.g, self._eager, None, self._owner, states=states)

    def _step_graph(self, key, *, pool=None, pre_sync=None, graphs=True):
        """Warm / capture / replay of self._eager for `key` -> (result, replayed)."""
        if not graphs or self.seen < self.warm:
            self.seen += 1; self.n_eager += 1; self._warm_keys[key] = 1
            self._start_late()
            return self._eager(), False
        if self.g is None or key != self.key:
            if passing_key(key):
                self.n_eager += 1
                return self._eager(), False
            progs = self._programs()

            def swap(entry):                                        # captured before for this exact key (same buffers, same window)
                del progs.live[key]                                 # taken out first: parking the current graph must not evict it
                self._vacate(key, pool)
                (self.g, self.out), self.key = entry, key
                self.n_swap += 1

            def capture():
                self._start_late()
                self._vacate(key, pool)                              # the old graph and its pool go before the new capture (two pools at 32K+ OOM)
                self.n_capture += 1
                self._fence(True)
                if pre_sync is not None:
                    pre_sync()
                p = pool() if callable(pool) else pool              # resolved while self.g is None: a provider counts only the other live graphs
                self.out = self._capture(p)
                if self.out is None:                                # nothing ran (a capture records): the step runs eagerly
                    self._clear_graph(); self._fence(False)
                    raise Unwound(key, getattr(_MIX_STATE, "capture_oom", False))
                self.key = key
                return None, None

            def eager(warm):
                self._start_late()
                if self._late is not None:
                    self._late.again()                              # after a failed capture
                self._vacate(key, pool)
                self.n_eager += 1
                return self._warm(self._eager) if warm else self._eager()
            # a NEW key runs eagerly once before its capture (lazy caches)
            out, live = progs.call(key, run=swap, build=capture, eager=eager, after=1 if self._may_warm() else 0, once=True)
            if not live:
                return out, False
        self.g.replay(); self.n_replay += 1
        return self.out, True


# ---- compiled rounds of a lazy-array backend

@contextlib.contextmanager
def bound(be, **attrs):
    """backend attributes set for one pass (program inputs the blocks read off the backend); None = leave as is"""
    if be is None:
        yield
        return
    prev = {k: getattr(be, k, None) for k, v in attrs.items() if v is not None}
    for k in prev:
        setattr(be, k, attrs[k])
    try:
        yield
    finally:
        for k, v in prev.items():
            setattr(be, k, v)


@contextlib.contextmanager
def rec_sink(be, on: bool):
    """recurrent blocks capture their rows of this pass into the yielded list (backend `_rec_cap`); None = capture off"""
    if not on or be is None:
        yield None
        return
    prev, sink = getattr(be, "_rec_cap", None), []
    be._rec_cap = sink
    try:
        yield sink
    finally:
        be._rec_cap = prev


def host_inputs(xp, lanes: list, rts, ids, lane_rows) -> tuple:
    """a program's host-read inputs for this call: the row tables' rows of `ids`, then every lane's PLE rows of its `lane_rows` tokens"""
    ers = [tb.rows(ids) for tb in rts]
    sites = hash_ple_round([ln.ex for ln in lanes], [[int(x) for x in rows] for rows in lane_rows])
    return (*ers, *(xp.ple_feed(sites) if any(sites) else ()))


def record_round(stat: dict, t0: float, t1: float, t2: float, prefix: str = "") -> None:
    """host build (t0..t1) and device wait (t1..t2) of one round -> <prefix>build_s / wait_s / n"""
    for k, v in (("build_s", t1 - t0), ("wait_s", t2 - t1), ("n", 1)):
        stat[prefix + k] = stat.get(prefix + k, 0) + v


def _program_inputs(lanes: list):
    """(host row tables, PLE states) a batched program takes as inputs, or None when the lanes do not share them"""
    rts = shared_row_tables(lanes)
    if rts is None or not shared_ple_nodes(lanes):
        return None
    return rts, ple_states(lanes)


def ple_states(lanes: list) -> list:
    """the PLE state of every (lane, node): the order of host_inputs' PLE rows"""
    return [ln.ex.state[n.state] for ln in lanes for n in ln._ple_nodes]


def flush_ple(states) -> None:
    """device PLE tails: the host tail is current again (snapshots / verify / rewind read it)"""
    for st in states:
        if getattr(st, "_ahead", 0):
            st.flush()


def bind_inputs(be, rts, ple_st, extra, **more):
    """the program's extra inputs (row-table rows, then PLE rows) bound on the backend while it is traced"""
    return bound(be, _ple_rows={id(st): er for st, er in zip(ple_st, extra[len(rts):])} if ple_st else None,
                  _embed_rows={id(tb): er for tb, er in zip(rts, extra[:len(rts)])} if rts else None, **more)


def _program_states(lanes: list) -> list:
    """the lanes' states that join a program through the protocol of `program_round`, in lane and graph order"""
    return [st for ln in lanes for st in (getattr(ln.ex, "state", None) or {}).values() if hasattr(st, "program_begin")]


@contextlib.contextmanager
def _no_segments(lanes: list):
    """no compiled segments of stateless nodes (graph/exec) inside a trace of the whole pass"""
    on = [ex for ex in (ln.ex for ln in lanes) if getattr(ex, "seg_compile", False)]
    for ex in on:
        ex.seg_compile = False
    try:
        yield
    finally:
        for ex in on:
            ex.seg_compile = True


class _Traced:
    """a compiled pass and the list of protocol dicts it was traced over (None: it has none)"""
    def __init__(self, run, mirrors):
        self.run, self.mirrors = run, mirrors


def program_round(xp, programs: Programs, key, lanes: list, forward, toks, poss, *, shared, ids=None, rows=(), dev_rows: int = 0, cap: bool = False,
                  rope=None, prepare=None, wait: bool = False, traced=None, lane_rows: int | None = None, **admit):
    """ONE call of a traced round of 1..N lanes -> (forward's outputs, its entry), or (None, None) = the caller runs it eagerly (Programs.call).
      forward(t, p, rope rows)  the pass, traced once per key over the lanes' states
      shared    (row tables, PLE states): the tables' rows of `ids` and every lane's PLE rows of its `rows` tokens are host-read program inputs
      dev_rows  > 0: the PLE rows are gathered on the device inside the program instead, this many per call
      cap       a verify block: the recurrent captures are program outputs, put back on every lane (a rejected tail rewinds in place)
      prepare   () -> (the states the program carries, (state pool, states outside it) | None, what tells which other lanes it fits), asked when it is
                built; default the lanes' state dicts
      wait      evaluate the outputs and the states before the program counts as traced
      lane_rows rows every lane's states advance by (default: the positions split evenly)
    A state that is not a dict joins through the program protocol: program_ready(rows) (else the round is eager), program_begin(rows) -> the
    persistent dict of arrays the program reads and writes, program_end(ran) after the call: it publishes them and advances its own position.
      traced    (seconds) after a first call. entry = (program, lanes, capture layout, pool, carried states, signature): the lanes are held, so no id
                in a key is reused. The program reads the states through the list it carries: CompiledRounds._adopt puts other lanes' states there"""
    rts, ple_st = shared
    psts, host_ple = (ple_st, []) if dev_rows else ((), ple_st)
    nr = 0 if rope is None else 1
    carried: list = []
    lane_rows = len(poss) // len(lanes) if lane_rows is None else lane_rows
    opened: list = []
    if not all(st.program_lanes >= len(lanes) and st.program_ready(lane_rows) for st in _program_states(lanes)):
        return None, None

    def feed(mirrors: list):
        if mirrors is not None:
            opened[:] = _program_states(lanes)
            mirrors[:] = [st.program_begin(lane_rows) for st in opened]
        for st in psts:
            st.dev_begin()
        return (toks, poss) + ((rope,) if nr else ()) + (host_inputs(xp, lanes, rts, ids, rows) if rts or host_ple else ())

    def states():
        carried[:] = prepare() if prepare is not None else ([ln.ex.state for ln in lanes], None, None)
        return list(carried[0]) + list(host_ple)                    # reading the host rows moves the PLE tails too

    def build():
        # held = the very list `forward` reads: mx.compile traces again when an input changes shape, and must then see the lanes the program moved to
        (over, pool, sig), held, meta, be = carried, lanes, [], getattr(lanes[0].ex, "be", None)

        def fn(t, p, *extra):
            with bind_inputs(be, rts, ple_states(held) if host_ple else [], extra[nr:], _ple_dev=True if psts else None, _batch_pool=pool and pool[0]), rec_sink(be, cap) as sink, \
                    _no_segments(held):
                out = forward(t, p, extra[0] if nr else None)
            got = [ln._collect_caps(sink) for ln in held] if sink else []
            meta[:] = [m for m, _ in got]
            return out, tuple(a for _, flat in got for a in flat)
        t0 = time.perf_counter()
        mirrors = [] if _program_states(held) else None               # the dicts of the protocol states, refilled before every call
        tree = over if mirrors is None else [over, mirrors]
        prog = _Traced(xp.compile(fn, tree, tree), mirrors)
        res = prog.run(*feed(mirrors))
        if wait:
            xp.eval(res, tree)
        if traced is not None:
            traced(time.perf_counter() - t0)
        entry = (prog, held, meta, pool, over, sig)
        return entry, (res, entry)

    live = False
    try:
        got, live = programs.call(key, run=lambda e: (e[0].run(*feed(e[0].mirrors)), e), build=build, eager=lambda warm: None, states=states,
                                  snap=lambda s: decode_plan.snap_state(s, getattr(xp, "array_type", None),        # protocol states restore themselves
                                                                        {id(st): 1 for st in _program_states(lanes)}), **admit)
    finally:
        for st in opened:
            st.program_end(live)
    if not live:
        flush_ple(psts)
        return None, None
    (out, flat), entry = got
    for st in psts:
        st.dev_launched(dev_rows)
    i = 0
    for ln, m in zip(lanes, entry[2]):
        if n := sum(x[2] for x in m):
            ln._attach_caps(m, list(flat[i:i + n]))
            i += n
    return out, entry


class Rounds:
    """the eager rounds of N lanes in one graph pass, for every backend. A lane = one sequence: .ex (its executor), .n (rows it holds), drop_caps(),
    _set_live(rows, mincap=). A subclass brings `forward` (the graph pass), and what its states need around it (_mincap, _taps, _ced_tail)."""

    def __init__(self, xp):
        self.XP = xp
        self.STAT = {"build_s": 0.0, "wait_s": 0.0, "n": 0, "traces": 0, "trace_s": 0.0, "moves": 0}   # host build vs device wait per round; programs traced, moved to other lanes

    def _mincap(self, lanes: list, n: int) -> int:
        """the KV capacity every lane grows to for a pass that ends at row n (0: the stores size themselves)"""
        return 0

    def _ced_tail(self, lanes) -> int:
        """rows a prompt slice may have before a layout cuts it per lane; 2**62 = never"""
        return 1 << 62

    def _taps(self, lanes: list, caps: dict):
        """the drafter taps of the whole row block, out of what `forward` left in caps; None = no taps"""
        return caps.get("taps")

    def _rows_pass(self, lanes: list, flat: list, poss: list, offs: list, R: int, want: str, *, prof=None, rec: bool = False, shared=None, **kw) -> tuple:
        """one eager pass of every lane's rows (offs[i]:offs[i+1] of the block), evaluated with the states -> (want: "ids" = the argmax, "logits", or
        "none" = None, taps per lane | None, the time the host build ended). rec: each lane keeps the recurrent captures of its own states, so a
        rejected tail is rewound in place (spec/kda_rec) instead of restore + a replay of the lane's kept rows"""
        caps: dict = {}
        with rec_sink(lanes[0].ex.be if rec else None, rec) as sink:
            with head_pick(want == "ids"):
                lg = self.forward(lanes, flat, poss, prof, R=R, caps=caps, flat=shared, **kw)
        if sink:
            for ln in lanes:
                ln._attach_caps(*ln._collect_caps(sink))
        out = self.XP.argmax(lg) if want == "ids" else lg if want == "logits" else None
        arrs = [lg[-1:] if out is None else out]
        taps = self._lane_taps(lanes, caps, offs, arrs)
        return out, taps, self._eval_round(lanes, arrs)

    def _take_rows(self, lanes: list, parts: list, one: bool = False, uniform: bool = True) -> tuple:
        """lane i reads its rows parts[i] from its own position (KV capacity, engram prefetch, lane.n and live bucket advance)
        -> (flat tokens, positions, live buckets). one: a single bucket for the set, its longest lane (as _size_row). uniform: False = a ragged pass,
        whose blocks with a state run lane by lane"""
        for ln, tr in zip(lanes, parts):
            if 0 < len(tr) <= getattr(ln, "half_read", 0):
                raise RuntimeError(f"half read state at row {ln.n}: the next forward has to read more than {ln.half_read} rows, not {len(tr)}")
        mcap = self._mincap(lanes, max(ln.n + len(tr) for ln, tr in zip(lanes, parts)))
        read_ahead_lanes([ln.ex for ln in lanes], [list(tr) for tr in parts], uniform)
        poss = row_positions([ln.n for ln in lanes], [len(tr) for tr in parts])
        flat, lbs = [], []
        nmax = max(ln.n + len(tr) for ln, tr in zip(lanes, parts))
        for ln, tr in zip(lanes, parts):
            ln.n += len(tr)
            ln.half_read = 0
            span = (ln.n - len(tr), ln.n)
            lbs.append(ln._set_live(nmax, self.BATCH_LIVE_MIN, mcap, span) if one else ln._set_live(ln.n, mincap=mcap, rows=span))
            flat.extend(tr)
        return flat, poss, tuple(lbs)

    def _lane_taps(self, lanes: list, caps: dict, offs: list, arrs: list):
        """drafter taps per lane (rows offs[i]:offs[i+1] of the block), appended to the arrays to evaluate; None = no taps"""
        full = self._taps(lanes, caps)
        if full is None:
            return None
        if "__seg__" in caps:
            offs = compute_seg_offsets(caps["__seg__"])[0]           # a CED lane keeps its tail rows only
        taps = [full[offs[i]:offs[i + 1]] for i in range(len(lanes))]
        arrs.extend(taps)
        return taps

    def _eval_round(self, lanes: list, arrs: list) -> float:
        """one eval of the round's outputs with every lane's state arrays -> the time the host build ended"""
        for ln in lanes:
            collect_arrays(ln.ex.state, arrs, self.XP.is_dev)
        t1 = time.perf_counter()
        self.XP.eval(*arrs)
        return t1

    def batch_prefill(self, lanes: list, parts: list, head="none", return_logits: bool = False, **kw):
        """one batched PREFILL pass: lane i reads its prompt piece parts[i] (uniform OR ragged lengths, no padding: lane.n advances by len(parts[i])), eager.
        head: "none" = no logits wanted (the head runs on one row, ignored), "last" = the LAST row of the LAST lane,
        "all" = every row, kw = more of `forward`'s arguments, or a list/tuple of lane indices whose LAST row needs logits (returns [tok_k for k in head], or raw device logits when return_logits=True).
        Returns (argmax_or_logits: None | list[int] | list[list[int]] | device array, taps per lane [len(parts[i]), D] or None)."""
        seg = [len(tr) for tr in parts]
        offs, _ = compute_seg_offsets(seg)
        uniform = len(set(seg)) <= 1
        R = seg[0]
        if uniform and R > self._ced_tail(lanes):
            uniform = False                                           # equal slices longer than the CED tail: the ragged pass cuts each lane's own segment
        flat, poss, _ = self._take_rows(lanes, parts, uniform=uniform)
        for ln in lanes:
            ln.drop_caps()
        is_idx = isinstance(head, (list, tuple))
        want_logits = (bool(head) if is_idx else head != "none")
        if is_idx:
            head_arg = [offs[int(k) + 1] - 1 for k in head] if head else "last"
        else:
            head_arg = "all" if head == "all" else "last"
        out, taps, _ = self._rows_pass(lanes, flat, poss, offs, R, "none" if not want_logits else "logits" if return_logits else "ids",
                                       head=head_arg, seg_lens=None if uniform else seg, **kw)
        self.STAT["pn"] = self.STAT.get("pn", 0) + 1
        if not want_logits:
            return None, taps
        if return_logits:
            return out, taps
        a = out.tolist()
        if head == "all":
            return [a[offs[i]:offs[i + 1]] for i in range(len(lanes))], taps
        return a, taps


class CompiledRounds(Rounds):
    """the compiled batched rounds (step / launch / verify / prefill) of one lazy-array backend: `XP` is its OpTable; the knobs, the program
    caches and the active state pool are this object's"""
    COMPILE = True          # one program per number of lanes + live buckets (it moves from one lane set to the next, see _adopt) whenever every lane is compile-safe (lane_ok) and the weight set traced once
                            # (a failed trace pins the set to the eager loop); False = always eager. Served 4 users (1K code, M5 Ultra): ink2 +19%,
                            # ernie +19%, q35 +2%, hy4 0; the eager loop is host-build bound once a step is a few thousand launches.
    COMPILE_AFTER = 8       # eager steps before the first trace of a weight set (they price the eager round, _speed_note), and of a lane set whose states
                            # no program fits; a new number of lanes or live bucket of a set that compiles is traced at once
    VERIFY_COMPILE_AFTER = 1 # eager batched verify passes before the first trace (so short speculative rounds compile on round 2 instead of dying eager)
    PLE_DEVICE = True       # a compiled batched step reads PLE n-gram rows on the device when every lane can (Stepper.ple_dev_ok)
    BATCH_LIVE_MIN = 1024   # smallest live-row bucket of a compiled multi-lane step (solo Stepper: LIVE_MIN 4096): a short-context set's attention /
                            # QSA indexer reads 1024 rows (the msattn MIN_KEYS), not 4096 (bit-identical: rows past the live length are masked)
    POOL_STATE = True       # pack recurrent (GDN S/hist) and QSA tail_k states across lanes into contiguous [N, ...] arrays while a set is compiled
    BATCH_SUBMIT_EVERY = 4  # submit cadence (blocks) of an eager multi-session pass (graph/round_pass.lazy_pass), the executor's own. A submit is a Metal
                            # command buffer whatever its rows: at every block (~300 a round) the last lane of a group waits in the submits, 57 vs 41 ms
    _HOST_WAIT = frozenset(HOST_BLOCKS)   # blocks whose build waits on the host (SSD reads): the device is fed first
    warming = False         # the last batch_launch was refused only because its program is not traced yet: the steps after a few batch_step will pipeline
    _SPEED_N = 8            # rounds of each kind compared; the first two rounds after a trace are not counted

    def __init__(self, xp):
        super().__init__(xp)
        # (lane states, live buckets[, R]) -> program entry (the lanes are held so no id is reused); eager runs seen per key
        self._PROGS, self._SEEN, self._VPROGS, self._VSEEN = {}, {}, {}, {}
        self._NO_COMPILE, self._VNO = set(), set()     # (weight set, lane count[, R]) whose batched trace failed: eager from then on
        self._steps = Programs(self._PROGS, self._SEEN, self._NO_COMPILE, "BatchStep")
        self._verifies = Programs(self._VPROGS, self._VSEEN, self._VNO, "BatchVerify")
        self._OWN = own_rows.Owner()                   # the key / value buffers the compiled decode step writes in place
        self._UNSHARED = set()                         # weight sets with no layer that reads common rows once (kv/shared_rows): asked no more
        self._SPEED = {}                               # (weight set, lane count) -> eager vs compiled round walls
        self._ACTIVE_POOL = None                       # (key, lanes, lane state ids, pool_state) owning the pooled arrays

    def forward(self, lanes: list, toks: list, poss: list, prof: dict | None = None, R: int = 1, caps: dict | None = None, arrays=None,
                inputs: dict | None = None, out: str = "logits", head="all", seg_lens: list | None = None, flat=None):
        """the eager (or traced) pass of the one walker over these lanes (graph/round_pass.lazy_pass)"""
        from kyojin_core.graph.round_pass import lazy_pass
        if isinstance(head, list):
            head = self.XP.int32(head)
        return lazy_pass(self, lanes, toks, poss, prof, R, caps, arrays, inputs, out, head, seg_lens, flat)

    def drop_programs(self) -> None:
        """forget every compiled round (and the failed-trace pins and speed verdicts): the next round traces again, under the current kernel toggles"""
        self.flush_pool()
        for d in (self._PROGS, self._SEEN, self._VPROGS, self._VSEEN, self._SPEED, self._NO_COMPILE, self._VNO, self._steps.oom, self._verifies.oom):
            d.clear()

    def flush_pool(self) -> None:
        """scatter the active batched pool's arrays back into each lane's own state dicts and release the pool"""
        ap, self._ACTIVE_POOL = self._ACTIVE_POOL, None
        if ap is not None:
            flush_pool_state(ap[3], ap[1])

    def _activate(self, key, lanes: list, pool_state: dict) -> None:
        """pack the lanes' recurrent / QSA-tail states: this program's pool now owns them"""
        self._pack_pool(lanes, pool_state)
        self._ACTIVE_POOL = (key, lanes, {id(ln.ex.state) for ln in lanes}, pool_state)

    def flush_lane(self, ln) -> None:
        """make `ln`'s own state dicts current if it belongs to the active batched pool"""
        ap = self._ACTIVE_POOL
        if ap is not None and id(ln.ex.state) in ap[2]:
            self.flush_pool()

    def _pack_pool(self, lanes: list, pool_state: dict) -> None:
        """the lanes' recurrent (S / hist) and QSA tail states as contiguous [N, ...] arrays while a compiled lane set is active"""
        xp = self.XP
        for k, d in pool_state["rec"].items():
            d["S"] = xp.concat_rows([ln.ex.state[k]["S"] for ln in lanes])
            d["hist"] = xp.stack_rows([ln.ex.state[k]["hist"] for ln in lanes])
            for ln in lanes:                                        # the pooled copy owns S / hist now: drop the per-lane duplicates (flush restores views)
                ln.ex.state[k]["S"] = ln.ex.state[k]["hist"] = None
        for k in list(pool_state["qsa_tail"].keys()):
            pool_state["qsa_tail"][k] = xp.stack_rows([ln.ex.state[k]["tail_k"] for ln in lanes])
            for ln in lanes:
                ln.ex.state[k].pop("tail_k", None)

    def _speed_note(self, lanes: list, compiled_round: bool, wall: float, traces: int) -> None:
        decode_plan.speed_note(self._SPEED, lanes, compiled_round, wall, traces, speed_n=self._SPEED_N)

    def _mincap(self, lanes: list, n: int) -> int:
        return decode_plan.grow_mincap(lanes, n, self.XP.cap_bucket)

    def _taps(self, lanes: list, caps: dict):
        return taps_concat(self.XP, caps, lanes[0].aux, getattr(lanes[0], "aux_mean", False)) if lanes[0].aux and caps else None

    def _ced_tail(self, lanes) -> int:
        """rows a prompt slice may have before the CED layout cuts its decoder half; 2**62 = no CED layout on these lanes"""
        return ced.states_tail(lanes[0].ex.state) or 1 << 62

    def _plan(self, lanes: list, lbs: tuple, R: int | None = None, S: int | None = None, greedy: bool = True):
        """what the compiled round of these lanes runs from -> (key, shared inputs, PLE rows on the device?), or None = eager: a lane that
        cannot compile, lanes that do not share weights or host tables. R None = the decode step, else a verify of R rows a lane, S in all. Every lane's _set_live
        bucket is static in the trace (part of the key)."""
        if not lanes or not self.COMPILE or (len(lanes) < 2 and R is not None):
            return None
        w0 = lanes[0].ex.w                                     # run_batch runs every lane through lane 0's backend; the lanes share the weights
        if any(ln.ex.w is not w0 or not (lane_ok(ln) if R is None else self._verify_ok(ln, R)) for ln in lanes):
            return None
        if any(st.program_lanes < len(lanes) or not st.program_ready(R or 1) for st in _program_states(lanes)):
            return None                                        # program_round would refuse: no program to wait for (batch_launch `warming`)
        if R is None and decode_plan.speed_eager(self._SPEED, (id(w0), len(lanes))):
            return None
        if (shared := _program_inputs(lanes)) is None:
            return None
        # PLE rows hashed + gathered on the device inside the program (the solo Stepper's pipelined path, same rows): no host row read per lane per step
        pdev = R is None and self.PLE_DEVICE and bool(shared[1]) and all(ln.ple_dev_ok() for ln in lanes)
        ids = tuple(id(ln.ex.state) for ln in lanes)
        # the mrope deltas are host ints (graph/batch.py mrope_fill), constants of the trace: a lane whose delta changes over the same states needs another program
        rope = tuple(int(getattr(ln.ex, "rope_delta", 0) or 0) for ln in lanes)
        rope = (("rope",) + rope,) if any(rope) else ()
        if R is not None:
            extra = () if greedy else ("logits",) + head_screen.key()
            return (ids, tuple(lbs), int(R), S, cap_sig(lanes)) + extra + rope, shared, False
        together = self._together(lanes)
        return (ids, tuple(lbs), cap_sig(lanes)) + (("pledev",) if pdev else ()) + head_screen.key() + rope + ((together,) if together else ()), shared, pdev

    def _together(self, lanes: list) -> tuple:
        """the lanes whose first rows are the same, read once by a decode step (kv/shared_rows.plan); () = every lane reads its own"""
        ok = getattr(self.XP, "shared_rows_ok", None)
        if not any(getattr(ln, "_origins", ()) for ln in lanes) or len(lanes) < 2 or ok is None or not ok() or id(lanes[0].ex.w) in self._UNSHARED:
            return ()
        return shared_rows.plan(tuple(getattr(ln, "_origins", ()) for ln in lanes), [ln.n for ln in lanes])

    @staticmethod
    def _verify_ok(ln, R: int) -> bool:
        return bool(ln.compile) and getattr(ln, "max_rows", 1) >= R and decode_plan.vision_done(ln.ex)

    def _run_plan(self, programs: Programs, plan, lanes: list, forward, toks, poss, ids, rows, R: int | None = None, greedy: bool = True, **more):
        """program_round of a lane set: a failed trace pins (weight set, N[, R[, 'logits']]) eager and drops its siblings"""
        (key, shared, pdev), w0, n = plan, lanes[0].ex.w, len(lanes)
        what, path, tail = ("", "decode", "") if R is None else ("verify ", "verify", f" R={R}" + ("" if greedy else " logits"))
        return program_round(
            self.XP, programs, key, lanes, forward, self.XP.int32(toks), self.XP.int32(list(poss)), shared=shared, ids=ids, rows=rows,
            dev_rows=int(pdev), lane_rows=R or 1, cap=R is not None and R > 1, after=self.COMPILE_AFTER if R is None else min(self.VERIFY_COMPILE_AFTER, self.COMPILE_AFTER), keep_max=64,
            no_key=(id(w0), n) if R is None else ((id(w0), n, R) if greedy else (id(w0), n, R, "logits")),
            siblings=lambda k, v: v[1][0].ex.w is w0 and len(v[1]) == n and (R is None or (k[2] == R and (("logits" in k) == (not greedy)))),
            msg=f"[batch-compile] {what}trace failed ({{exc_type}}: {{exc_msg}}): batched {path} of this model stays eager at N={n}{tail}", **more)

    def _pooled(self, key, lanes: list):
        """the states a new decode program carries -> (states, (pool, unpooled states) | None): the lanes' recurrent and QSA-tail states packed into
        one array each (POOL_STATE), or the lanes' own dicts"""
        self.flush_pool()
        st0 = lanes[0].ex.state
        pool = self.POOL_STATE and len(lanes) > 1                      # one lane: nothing to pack
        rec = [k for k in st0 if decode_plan.can_pool_rec(lanes, k, gdp_ok_fn=self.XP.gdp_ok)] if pool else []
        qsa = [k for k in st0 if can_pool_qsa_tail(lanes, k)] if pool else []
        if not (rec or qsa):
            return [ln.ex.state for ln in lanes], None
        pool = {"rec": {k: {"S": None, "hist": None} for k in rec}, "qsa_tail": {k: None for k in qsa}}
        self._activate(key, lanes, pool)
        unpooled = self._unpooled(lanes, pool)
        return [pool, unpooled], (pool, unpooled)

    @staticmethod
    def _unpooled(lanes: list, pool: dict) -> list:
        return [st for ln in lanes for k, st in ln.ex.state.items() if k not in pool["rec"] and st is not None]

    @staticmethod
    def _same_slots(held: list, now: list) -> bool:
        return len(held) == len(now) and all(a is b for a, b in zip(held, now))

    @staticmethod
    def _fits(progs: dict, key, lanes: list) -> list:
        """keys of the programs traced for these weights, this number of lanes and these live buckets (a verify: these rows), the last used first"""
        return [k for k, e in reversed(progs.items()) if k[1:] == key[1:] and e[1][0].ex.w is lanes[0].ex.w]

    def _trace_now(self, progs: dict, key, lanes: list) -> bool:
        """a new key is traced at its first round: these lanes, or this number of lanes for the first time, once a program of these weights runs"""
        return any(k[0] == key[0] for k in progs) or (not self._fits(progs, key, lanes) and any(e[1][0].ex.w is lanes[0].ex.w for e in progs.values()))

    def _adopt(self, progs: dict, key, lanes: list):
        """the program of `key`, or one traced for other lanes whose states have the same structure (decode_plan.lanes_sig: the arrays are its inputs, every
        host value it was traced with is equal), moved to these lanes: a user who joins or leaves costs no eager round and no trace. None = no such program"""
        hit = progs.get(key)
        if hit is not None and (hit[3] is None or self._same_slots(hit[4][1], self._unpooled(lanes, hit[3][0]))):
            return hit                                                 # else: the key holds ids of state maps, a reset wave can get the ids of an older one
        if not (keys := self._fits(progs, key, lanes)):
            return None
        self.flush_pool()                                              # the arrays of the lanes it leaves go back to them, before their list changes
        sig = decode_plan.lanes_sig(lanes, self.XP.is_dev)
        for k in keys:
            entry = progs[k]
            if entry[5] == sig:
                _, held, _, pool, over, _ = entry
                held[:] = lanes
                if pool is None:
                    over[:] = [ln.ex.state for ln in lanes]
                else:
                    over[1][:] = self._unpooled(lanes, pool[0])
                del progs[k]
                progs[key] = entry
                self.STAT["moves"] += 1
                return entry
        progs.pop(key, None)                                           # reused ids and another structure: traced again
        return None

    def _decode(self, plan, lanes: list, toks, poss):
        """one compiled decode step -> ((argmax [N], logits [N, V]), (pool, unpooled states)), or (None, None) = eager. toks: host ints, or the lazy
        [N] array of the previous launch"""
        lanes = list(lanes)
        key, xp, hit = plan[0], self.XP, self._adopt(self._PROGS, plan[0], lanes)
        if hit is not None and (self._ACTIVE_POOL is None or self._ACTIVE_POOL[0] != key):
            self.flush_pool()
            if hit[3] is not None:                             # this program's pool owns the packed arrays now
                self._activate(key, hit[1], hit[3][0])
        N, lazy, own = len(lanes), xp.is_dev(toks), hasattr(xp, "own_rows")
        if own and hit is not None:
            self._OWN.take(xp, lanes, poss)
        ids = None if lazy else [int(x) for x in toks]
        together = key[-1] if isinstance(key[-1], shared_rows.Groups) else shared_rows.Groups()

        def forward(t, p, _rope):
            with own_rows.writing(own), shared_rows.reading(together, N) as read:
                lg = self.forward(lanes, [0] * N, [0] * N, arrays=(t, p))
            if together and not read.used:
                self._UNSHARED.add(id(lanes[0].ex.w))
            elif together:
                print(f"[batch-compile] {N} lanes, rows read once: " + ", ".join(f"{n} by {len(ix)}" for ix, n in together), flush=True)
            return xp.argmax(lg), lg

        def prepare():
            self.flush_pool()
            sig = decode_plan.lanes_sig(lanes, xp.is_dev)
            states = (*self._pooled(key, lanes), sig)
            if own:
                self._OWN.take(xp, lanes, poss)
            return states

        def traced(dt):
            self.STAT["traces"] += 1
            self.STAT["trace_s"] += dt
        try:
            out, entry = self._run_plan(
                self._steps, plan, lanes, forward, toks.reshape(N) if lazy else ids, poss, ids, () if lazy else [[t] for t in ids],
                prepare=prepare, traced=traced, max_seen=4096,
                has_existing=hit is None and self._trace_now(self._PROGS, key, lanes))
        except Exception:
            self.flush_pool()
            raise
        if own and entry is not None:
            self._OWN.wrote(lanes, poss)
        return out, entry[3] if entry is not None else None

    def _size_row(self, lanes: list, one: bool) -> tuple:
        """every lane's buffers sized for one more row -> (the lanes' positions, their live buckets). one: a single bucket for the set (its longest
        lane; rows past a lane's own end are masked): a program per bucket of the set, no retrace when one lane crosses its own"""
        poss = [ln.n for ln in lanes]
        nmax = max(poss) + 1
        mcap = self._mincap(lanes, nmax)
        return poss, tuple(ln._set_live(nmax, self.BATCH_LIVE_MIN, mcap, (p, p + 1)) if one else ln._set_live(p + 1, mincap=mcap, rows=(p, p + 1))
                           for ln, p in zip(lanes, poss))

    def _one_row(self, plan, lanes: list, toks, poss: list, sample, prof=None) -> tuple:
        """one decode row of every lane, not evaluated yet: the plan's program, else the eager pass
        -> (tokens [N], logits [N, V], every array the round evaluates, compiled?)"""
        xp = self.XP
        out, pool = self._decode(plan, lanes, toks, poss) if plan is not None else (None, None)
        if out is not None:
            am, lg = out
        else:
            if self._ACTIVE_POOL is not None:
                self.flush_pool()
            lg = self.forward(lanes, toks, poss, prof)
            am = xp.argmax(lg)
        if sample is not None:
            am = sample(lg, poss)                               # device sampler (key = seed, position): a launch's token feeds the next one with no host read
        return am, lg, decode_plan.collect_state_arrays(lanes, pool, xp.array_type, xp.is_dev, [am]), out is not None

    def batch_step(self, lanes: list, toks: list, prof: dict | None = None, sample=None):
        """one decode step of every lane (lane.n advances by 1). Returns (argmax tokens [N], logits [N, V]); the states and the argmax are evaluated together."""
        one = self.COMPILE and not self._SPEED.get((id(lanes[0].ex.w), len(lanes)), {}).get("off")
        read_ahead_lanes([ln.ex for ln in lanes], [[t] for t in toks])
        poss, lbs = self._size_row(lanes, one)
        for ln in lanes:
            ln.n += 1
        t0 = time.perf_counter()
        am, lg, arrs, compiled = self._one_row(self._plan(lanes, lbs) if prof is None else None, lanes, toks, poss, sample, prof)
        t1 = time.perf_counter()
        self.XP.eval(*arrs)
        t2 = time.perf_counter()
        if compiled:
            flush_ple(ple_states(lanes))
        record_round(self.STAT, t0, t1, t2)
        if prof is None and one and self.COMPILE:
            self._speed_note(lanes, compiled, t2 - t0, self.STAT["traces"] + self.STAT["moves"])   # the rounds after either one pay for it
        return am, lg

    def batch_launch(self, lanes: list, toks, sample=None):
        """Pipelined 1-step-ahead compiled decode launch (async_eval, zero sync): `toks` is either list[int] or a lazy [N] int32 device array from the
        previous launch. Returns lazy argmax [N] int32 device array, or None when this lane set is not yet traced / cannot pipeline (caller runs batch_step)."""
        self.warming = False
        if not lanes or not self.COMPILE:
            return None
        if any(not hasattr(ln, "_set_live") or not hasattr(ln, "ex") or getattr(ln, "_engram", False) for ln in lanes):
            return None
        poss, lbs = self._size_row(lanes, True)
        plan = self._plan(lanes, lbs)
        if plan is None:
            rec = self._SPEED.get((id(lanes[0].ex.w), len(lanes)))
            self.warming = bool(rec and rec.get("again"))        # eager rounds timed again (speed_note): no price of the plain step
            return None
        key, (rts, ple_st), pdev = plan
        if self._adopt(self._PROGS, key, lanes) is None:                     # batch_step warms and traces it; the refused launch counts as one of its warm uses
            self._SEEN[key] = self._SEEN.get(key, 0) + 1
            self.warming = True
            return None
        if rts or (ple_st and not pdev):                        # host-read rows need the token on the host
            return None
        for ln in lanes:
            ln.n += 1
        if (o := ops_of(toks)) is not None:                      # a device NO_TOKEN (graph/token_guard) indexes nothing: its reply ends when read
            toks = o.clamp_min(toks, 0)
        am, _, arrs, _ = self._one_row(plan, lanes, toks, poss, sample)
        self.XP.async_eval(*arrs)
        self.STAT["n"] += 1
        return am

    def batch_verify(self, lanes: list, toks_rows: list, prof: dict | None = None, greedy: bool = True):
        """one SPEC VERIFY pass of every lane: toks_rows[i] = lane i's tokens (the pending token + its own number of drafts; R = the longest, lane.n advances
        by R for every lane). greedy=True returns (argmax per lane, python ints, taps per lane [its rows, D] or None); greedy=False returns ([lg_i [its
        rows, V] device arrays], taps).
        Lanes of unequal length share a pass of fewer rows (graph/flat_rows): row-wise blocks run just their rows (a compiled pass: the
        smallest of `verify_totals` that holds them), the states take R rows a lane, a lane's last draft repeated past its own.
        The caller rewinds / replays lanes that rejected.
        Compiled (one program per lane set + live buckets + R, keyed separately for greedy argmax vs raw logits + head_screen) when every lane is compile-safe;
        PLE n-gram rows, host embedding rows, taps and the recurrent-block captures are program inputs / outputs exactly as in Stepper.step; a failed trace pins
        this (weight set, N, R[, 'logits']) to eager."""
        if self._ACTIVE_POOL is not None and any(id(ln.ex.state) in self._ACTIVE_POOL[2] for ln in lanes):
            self.flush_pool()
        xp = self.XP
        ks = [len(t) - 1 for t in toks_rows]
        R, N = max(ks) + 1, len(lanes)
        rows = sum(ks) + N
        S = total_for(rows, verify_totals(N, R - 1)) if rows < N * R else rows      # of the longest row, not of the grid: a wider grid computes no more flat rows
        if N > 1 and prof is None and self.COMPILE and rows < N * R:         # a flat pass: fewer grid widths to trace, where every store holds them
            W = grid_width(R)
            if all(self._verify_ok(ln, W) and row_room(ln.ex.state, ln.n + W) >= ln.n + W for ln in lanes):
                R = W
        toks_rows = [list(t) + [t[-1]] * (R - len(t)) for t in toks_rows]
        flat, poss, lbs = self._take_rows(lanes, toks_rows, one=prof is None and self.COMPILE and len(lanes) > 1)
        t0 = time.perf_counter()
        be = lanes[0].ex.be
        rec = R > 1 and be is not None   # a verify block: recurrent blocks capture (Stepper.step rule)
        if rec:
            for ln in lanes:
                ln.drop_caps()
        plan = self._plan(lanes, lbs, R, S, greedy=greedy) if prof is None else None
        if plan is None:
            S = rows                                               # the totals spare traces: an eager pass has none
        gi, fi, offs = flat_layout(ks, R, S) if S < N * R else (None, None, [i * R for i in range(N + 1)])
        grid = flat
        if gi is not None:
            flat = [grid[g] for g in fi]

        def rows_out(x):
            return [x[a:a + k + 1] for a, k in zip(offs, ks)]
        if plan is not None:
            aux, aux_mean = lanes[0].aux, getattr(lanes[0], "aux_mean", False)
            own, first = hasattr(xp, "own_rows"), poss[::R]       # the rows go into the key / value buffers in place, as a decode step's

            def forward(t, p, _rope):
                with own_rows.writing(own):
                    return rows_pass(t, p)

            def rows_pass(t, p):
                cp: dict = {}
                fl = None
                if gi is not None:                               # one trace for every way to share the rows: the layout rides behind the tokens
                    fl = FlatRows(R, t[S:S + N * R], t[S + N * R:], p)
                    t, p = t[:S], p[fl.fi]
                if greedy:
                    with head_pick():
                        y = xp.argmax(self.forward(lanes, [0] * N, [0] * N, arrays=(t, p), R=R, caps=cp, flat=fl))
                else:
                    y = self.forward(lanes, [0] * N, [0] * N, arrays=(t, p), R=R, caps=cp, flat=fl)
                return (y, taps_concat(xp, cp, aux, aux_mean)) if aux and cp else (y,)
            lanes = list(lanes)
            hit = self._adopt(self._VPROGS, plan[0], lanes)
            if own:
                self._OWN.take(xp, lanes, first)
            out, _ = self._run_plan(self._verifies, plan, lanes, forward, flat + (gi or []) + (fi or []), poss, flat, toks_rows, R=R, greedy=greedy, max_seen=1024,
                                    prepare=lambda: ([ln.ex.state for ln in lanes], None, decode_plan.lanes_sig(lanes, xp.is_dev)),
                                    traced=lambda _dt: self.STAT.__setitem__("vtraces", self.STAT.get("vtraces", 0) + 1),
                                    has_existing=hit is None and self._trace_now(self._VPROGS, plan[0], lanes))
            if out is not None:
                if own:
                    self._OWN.wrote(lanes, first, R)
                t1 = self._eval_round(lanes, list(out))
                res = rows_out(out[0].tolist() if greedy else out[0])
                record_round(self.STAT, t0, t1, time.perf_counter(), "v")
                return res, rows_out(out[1]) if len(out) > 1 else None
        fl = None
        if gi is not None:
            fl, poss = FlatRows(R, xp.int32(gi), xp.int32(fi), xp.int32(poss), host=grid), [poss[g] for g in fi]
        out, taps, t1 = self._rows_pass(lanes, flat, poss, offs, R, "ids" if greedy else "logits", prof=prof, rec=rec, shared=fl)
        res = rows_out(out.tolist() if greedy else out)
        taps = None if taps is None else [t[:k + 1] for t, k in zip(taps, ks)]
        record_round(self.STAT, t0, t1, time.perf_counter(), "v")
        return res, taps
