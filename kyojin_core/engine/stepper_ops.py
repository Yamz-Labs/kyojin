"""THE stepper of every backend: `Stepper` and its bodies over an op table (`st.o`). A backend subclasses it with its table (backends/mlx_stepper)."""
import copy
import time

from kyojin_core.engine import ced as CED, state_cut as CUT
from kyojin_core.engine.batch_decode_ops import tok_ints
from kyojin_core.engine.decode_plan import collect_arrays, grow_caps, row_room, taps_concat, vision_done
from kyojin_core.engine.graph_decode_ops import Programs, bound, flush_ple, ple_states, program_round, rec_sink
from kyojin_core.engine.host_rows import host_rows
from kyojin_core.engine.prompt_read import PromptRead
from kyojin_core.engine.scheduler import LIVE_MIN, live_bucket
from kyojin_core.engine.stepper import StepperDefaults
from kyojin_core.engine.verify_ahead import drop, prepare, take
from kyojin_core.graph.flat_rows import grid_width
from kyojin_core.graph.mrope import ropes_keys
from kyojin_core.graph.tree_rows import TREE, TreeRows
from kyojin_core.kv import own_rows, shared_rows
from kyojin_core.spec import kda_rec
from kyojin_core.spec.state_iface import head_pick, head_topk, head_window, lead_snaps_mb, own
from kyojin_core.spec.tree import DraftTree


def restore_snapshot(states, snap, restore_fn) -> int:
    """Restore `snap[0]` into `states` (skipped if empty); return `snap[1]` as position."""
    if states and snap[0]:
        restore_fn(states, snap[0])
    return int(snap[1])


def snapshot_state_map(states) -> dict:
    """every slot's whole state, for any backend: dict states through state_iface.own (value arrays shared, writable ones copied), objects deep-copied"""
    memo, out = {}, {}
    for k, v in states.items():
        if isinstance(v, dict):
            if callable(getattr(v, "flush", None)):
                v.flush()
            out[k] = ("dict", {x: own(y) for x, y in v.items()})
        elif v is None:
            out[k] = ("none", None)
        else:
            out[k] = ("obj", copy.deepcopy(v, memo))
    return out


def restore_state_map(states, snap) -> None:
    memo = {}
    for k, (kind, val) in snap.items():
        if kind == "dict" and isinstance(cur := states.get(k), dict):
            cur.clear(); cur.update({x: own(y) for x, y in val.items()})
        else:
            states[k] = {x: own(y) for x, y in val.items()} if kind == "dict" else None if kind == "none" else copy.deepcopy(val, memo)


def row_tables(ex) -> list:
    out, seen = [], set()
    for n in getattr(getattr(ex, "g", None), "nodes", ()):
        if n.block == "embed" and "table" in n.weights:
            tb = ex.w(n.weights["table"])
            if callable(getattr(tb, "rows", None)) and not (callable(getattr(tb, "device_ok", None)) and tb.device_ok()) and id(tb) not in seen:
                seen.add(id(tb)); out.append(tb)
    return out


# Stepper bodies below take the stepper `st`; every array / runtime call goes through its op table `st.o`.

def eval_all(o, *objs) -> None:
    arrs = []
    collect_arrays(objs, arrs, o.is_dev)
    if arrs:
        o.eval(*arrs)


def ple_dev_ok(st) -> bool:
    if st._ple_dev is None:
        ok, tabs = bool(st._ple_nodes) and st.compile, []
        for n in (st._ple_nodes if ok else ()):
            t = st.ex.w(n.weights["table"])
            if not (callable(getattr(t, "raw_dev_ok", None)) and t.raw_dev_ok()):
                ok = False; break
            tabs.append((n, t))
        if ok:
            t0 = time.time()
            for n, t in tabs:
                t.materialize_raw(); st.ex.state[n.state].dev_init(n.params["ngram_size"], n.params["eos_token_id"])
            print(f"stepper: PLE rows on the device ({sum(int(t.t.nbytes) for _, t in tabs) / 2**30:.1f} GiB resident, {time.time() - t0:.1f}s): pipelined plain decode", flush=True)
        st._ple_dev = ok
    if st._ple_dev:
        for n in st._ple_nodes:
            if not hasattr(s := st.ex.state[n.state], "_dev_len"):
                s.dev_init(n.params["ngram_size"], n.params["eos_token_id"])
    return st._ple_dev


def run(st, tokens, pos, rows="last", rope_pos=None, tail_keep: int | None = None, tree=None):
    """one executor forward; with drafter taps (`aux`) -> (logits, taps of the last `tail_keep` rows)"""
    skip_cap = bool(st.aux) and tail_keep is not None and tail_keep <= 0
    prev_cap = st.ex.capture if skip_cap else None
    if skip_cap:
        st.ex.capture = set()
    try:
        kw = {"tokens": tokens, "pos": pos, "head_rows": rows, **({"rope_pos": rope_pos} if rope_pos is not None else {}),
              **({TREE: tree} if tree is not None else {})}
        out = st.ex.run(**kw)["logits"]
        if not st.aux:
            return out
        if skip_cap:
            return out, None
        return out, taps_concat(st.o, st.cap_vals, st.aux, st.aux_mean, tail_keep)
    finally:
        if skip_cap: st.ex.capture = prev_cap
        if st.cap_vals: st.cap_vals.clear()


def collect_caps(st, sink):
    names = {id(v): k for k, v in st.ex.state.items() if v is not None}
    meta, flat = [], []
    for s, fn, arrs in sink:
        if (nm := names.get(id(s))) is not None:
            meta.append((nm, fn, len(arrs))); flat.extend(arrs)
    return meta, flat


def attach_caps(st, meta, flat):
    i = 0
    for nm, fn, n in meta:
        kda_rec.attach(st.ex.state[nm], fn, flat[i:i + n]); i += n


def set_live(st, n, b, mincap: int = 0, rows=None):
    """apply the live bucket `b` of `n` rows (None = whole capacity) to the fixed / growing / pooled states; returns b"""
    st_map = st.ex.state
    cache = getattr(st, "_live_cache", None)
    if cache is None or cache[0] is not st_map:
        fixed_list = [v for v in st_map.values() if getattr(v, "fixed", False)]
        cache = st._live_cache = (st_map, fixed_list, [v for v in st_map.values() if isinstance(v, dict) and "pool" in v],
                                  [v for v in fixed_list if getattr(v, "grow_cap", None) is not None])
        st._grow_max = st._capsig_c = None
    _, fixed_list, pool_list, grow_list = cache
    if b is None:
        for v in fixed_list: v.live = None
    else:
        tgt = max(st.o.cap_bucket(n), mincap)
        if grow_list:
            gmax, changed = 0, False
            for v in grow_list:
                old = int(v.cap)
                # a sliding store sizes (and shifts) itself for the rows of the call
                v.grow_cap(v.fit(*(rows or (st.n, n)), tgt) if getattr(v, "slides", False) else tgt); nc = int(v.cap) or tgt
                changed |= (nc != old); gmax = max(gmax, nc)
            st._grow_max = (st_map, gmax)
            if changed: st._capsig_c = None
        for v in fixed_list:
            cap = int(getattr(v, "cap", 0) or 0)
            v.live = b if (not cap or b <= cap) else cap
    for v in pool_list:
        st.o.ensure_pool(v, b)
    return b


class LongPromptCache:
    """buffer-cache cap of a long prompt: `policy` = (from rows, limit); no-op below `from rows`. The buffers of a piece stay cached for the next one: given back
    after every piece, the allocator asks the system for ~8 GB again (served 64K prompt of a 191 GB model, M5 Ultra: 90 to 100 ms of host time in each pass of 1.16 s)"""

    def __init__(self, o, policy, end: int):
        first, limit = policy
        self.o, self.saved = o, None
        if 0 < first <= end:
            self.saved = o.set_cache_limit(limit)
            if self.saved < limit:
                o.set_cache_limit(self.saved)

    def close(self):
        if self.saved is not None:
            self.o.set_cache_limit(self.saved)


class StepperRead(PromptRead):
    """the prompt read of a Stepper (from its row st.n): last-row logits evaluated per piece, st.aux_rows = the taps of the last `tail_keep` rows"""

    def __init__(self, st, ids, tail_keep, ahead, cache_policy, follow: int = 0):
        super().__init__(st.ex, ids, 0, st.chunk, ahead=ahead)
        self.follow, self.ced_tail = int(follow), CED.states_tail(st.ex.state)      # follow: rows the caller's next forward reads for certain (0 = unknown)
        win = tail_keep if tail_keep is not None else getattr(st, "tap_window", None)
        self.st, self.win, self.sliced = st, None if win is None or not st.aux else max(0, int(win)), False
        self.cache = LongPromptCache(st.o, cache_policy, st.n + self.n)

    def run(self, part, a):
        st, rem = self.st, self.n - a - len(part)
        whole_ahead(st, len(part))
        self.keep = None if self.win is None or rem + len(part) <= self.win else max(0, self.win - rem)
        toks, pos = st.o.int32(part), st.o.span(st.n, st.n + len(part))
        st._set_live(st.n + len(part))
        half = 0 < self.ced_tail < min(len(part), min(rem, self.chunk) if rem else self.follow)
        with bound(getattr(self.ex, "be", None), _host_tokens=part, _mrope_prompt=not vision_done(self.ex), _ced_half=half):
            try:
                out = st._run(toks, pos, tail_keep=self.keep)
            except CED.HalfRead:
                out = None
        st.half_read = self.ced_tail if out is None else 0      # the decoder half of the state waits for the next forward: no decode from here
        if st.half_read:
            CED.close_half(self.ex.state, st.n + len(part))
        st._eval_state(out)
        return out

    def fed(self, out, a, b, end):
        st = self.st
        self.sliced |= self.keep is not None
        taps = out[1] if st.aux and out is not None else None
        if taps is not None:
            st.aux_rows = [taps] if int(taps.shape[0]) < (end - a if self.keep is None else self.keep) else st.aux_rows + [taps]
        st.n += end - a

    def close(self):
        self.cache.close()


def whole_ahead(st, rows: int) -> None:
    """a forward of `rows` rows is about to read on from the state: one that is half read has nothing for a forward its tail covers"""
    if 0 < rows <= st.half_read:
        raise RuntimeError(f"half read state at row {st.n}: the next forward has to read more than {st.half_read} rows, not {rows}")


def prefill(st, ids, tail_keep, ahead, cache_policy, follow: int = 0):
    """eager chunked prefill; returns last-row logits [1, V] (evaluated), None when the last forward could leave them to the next (`follow`)"""
    st.o.flush_lane(st); st.drop_caps()
    st.aux_rows, rd = [], StepperRead(st, ids, tail_keep, ahead, cache_policy, follow)
    out, _ = rd.read()
    if rd.sliced and len(st.aux_rows) > 1:
        st.aux_rows = [st.o.cat_rows(st.aux_rows)]; st.o.eval(st.aux_rows[0])
    return out[0] if st.aux and out is not None else out


def _greedy(st, out, rows):
    """logits (or (logits, taps)) -> greedy ids on the device (or (ids, taps))"""
    lg = out[0] if st.aux else out
    am = st.o.token_argmax(lg if rows == "all" else lg[-1])
    return (am, out[1]) if st.aux else am


def finish_argmax(st, out, rows: str):
    am_arr, taps = (out[0], out[1]) if st.aux else (out, None)
    eval_all(st.o, am_arr, taps, st.ex.state)
    if rows == "all":
        am = tok_ints(am_arr)
        return (am, taps) if st.aux else am
    return int(am_arr.item())


def _tree(xs, pos) -> dict:
    return {"tree": TreeRows(pos, *xs)} if xs else {}


def _step_eager(st, ids, toks, pos, rows, return_argmax, taps, cap, tree=()):
    be = getattr(st.ex, "be", None)
    host_rows(st.ex).read_ahead(ids)
    with bound(be, _host_tokens=ids), rec_sink(be, cap) as sink, head_pick(return_argmax):
        out = st._run(toks, pos, rows, tail_keep=None if taps else 0, **_tree(tree, pos))
    if sink:
        st._attach_caps(*st._collect_caps(sink))
    if return_argmax:
        return st._finish_argmax(_greedy(st, out, rows), rows)
    st._eval_state(out)
    return out


def _delta(ex) -> int:
    """the mrope decode delta a step program runs at: no image rows left to read, so the request's"""
    vr = getattr(ex, "vision", None)
    return int(vr.delta if vr is not None else getattr(ex, "rope_delta", 0))


STEP_PROGRAMS_MAX = 128               # compiled step programs one sequence keeps (LRU): rows x live buckets x head options


def _program(st, key, forward, toks, pos, ids, *, first: int, dev: bool = False, cap: bool = False, wait: bool = True):
    """one call of this sequence's program `key` (graph_decode_ops.program_round with one lane), traced on its first use; None = run it eagerly.
    ids None: the token is still on the device (a program with host-read rows never gets one). The rows go into the key / value buffers in place
    (kv/own_rows), from row `first` on: the first row this pass writes. It must be the right one, the row it names is cleared"""
    inplace = hasattr(st.o, "own_rows")
    if inplace:
        owner = st.__dict__.setdefault("_own", own_rows.Owner())
        owner.take(st.o, [st], [first])
        run = forward

        def forward(*a):
            with own_rows.writing():
                return run(*a)

    def traced(dt):
        st.stats["traced"] += 1
        if wait:
            st.stats["trace_s"].append(dt)
    host = () if dev or ids is None else (ids,)
    out = program_round(st.o, Programs(st.progs, {}, st._eager_progs, "Step", oom=st.__dict__.setdefault("_oom_progs", {})), key, [st], forward, toks, pos, shared=(st._row_tables(), ple_states([st])),
                         ids=ids, rows=host, dev_rows=int(toks.shape[0]) if dev else 0, cap=cap, rope=st._rope_rows(pos) if st._rope else None, wait=wait,
                         traced=traced, keep_max=STEP_PROGRAMS_MAX, msg="[step-compile] trace failed ({exc_type}: {exc_msg}): this step stays eager")[0]
    if inplace and out is not None:
        owner.wrote([st], [first], len(pos))
    return out


def program_rows(states) -> int:
    """rows the compiled step of these states takes: the least any of them handles without a host value (`step_rows` of a state kind; 8 when it does not say)"""
    return min((int(getattr(v, "step_rows", 8)) for v in states.values()), default=8)


def padded_rows(st, T: int) -> int:
    """program width of a T-row verify pass. Above 8 rows a pass costs nearly the same up to the next multiple of 8 (31.7 -> 33.4 ms from 9 to 16 rows), while
    every width is traced again in every live bucket (20 ms and more): T is padded to it. Only where all states are written at the rows' positions: the
    extra rows sit past st.n like a rejected tail, no real row sees them and the next pass overwrites them."""
    W = grid_width(T)
    if W == T or W > st.max_rows or st._ple_nodes or program_rows(st.ex.state) < W or row_room(st.ex.state, st.n + W) < st.n + W:
        return T
    return W


def fits(states, n: int):
    """refuse rows past a position-indexed store: a write at device positions clamps instead of failing (checked before the pass, st.n unchanged)"""
    cap = row_room(states, n)
    if n > cap:
        raise ValueError(f"step: {n} rows exceed the store's capacity ({cap})")


def step(st, ids, rows="last", return_argmax: bool = False, taps: bool = True):
    """1..max_rows tokens: compiled per row-count / live-bucket when fixed-shape, else eager. ids = a DraftTree: its rows in one pass, compiled at
    its own width"""
    st.o.flush_lane(st)
    if (out := take(st, ids, rows == "all", return_argmax)) is not None:      # a launched pass has left its captures already
        res = st._finish_argmax(out, rows)
        if st._ple_nodes:
            flush_ple(ple_states([st]))
        return res
    st.drop_caps()
    T = len(ids)
    if T > 8:
        fits(st.ex.state, st.n + T)
    if st._ple_nodes and st._ple_dev is None:
        st.ple_dev_ok()
    toks, pos = st.o.int32(ids), st.o.span(st.n, st.n + T)
    cap = rows == "all" and T > 1
    tree = TreeRows.inputs(ids, pos) if isinstance(ids, DraftTree) else ()
    W = padded_rows(st, T) if rows == "all" and st.compile and not tree and vision_done(st.ex) else T
    p_ids, p_toks, p_pos = (ids, toks, pos) if W == T else (p := list(ids) + [ids[-1]] * (W - T), st.o.int32(p), st.o.span(st.n, st.n + W))
    lb = st._set_live(st.n + W)
    st.n += T
    if not st.compile or (T > st.max_rows and not tree) or not vision_done(st.ex):
        return _step_eager(st, ids, toks, pos, rows, return_argmax, taps, cap, tree)
    dev = bool(st._ple_nodes) and st.ple_dev_ok()

    def forward(t, p, rope):
        t, xs = (t[0], t[1:]) if tree else (t, ())
        with head_pick(return_argmax):
            r = st._run(t, p, rows, rope_pos=rope, **_tree(xs, p))
        return _greedy(st, r, rows) if return_argmax else r
    out = _program(st, st._prog_key(W, rows, return_argmax, lb, cap) + (("pledev",) if dev else ()) + ((TREE,) if tree else ()), forward,
                   (p_toks, *tree) if tree else p_toks, p_pos, p_ids, dev=dev, cap=cap, first=st.n - T)
    if out is None:
        return _step_eager(st, ids, toks, pos, rows, return_argmax, taps, cap, tree)
    if W != T:
        out = tuple(x if x is None else x[:T] for x in out) if st.aux else out[:T]
    if not return_argmax:
        return out
    res = st._finish_argmax(out, rows)
    if dev:
        flush_ple(ple_states([st]))
    return res


def _launch_sync(st, tid: int, kind: str):
    """a launch with no program to run yet: the same token through step()"""
    if kind == "plain":
        return st.o.int32([st.step_argmax([tid], taps=False)])
    if kind == "argmax":
        return st.o.int32(st.step_argmax([tid]))
    out = st.step([tid], rows="all", return_argmax=True)
    am, taps = out if st.aux else (out, None)
    return st.o.int32(am), taps


def launch_one(st, tok, kind: str):
    """one decode row, not waited for: "plain" -> [1] ids without taps, "argmax" -> scalar id, "rows1" -> (ids, taps); `tok` may be the last launch's"""
    drop(st)
    lazy, ple = st.o.is_dev(tok), getattr(st, "_ple_nodes", ())
    host = lambda: max(int(tok.reshape(-1)[0].item()) if lazy else int(tok), 0)  # noqa: E731  (0 for graph/token_guard's NO_TOKEN)
    if kind == "argmax":
        st.o.flush_lane(st)
    else:
        st.drop_caps()
    if kind == "plain" and (not st.compile or (ple and not st.ple_dev_ok())):
        return _launch_sync(st, host(), kind)
    lb, dev, rows = st._set_live(st.n + 1), bool(ple) and st.ple_dev_ok(), ("all" if kind == "rows1" else "last")
    key = st._prog_key(1, rows, True, lb, False, *(("pledev-" + kind,) if dev else ("plain",) if kind == "plain" else ()))
    if kind != "plain" and not dev and (ple or key not in st.progs):       # these two run the program step() traced
        return _launch_sync(st, host(), kind)

    def forward(t, p, rope):
        with head_pick():
            r = st._run(t, p, rows, rope_pos=rope, **({} if kind != "plain" else {"tail_keep": 0}))
        if kind != "plain":
            return _greedy(st, r, rows)
        return st.o.token_argmax((r[0] if st.aux else r)[-1]).reshape(1)
    toks, pos = st.o.clamp_min(st.o.int32(tok.reshape(1)), 0) if lazy else st.o.int32([int(tok)]), st.o.span(st.n, st.n + 1)
    st.n += 1
    out = _program(st, key, forward, toks, pos, None, first=st.n - 1, dev=dev, wait=not dev)
    if out is None:                                             # nothing ran: this token is redone eagerly
        st.n -= 1
        return _launch_sync(st, host(), kind)
    if kind == "rows1":
        am, taps = (out[0], out[1]) if st.aux else (out, None)
        st.o.async_eval(am if taps is None else (am, taps))
        return am, taps
    st.o.async_eval(out)
    return out


class Stepper(StepperDefaults):
    """one sequence over one executor: chunked prefill, decode, verify, rewind, snapshot (engine.stepper.Stepper)"""
    prefill_ahead_ok = half_ok = True
    _eager_progs = frozenset()      # steppers built without __init__
    _rope_keys = False              # graph/mrope.ropes_keys
    o = None                    # the backend's op table
    _engram = False             # the graph reads host engram rows
    ahead = ()                  # verify passes prepared for the running round (engine/verify_ahead)
    _mark = None                # (states, their snapshot, position, rows) before the last verify_rows block: what rewind reads
    _cuts, _cuts_of = (), None      # rows the state can go back to (engine/state_cut), and the state map they belong to
    _n, _origins = 0, ()            # rows held; the snapshots its first rows are equal to (kv/shared_rows)
    cache_policy = (0, 0)       # LongPromptCache: (from rows, limit); 0 = off

    def __init__(self, executor, chunk: int = 256, compile: bool = True, max_rows: int | None = None, aux=(), aux_mean: bool = False):
        self.ex, self.chunk, self.compile, self.max_rows, self.aux = executor, chunk, compile, max_rows or program_rows(executor.state or {}), tuple(aux)
        self.aux_mean, self.cap_vals, self.progs, self.n = bool(aux_mean), {}, {}, 0
        self.stats = {"traced": 0, "trace_s": []}
        self._eager_progs = set()                       # program keys whose trace failed
        if self.aux:
            self.ex.capture, self.ex.captured = set(self.aux), self.cap_vals
        from kyojin_core.vision import mrope as _mr
        g = getattr(self.ex, "g", None)
        self._rope = _mr.wants_rope(g)
        self._rope_keys = ropes_keys(g)
        nodes = host_rows(executor).nodes
        self._engram, self._ple_nodes = bool(nodes["engram_qk"] or nodes["engram"]), nodes["ple_ngram"]
        self._ple_dev = self._rt = None
        if self._ple_nodes:
            try:
                self.ple_dev_ok()
            except Exception as e:  # noqa: BLE001
                print(f"stepper: PLE device rows off ({e!r})", flush=True)
                self._ple_dev = False

    @property
    def n(self) -> int:
        return self._n

    @n.setter
    def n(self, n: int) -> None:
        if n < self._n and self._origins:                    # back: the rows from n on are written again (rewind, cut, reset)
            self._origins = shared_rows.clip(self._origins, n)
        self._n = n

    # --- engine.stepper.Stepper protocol ---
    @property
    def pos(self) -> int:
        return int(self.n)

    @property
    def half_tail(self) -> int:
        """what half_read is after a half read: the rows the decoder half of a prompt chunk reads (0 = this graph has no such half)"""
        return CED.states_tail(getattr(self.ex, "state", None) or {})

    @property
    def cap(self) -> int:
        states = getattr(getattr(self, "ex", None), "state", None) or {}
        caps = [int(getattr(v, "cap", 0) or 0) for v in states.values() if v is not None]
        return max(caps) if caps else int(getattr(self, "_cap", 0) or 0)

    def prefill_rows(self, ids): return self.prefill(ids)
    def decode_rows(self, ids): return self.step(ids, rows="last")

    def verify_rows(self, ids):
        from kyojin_core.engine import state_kinds  # noqa: F401  (registers the state kinds of rewind_states)
        from kyojin_core.spec.state_iface import snapshot_states
        self.o.flush_lane(self)
        self._mark = (self.ex.state, snapshot_states(self.ex.state, light=True), self.n, list(ids))
        return self.step(ids, rows="all")

    def rewind(self, keep: int) -> None:
        """back to `keep` rows, inside the last verify_rows block (the snapshot taken before it)"""
        k, (states, snaps, n0, ids) = int(keep), self._mark or (None, None, self.n, [])
        if states is not self.ex.state or self.n > n0 + len(ids):
            n0 = self.n                                          # rows were added since (or the state was replaced): that block is no longer the tail
        if not n0 <= k <= self.n:
            raise ValueError(f"rewind keep={k} out of range [{n0}, {self.n}]")
        if k == self.n:
            return
        from kyojin_core.spec.batch_runner import rewind_rows

        def again():
            self.n = n0
            if k > n0:
                self.step(ids[:k - n0], rows="all")
        self.o.flush_lane(self)
        rewind_rows(states, snaps, k - n0, len(ids), again)
        self.drop_caps()
        self.n = k

    def drop_programs(self) -> None:
        """forget this sequence's compiled programs, prepared passes and the executor's compiled segments: the next pass traces again"""
        self.o.flush_lane(self)
        self.progs.clear()
        self._eager_progs, self.ahead = set(), ()
        self.__dict__.pop("_oom_progs", None)
        ex = self.ex.__dict__
        for k in [k for k in ex if k.startswith("_segplan_")]:
            del ex[k]

    def drop_caps(self):
        for v in self.ex.state.values():
            if hasattr(v, "__dict__") or isinstance(v, dict): kda_rec.drop(v)

    def snapshot(self, light: bool = False):
        """(states, row, cuts, origins[, half_read]): `cuts` = the earlier rows a state restored from it can still go back to (engine/state_cut), `origins` =
        what its first rows are shared with (kv/shared_rows); half_read: only a prompt with more rows than that after it can start here"""
        self.o.flush_lane(self); self.drop_caps()
        snap, rows = snapshot_state_map(self.ex.state), CUT.row_slots(self.ex.state)
        # a sliding store is kept too: below the rows it still holds, only a kept point has them
        kept = {k: v for k, v in snap.items() if k not in rows or getattr(self.ex.state[k], "slides", False)}
        self._cuts = CUT.note(self._cuts_held(), self.n, kept, self._cut_bytes, lead_snaps_mb() * 1e6, self.half_read)
        self._origins = shared_rows.mark(self._origins, self.n)
        return (snap, self.n, self._cuts_held(), self._origins) + ((self.half_read,) if self.half_read else ())

    def restore(self, snap):
        self.o.flush_lane(self)
        self._origins = ()                                   # a restore that fails half way leaves rows of nobody
        self.n = restore_snapshot(self.ex.state, snap, restore_state_map)
        self._origins = shared_rows.clip(snap[3], self.n) if len(snap) > 3 else ()
        self.half_read = CUT.snap_half(snap)
        self._mark = self._capsig_c = self._grow_max = None
        self._cuts, self._cuts_of = tuple(snap[2]) if len(snap) > 2 else (), self.ex.state

    def _cuts_held(self) -> tuple:
        """the kept points of the state held now (a lane given new states starts without any)"""
        if self._cuts_of is not self.ex.state:
            self._cuts, self._cuts_of = (), self.ex.state
        return self._cuts

    def _cut_bytes(self, cut) -> int:
        arrs = []
        collect_arrays(cut[1], arrs, self.o.is_dev)
        return sum(int(a.nbytes) for a in arrs)

    def _floor(self, snap=None) -> int:
        """the lowest row the sliding stores of the state (or of `snap`) can still be cut to in place: their window behind it is held"""
        low = 0
        for k, st in self.ex.state.items():
            if getattr(st, "slides", False) and (base := (st if snap is None else snap[0][k][1]).get("_base", 0)):
                low = max(low, base + st.window - 1)
        return low

    def cut_point(self, n: int, snap=None) -> int:
        """the deepest row <= n the state (or `snap`, a snapshot of this stepper's graph) can go back to, 0 = none"""
        held, cuts, half = (self.n, self._cuts_held(), self.half_read) if snap is None else (int(snap[1]), snap[2] if len(snap) > 2 else (), CUT.snap_half(snap))
        n = min(int(n), held)
        if not half and len(CUT.row_slots(self.ex.state)) == len(self.ex.state) and n >= self._floor(snap):
            return n
        c = CUT.deepest(cuts, n)
        return c[0] if c is not None else 0

    def cut(self, n: int) -> None:
        """back to row `n`, a cut_point of the state"""
        self.o.flush_lane(self); self.drop_caps()
        states, rows, c = self.ex.state, CUT.row_slots(self.ex.state), next((c for c in self._cuts_held() if c[0] == n), None)
        if self.half_read or len(rows) < len(states) or n < self._floor():
            if c is None or set(c[1]) | set(rows) != set(states):
                raise ValueError(f"cut to row {n}: no kept point there")
            restore_state_map(states, c[1])
            self.half_read = CUT.half(c)
        for k, kind in rows.items():
            if kind is not None:
                kind.cut(states[k], n)
        self.n, self._cuts = int(n), tuple(x for x in self._cuts if x[0] <= n)
        self._mark = self._capsig_c = self._grow_max = None

    def _eval_state(self, out): eval_all(self.o, out, self.ex.state)

    def _capsig(self):
        states = getattr(getattr(self, "ex", None), "state", None) or {}
        c = getattr(self, "_capsig_c", None)
        if c is not None and c[0] is states and c[1] == len(states):
            return c[2]
        cs = grow_caps(states)
        self._capsig_c = (states, len(states), cs)
        return cs

    def _prog_key(self, T, rows, argmax, lb, cap, *tail):
        w, k = head_window(), head_topk()                       # > 0: a logits program whose head is screened for a min-p / top-k draw
        if self._rope_keys and _delta(self.ex):
            tail = (*tail, "mrope")                          # the program with a rope_pos input is another one
        return (T, rows, bool(argmax), lb, cap) + ((cs,) if (cs := self._capsig()) else ()) + ((("window", w),) if w else ()) + ((("topk", k),) if k else ()) + tail

    def _row_tables(self):
        if self._rt is None:
            self._rt = row_tables(self.ex)
        return self._rt

    def _rope_rows(self, pos):
        d = _delta(self.ex)
        if not d and getattr(self, "_rope_keys", False):
            return None                                                            # graph/mrope.ropes_keys: the plain step
        return self.o.broadcast((pos + int(d))[None], (3, pos.shape[0]))

    def _pipe_base_ok(self) -> bool:
        return self.compile and not self._row_tables() and (not self._ple_nodes or self.ple_dev_ok()) and vision_done(self.ex) and self.max_rows >= 1

    def plain_run_ok(self) -> bool:
        return self.pipeline_rows_ok() or (not self.compile and self._engram and not self._row_tables()
                                           and not self._ple_nodes and vision_done(self.ex))

    ple_dev_ok, _run = ple_dev_ok, run
    _collect_caps, _attach_caps = collect_caps, attach_caps
    step, _finish_argmax, _launch_one = step, finish_argmax, launch_one

    def prefill(self, ids, tail_keep: int | None = None, ahead=None, follow: int = 0):
        drop(self)
        return prefill(self, ids, tail_keep, ahead, self.cache_policy, follow)

    def verify_ahead(self, first: int, drafts, launch: bool = False):
        return prepare(self, first, drafts, lambda key, toks, pos, cap: _program(
            self, key, None, toks, pos, None, first=self.n, dev=bool(self._ple_nodes), cap=cap), launch)      # self.n: not counted yet

    def _set_live(self, n, lmin: int | None = None, mincap: int = 0, rows=None):
        """buffers and live bucket for a call that ends at row n; rows: the (first, end) it writes, (self.n, n) when not given"""
        return set_live(self, n, live_bucket(n, 4, LIVE_MIN if lmin is None else lmin), mincap, rows)

    def pipeline_ok(self) -> bool: return self._pipe_base_ok() and not self.aux
    def pipeline_rows_ok(self) -> bool: return self._pipe_base_ok()
    def verify_argmax(self, ids): return self.step(list(ids), rows="all", return_argmax=True)
    def launch_argmax(self, tok): return self._launch_one(tok, "argmax")
    def launch_rows1(self, tok): return self._launch_one(tok, "rows1")
    def launch_plain(self, tok): return self._launch_one(tok, "plain")
    def step_argmax(self, ids, taps: bool = True) -> int: return self.step(ids, rows="last", return_argmax=True, taps=taps)
