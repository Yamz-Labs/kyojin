"""N sessions on one graph + one backend + one weight set: each session owns its own Executor state (the KV caches), nothing else is copied.
decode_round steps every live session once, in order (aggregate tok/s ~= solo); decode_batch (the default of generate() for N > 1) stacks the rows of all sessions into ONE pass,
and on a capture-safe CUDA backend into one CUDA graph (BatchGraphDecode): weights are read once per step. Prefill is chunked so a long prompt does not starve the others."""
from __future__ import annotations

import contextlib
import time
import weakref
from typing import Callable

from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core._env import env_int
from kyojin_core._meminfo import host_mem as _host_mem
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.kv.live import PAST_CTX

from .exec import Executor
from .ops import get_ops
from ..engine.decode_plan import row_positions
from ..engine.graph_decode_ops import Programs, Rounds
from ..engine.prefix_cache import common_prefix
from ..engine.prompt_read import PromptRead
from ..backends import gemm_tune as _gemm_tune   # torch is imported lazily inside (the MLX pool has none)
from ..backends.caps import free_vram_bytes


def _alloc_keep() -> bool:
    """caps.alloc_keep of this process (ROCm iGPU): the allocator keeps its blocks while serving; False without torch (MLX pool)"""
    try:
        from kyojin_core.backends import caps
        return bool(getattr(caps.current(), "alloc_keep", False))
    except Exception:                                              # noqa: BLE001
        return False


HOST_TRIM_FRAC = 0.04              # alloc_keep devices: cached blocks go back only below this fraction of host RAM available (swap is next)


def _release_pf_scratch(be):
    """Drop fused MoE prefill scratch once prefill finishes (pure Python, safe on MLX without torch); kept on caps.alloc_keep devices
    (one entry per expert shape, sized by the largest chunk: re-allocating it every prompt is the churn alloc_keep avoids)."""
    if be is None or _alloc_keep():
        return
    k1 = getattr(be, "_k1", None)
    bufs = k1.get("moe_pf_bufs") if isinstance(k1, dict) else None
    if isinstance(bufs, dict):
        for k in [k for k in bufs if isinstance(k, tuple) and k and k[0] == "fused"]:
            bufs.pop(k, None)


_TRIM = {"n": 0, "floor": 0}


def cached_trim_bytes() -> int:
    """KYOJIN_TRIM_CACHED_GIB (default 8, 0 = off): alloc_keep devices also give the allocator's cached-but-free blocks back once they pass this size"""
    try:
        return int(float(_flags.value("trim_cached_gib")) * (1 << 30))
    except ValueError:
        return 8 << 30


def trim_alloc_cache(force: bool = False) -> bool:
    """Give the torch allocator's cached-but-free blocks back to the driver when the device is tight (free below 0.12 of the device). A long prefill allocates attention / MoE scratch whose size follows n0, so every chunk asks for a new size the cached blocks of the
    previous chunk cannot serve: reserved grows by GiBs above the live tensors (glm on the 124 GiB Strix: reserved 106 GiB for 99 GiB peak allocated,
    swap, prefill cliffs from 180K). One empty_cache costs ~ms; it only runs when free memory is below the fraction and >= 512 MiB is cached.
    caps.alloc_keep devices (unified memory: the device's free memory is always low once the pack is resident, so the device rule trimmed every chunk
    and Linux reclaimed pages every time) trim only when host RAM available < HOST_TRIM_FRAC of it."""
    try:
        rt = get_runtime("torch")
        if not rt.accel():
            return False
        cached = rt.cache_bytes()
        if cached < (512 << 20):
            return False
        if not force and _alloc_keep():
            host = _host_mem()
            if host is None or host[0] >= HOST_TRIM_FRAC * host[1]:        # host RAM not tight: only bound the cached-but-free growth
                cap = cached_trim_bytes()
                if cap <= 0 or cached < max(cap, _TRIM["floor"]):
                    return False
                rt.empty_cache()
                _TRIM["n"] += 1
                left = rt.cache_bytes()
                _TRIM["floor"] = left + cap if left >= cap else 0
                return True
        elif not force:
            free, total = rt.mem_info()
            if free >= 0.12 * total:
                return False
        rt.empty_cache()
        _TRIM["n"] += 1
        return True
    except Exception:                                              # noqa: BLE001
        return False


def session_floor_max() -> bool:
    """KYOJIN_SESSION_FLOOR=max: every session of a multi-session pool sizes its static KV for max_ctx once (as a single-session pool does), so the
    verify / decode graphs are captured at one capacity and a first long request never recaptures every width mid-decode. Costs max_ctx KV per session."""
    return _flags.value("session_floor").strip().lower() == "max"


BG_STABLE_TICKS = 4   # rounds a changed batch set must hold before its graph is captured (0 = capture at once)


def _run_taps(pool, ex):
    """the tap outputs of one run: the bound pool head's (None: _taps_from(o) reads pool.spec_head[1]), else the session's own decoder taps
    (ex.taps, set by SessionPool.decoder when the session's GraphSpec drafts with a per-session head: with --slots 1 no pool head is bound and
    the lane prefill still feeds the session head through pool.prefill(on_chunk))"""
    sh = getattr(pool, "spec_head", None)
    if sh is not None and sh[1]:
        return None
    return getattr(ex, "taps", None) or None


def _ops(pool):
    return get_ops(getattr(pool, "framework", "torch"))


def _o_taps(ops, o, names):
    """the tap rows named `names` of a run's outputs (None: not all there)"""
    if not isinstance(o, dict) or not names or not all(n in o for n in names):
        return None
    return ops.concat([o[n] for n in names], -1)


def drop_tap_rows(s: dict, pos: int | None = None) -> None:
    """the session's host tap ring after a jump of its position: truncated to `pos` (a rewind of the same tokens), None = emptied.
    The pinned buffer stays (only close() frees it)"""
    ring = s.get("ring")
    if ring is not None:
        ring.clear() if pos is None else ring.truncate(pos)


def _reset_sess(s: dict) -> int:
    """reset a session's executor state and drop prefix-mark metadata -> 0"""
    from kyojin_core.spec.state_iface import reset_states
    for k in ("psnap", "base_psnap", "dr", "park_rows"):          # before the reset: a mark still held takes a copy of its index rows
        s.pop(k, None)
    reset_states(s["ex"].state)
    s["pos"], s["logits"] = 0, None
    drop_tap_rows(s)
    return 0

class SessionRead(PromptRead):
    """the prompt read of one executor of a torch backend: GEMM tuning and KV growth scopes, chunk scratch handed back"""

    def __init__(self, ex, ids, start: int = 0, **kw):
        super().__init__(ex, ids, start, **kw)
        self.be, self.reach = getattr(ex, "be", None), self.n        # reach: the prompt's last row, KV stores grow for it at once

    @contextlib.contextmanager
    def scope(self, rows):
        from kyojin_core.spec.state_iface import prefill_reach
        with _gemm_tune.prefill_scope(rows, getattr(self.be, "dev", None)), prefill_reach(self.reach):
            yield

    def stop(self):
        trim_alloc_cache()                                           # tight device: cached chunk scratch goes back before the next (larger) chunk
        return super().stop()

    def close(self):
        _release_pf_scratch(self.be)
        trim_alloc_cache()


class SessionLane:
    """one session of a pool as a lane of engine/graph_decode_ops.Rounds; `n` goes back to the session only when the round succeeded (SessionPool._fed)"""

    def __init__(self, s: dict):
        self.ex, self.n = s["ex"], int(s["pos"])

    def drop_caps(self): pass
    def _set_live(self, n, *a, **kw): return None          # buffers of the configured capacity: nothing to size or shift


class SessionRounds(Rounds):
    """the eager rounds of a pool's sessions: the plain graph pass on static / growing stores"""

    def __init__(self, pool):
        super().__init__(_ops(pool))
        self.pool = pool

    def forward(self, lanes, toks, poss, prof=None, R: int = 1, caps=None, inputs=None, head="all", seg_lens=None, flat=None, reads=False):
        from .batch import run_batch
        pool, ops, ex0 = self.pool, self.XP, lanes[0].ex
        dev, kw = getattr(pool, "dev", None), {"rows": R} if seg_lens is None else {"seg_lens": seg_lens}
        if reads:
            kw["reads"] = True
        if flat is not None:
            kw["flat"] = flat
        rows = [len(toks) - 1] if head == "last" else None if head == "all" or len(head) == len(toks) else head
        if rows is not None:                                         # the head on a few rows only; a drafter still reads the taps of every row
            kw["head_idx"] = rows
            if pool._keep_rows() or _run_taps(pool, ex0):
                kw["keep_rows"] = True
        try:
            o = run_batch([ln.ex for ln in lanes], tokens=ops.as_long(toks, dev), pos=ops.as_long(poss, dev), **kw,
                          **{k: ops.as_long(v, dev) for k, v in (inputs or {}).items()})
        finally:
            if len(toks) > len(lanes):
                _release_pf_scratch(pool.be)
        taps = pool._extract_taps(ex0, o)
        if taps is not None and int(taps.shape[0]) == len(toks):     # taps of the head rows only: no slice per session (it could be another one's rows)
            caps["taps"] = taps
        return o["logits"].reshape(len(toks) if rows is None else len(rows), -1)

    def _eval_round(self, lanes, arrs) -> float:
        t1 = time.perf_counter()
        self.XP.materialize(arrs, [getattr(ln.ex, "state", None) for ln in lanes])
        return t1


class SessionPool:
    _plan_ctx = 0                       # the positions a conversation is planned for once max_ctx was raised past them (raise_ctx); 0 = max_ctx
    page_ctx = 0                        # positions packed page tables are sized for: the ceiling the engine will raise to, set before warm-up
    _opening = 0                        # the positions of the conversation whose session is being opened (sized_for)
    ring_rows = 0                       # tap rows kept per session in host RAM for a head that restarts cold (spec/tap_ring); 0 = none

    def __init__(self, graph, backend, weights: Callable, new_state: Callable, *, max_ctx: int, max_sessions: int = 8, run: Callable = None, chunk: int | None = None, framework: str = "torch"):
        self.framework = framework   # array library of the backend (graph.ops.get_ops)
        self.g, self.be, self.w, self._ns, self.max_ctx, self.max_sessions, self._chunk = graph, backend, weights, new_state, int(max_ctx), max_sessions, chunk
        self.dev = getattr(backend, "dev", None)     # device of the token tensors (decode_batch / step_mixed); a driver may override
        self.run = run or self._default_run          # run(executor, ids, p0) -> last-row logits [V]; default = the plain graph pass on the backend device (the server pool has no driver)
        self.sess = {}
        self._n = 0
        if self.max_sessions == 1 or session_floor_max():
            from kyojin_core.kv import tq_static
            tq_static.reserve_rows(self.max_ctx if tq_static.config() else 0)   # KYOJIN_TQ: the pool is sized for the served ctx once (no _grow peak)
        self.planned_lanes = None           # lanes the server plans (None: max_sessions)
        self.head_owes = None               # (arena) -> bytes its draft head takes outside the arena (the serving engine's)
        self.spec_head = None               # (drafter_factory() -> Drafter, tap output names): set by the driver when the graph was built with taps and the pack carries the head
        self._last_taps = {}
        self._last_run_taps = None
        self.arena_rows = None              # verify rows the slot arena is armed for (the engine sets it with the speculative head); None = not armed
        self._bg = None                     # batch row-group graphs (decode_batch); None = none captured
        self.patches = {}                   # {node id: fn(out) -> out} installed on every session executor (server --ablation runtime hooks); empty = untouched

    def _keep_rows(self) -> bool:
        """a drafter reads the taps of every row (spec head bound): row_select keeps all rows, the head alone is cut"""
        return bool(self.spec_head and self.spec_head[1])

    def _taps_from(self, o):
        return _o_taps(_ops(self), o, self.spec_head[1] if self.spec_head else None)

    def _extract_taps(self, ex, o):
        nm = _run_taps(self, ex)
        return self._taps_from(o) if nm is None else _o_taps(_ops(self), o, nm)

    def _default_run(self, ex, ids, p0):
        from kyojin_core.spec.state_iface import head_last_row
        dev, ops = str(getattr(self.be, "dev", None) or self.dev or "cpu"), _ops(self)
        t = ops.as_long(list(ids), dev)
        pos = p0 + ops.arange_like(len(ids), t)
        names = _run_taps(self, ex)                                # the pool head's taps (None: _taps_from reads them), else the session head's
        from kyojin_core.graph import engram_block as engram_stage           # Hy4 prefill: engram rows hashed + read once per pass, no per-layer sync
        staged = engram_stage.stage(ex, ids, dev)
        try:
            with head_last_row():                                      # taps on every row for a drafter (row_select keeps all, the head runs on the last row)
                o = ex.run(tokens=t, pos=pos, head_rows="all" if (names or self._keep_rows()) else "last")
        finally:
            engram_stage.release(staged, len(ids))
        taps = self._extract_taps(ex, o)
        self._last_run_taps = ops.own_copy(taps) if taps is not None else None
        lg = o["logits"]
        lg = lg.reshape(-1, lg.shape[-1])[-1]
        ops.materialize(lg, ex.state)          # lazy frameworks: KV graphs must not pile up across steps
        return lg

    @property
    def plan_ctx(self) -> int:
        """the positions every conversation is planned for: what slot arenas, reserved KV and the draft head are sized for"""
        return self._plan_ctx or self.max_ctx

    def raise_ctx(self, ctx: int) -> None:
        """one conversation may now grow to `ctx` positions; what was planned stays at plan_ctx (server/engine.Engine._raise_ctx)"""
        self._plan_ctx, self.max_ctx = self.plan_ctx, int(ctx)

    @contextlib.contextmanager
    def sized_for(self, rows: int):
        """sessions opened inside are for a conversation of `rows` positions: a long one's states are sized up to max_ctx from the start
        (a prefix restored into them must not be bounded at plan_ctx)"""
        self._opening = int(rows)
        try:
            yield
        finally:
            self._opening = 0

    def widen(self, sid: int, rows: int) -> None:
        """session `sid` will hold `rows` positions: past the planning context its states may grow to max_ctx, else they are sized for the
        planning context (no slack past it, as when max_ctx was the planned one)"""
        s = self.sess.get(sid)
        if s is None or not self._plan_ctx:
            return
        ceil = self.max_ctx if rows > self.plan_ctx else self.plan_ctx
        for st in getattr(s["ex"], "state", {}).values():
            if isinstance(st, dict) and "max_ctx" in st:
                st["max_ctx"] = ceil
        for dr in (s.get("dr"), getattr(s.get("gspec"), "dr", None)):     # a head with its own KV (`ctx`, which picks its format, stays)
            if hasattr(head := getattr(dr, "m", None), "max_ctx"):
                head.max_ctx = ceil

    def _state(self, slot, spec):
        st = self._ns(slot, spec)
        try:
            st["max_ctx"] = self.max_ctx if self._opening > self.plan_ctx else self.plan_ctx    # attention backends size their buffers from it (no capacity doubling past the context)
            if self.max_sessions > 1:
                st["_win_rows"] = True      # a sliding-window layer holds the rows its session has (kv/window_rows), not a full ring from the first token
        except TypeError:                   # object states (MLX MlaKV, None for stateless slots) do not take a key: they grow by append
            pass
        return st

    _first = None                                                    # weakref to the executor whose plans the later sessions share, until its session closes (a reopen after a flag change plans again)

    def open(self) -> int:
        if len(self.sess) >= self.max_sessions:
            raise RuntimeError(f"session pool full ({self.max_sessions})")
        self._n += 1
        t0 = time.perf_counter()
        first = self._first and self._first()                          # an open session's executor: its graph passes serve every other one (10-16 ms each in a wave of joins)
        ex = first.sibling(self._state) if first else Executor(self.g, self.be, self.w, self._state)
        if not first:
            self._first = weakref.ref(ex)
        if self.patches:
            ex.patch = dict(self.patches)
        self.sess[self._n] = dict(ex=ex, pos=0, logits=None, t_open_ms=round((time.perf_counter() - t0) * 1e3, 1))
        return self._n

    def set_patches(self, patches: dict):
        """runtime node patches for the sessions open now and every later one"""
        self.patches = dict(patches or {})
        for s in self.sess.values():
            s["ex"].patch = dict(self.patches)

    def close(self, sid: int):
        if self.__dict__.get("_arena") is not None:
            self._arena.release(sid)
        gone = self.sess.pop(sid, None)
        if gone is not None and self._first is not None and self._first() is gone["ex"]:
            self._first = None
        self._last_taps.pop(sid, None)
        if getattr(self, "_gd1", None) is not None and self._gd1[0] == sid:
            self._gd1 = None                                          # the one-row graph of this session (_decode_one_graph) goes with it
        if getattr(self, "_bg", None):                                # and every group graph it is a row of: its key never comes back, and it holds the KV of the
            self._bg = {k: g for k, g in self._bg.items() if sid not in k} or None      # whole group until the next plain round (none while prompts are read)
        if self._plain is not None and sid in self._plain[0]:
            self._plain[1][0].o.synchronize()                         # a step launched ahead may still run on them (a request cancelled in flight)
            self._plain = None                                        # the last plain round's graphs hold the KV of its sessions too (two closed 134K sessions: 3.9 GiB)
            self._plain_replayed = False

    @property
    def chunk(self) -> int:
        """rows per prefill forward: the constructor's `chunk`, else KYOJIN_PREFILL_CHUNK (read per call, the served-default profile sets it with
        setdefault after the pool may exist), else graph_spec.raw_moe_chunk (raw GGUF MoE experts on CUDA: 8192 / 4096 rows sized by the free VRAM), else 2048. Before 02/12 the pool ignored the env: a 4096-row budget tick (BatchEngine, the auto-slots
        default) ran as two 2048-row forwards, i.e. every EXL3 weight reconstructed twice (Q27 RTX: 255 vs 130 ms per 4096 rows)."""
        if self._chunk:
            return int(self._chunk)
        v = env_int("KYOJIN_PREFILL_CHUNK", 0)
        if v > 0:
            return v
        if not getattr(getattr(self, "be", None), "_moe_raw_gguf", False):
            return 2048
        from kyojin_core.spec.graph_spec import raw_moe_chunk       # lazy, and only for a CUDA raw-MoE plan: graph_spec imports torch (the MLX pool has none)
        return raw_moe_chunk(self.be) or 2048

    @chunk.setter
    def chunk(self, v):
        self._chunk = v

    launched = None                                                  # called once a prompt forward is launched: host time while the device runs it

    def prefill(self, sid: int, ids: list, on_chunk=None, ahead=None, chunk=None):
        """feed `ids` to session sid in chunks of `chunk` (default self.chunk) rows. ahead = the ids the session's NEXT prefill call starts with (the server feeds a prompt
        in slices: its next slice), [] / None = none: the SSD rows of its first chunk are read during this call's last chunk, as between the chunks
        of one call, so the next call starts warm. chunk: the caller's slice is already planned (a lone prefiller's solo plan: graph_spec.prefill_big_chunk)."""
        s = self.sess[sid]
        if s["pos"] + len(ids) > self.max_ctx:
            raise ValueError(f"session {sid}: {s['pos'] + len(ids)} tokens > max_ctx {self.max_ctx}")
        base = int(s["pos"])
        drop_tap_rows(s)                                           # a prompt read jumps the position: the kept tap rows end here
        if len(ids) == 1 and self._rows_replay([(sid, ids, True)], taps=on_chunk is not None):
            lg = self.decode_batch({sid: int(ids[0])})[sid]
            if on_chunk is not None:                               # the drafter that follows reads this row's taps off the step
                on_chunk(self._last_taps[sid], base, True)
                drop_tap_rows(s)                                   # as after any prompt read: the pool keeps none of its rows
            return lg

        def run(part, a):
            self._last_run_taps = None
            s["logits"] = self.run(s["ex"], part, s["pos"])

        def fed(_out, a, _b, end):
            s["pos"] = base + end
            taps, self._last_run_taps = self._last_run_taps, None
            if taps is not None:
                self._last_taps[sid] = taps
                if on_chunk is not None:
                    on_chunk(taps, base + a, end >= len(ids))
            if self.launched is not None:
                self.launched()
        rd = SessionRead(s["ex"], ids, chunk=int(chunk) if chunk else self.chunk, ahead=ahead)
        rd.reach, rd.be, rd.run, rd.fed = base + len(ids), self.be, run, fed
        rd.read()
        return s["logits"]

    def _rows_replay(self, items: list, taps: bool = False) -> bool:
        """is a forward of ONE prompt row per item [(sid, ids, want)] (beside decode rows or alone) a replay of a captured decode step? The last row of a prompt
        is such a row: the eager pass costs the host a launch per operation (Muse on an RTX 3090: 49 ms against 22 replayed, alone or beside two users).
        Never a capture for it, nor the first row of a text (its activations: linear_route.text_start), nor a row of an image prompt.
        taps: a drafter that follows needs the rows' taps, so the step must hand them out (it must too when any session's decoder reads them)"""
        sids = [it[0] for it in items]
        if not self._graph_ok(len(sids)) or any(int(self.sess[s]["pos"]) <= 0 or self._vision_ctx(s) is not None for s in sids):
            return False
        graphs = self._held_steps(sids)
        if graphs is None:
            return False
        head = getattr(self, "spec_head", None)
        own = [getattr(self.sess[s]["ex"], "taps", None) for s in sids]
        if not (taps or any(own) or (head and head[1])):
            return True
        for g, key in graphs:                                        # one graph reads the taps its first session names
            ex = self.sess[key[0]]["ex"]
            outs = getattr(g, "outputs", None)
            if outs is None or self._extract_taps(ex, outs()) is None or (not (head and head[1])
                    and any(getattr(self.sess[s]["ex"], "taps", None) not in (None, getattr(ex, "taps", None)) for s in key)):
                return False
        return True

    def _held_steps(self, sids):
        """the captured graphs decode_batch(sids) would replay -> [(graph, its sessions)], None: it would run eager or capture one"""
        execs = [self.sess[s]["ex"] for s in sids]
        if len(sids) > 1:
            from .arena import enabled
            ar = self.__dict__.get("_arena")
            if not self.__dict__.get("arena_plain_off") and enabled():
                if ar is None:
                    return None
                if ar.off_why is None and (ar.max_pos is None or all(self.sess[s]["pos"] + int(getattr(self, "arena_rows", None) or 1) <= ar.max_pos for s in sids)):
                    if len(sids) > self.max_sessions or not all(ar.ready(s, ex) for s, ex in zip(sids, execs)):
                        return None
                    g = self._ag.get(self.arena_bucket(len(sids)))
                    return [(g, tuple(sids))] if g is not None and g.holds() else None
        if len(sids) == 1 and not self._graph_ok():
            one = getattr(self, "_gd1", None)
            held = [(one[1] if one is not None and one[0] == sids[0] else None, tuple(sids))]
        else:
            held = [((self._bg or {}).get(k), k) for k in ([tuple(sids)] if len(sids) == 1 else self._row_groups(sids))]
        for g, key in held:
            if g is None or any(x is not self.sess[s]["ex"] for x, s in zip(g.execs, key)) or not g.holds():
                return None
        return held

    def ssd_reads(self, sid) -> bool:
        """the session's graph reads SSD row tables per prefill chunk (PLE / engram n-gram nodes): a caller feeding a prompt in slices then passes
        the next slice as prefill(ahead=)"""
        f = getattr(self.sess[sid]["ex"], "ssd_row_reads", None)
        try:
            return bool(f is not None and f())
        except Exception:      # noqa: BLE001
            return False

    def decode_round(self, nxt: dict) -> dict:
        """nxt: {sid: token to feed}; one step for each live session in the dict, returns {sid: last-row logits}"""
        out = {}
        for sid, tok in nxt.items():
            s = self.sess[sid]
            if s["pos"] + 1 > self.max_ctx:
                raise ValueError(f"session {sid}: context full ({self.max_ctx})")
            self._last_run_taps = None
            s["logits"] = self.run(s["ex"], [tok], s["pos"])
            s["pos"] += 1
            if self._last_run_taps is not None:
                self._last_taps[sid] = self._last_run_taps
                self._last_run_taps = None
            out[sid] = s["logits"]
        return out

    _plain = None                                                    # (sids, captured rounds) of the last plain batch step, None: it ran eager
    _plain_replayed = False                                          # True only when the last plain batch step was a true graph replay (never warm-eager / capture)
    _inputs_stay = False                                             # the last replayed plain step's inputs all stay on the device; outlives _plain (close)

    def decode_batch(self, nxt: dict, toks=None) -> dict:
        """Same contract as decode_round, but ONE graph pass for all sessions (row i = session i): batched linears / MoE, per-session attention state.
        toks: the input tokens as a device array in the order of `nxt` (whose values are then not read): a step launched before the last one is read (launch_ok)."""
        sids = list(nxt)
        self._plain = None
        self._plain_replayed = False
        for sid in sids:
            if self.sess[sid]["pos"] + 1 > self.max_ctx:
                raise ValueError(f"session {sid}: context full ({self.max_ctx})")
        if self._graph_ok(len(sids)):
            self.__dict__.pop("_mg", None)                           # no joiner any more: the mixed-step graphs (their layouts never come back) free their memory
            return self._decode_batch_graph(sids, nxt, None if toks is None else toks.clamp_min(0))       # graph/token_guard
        return self._decode_batch_eager(sids, nxt)

    def launch_ok(self, sids) -> bool:
        """may the next plain step of these sessions be launched on the device tokens of the last one? That one was a replay of the same sessions, its inputs need
        no host row, there is room for a row more, and every state gives a row back in place (a session that stops leaves the row launched for it: give_back)"""
        last, key = self._plain, tuple(sids)
        if last is None or last[0] != key or not all(r.feeds_itself() for r in last[1]) or any(self.sess[s]["pos"] + 1 > self.max_ctx for s in sids):
            return False
        return self._gives_back(key)

    def ahead_capable(self, sids) -> bool:
        """the structural half of launch_ok: can plain steps of these sessions ever be launched ahead? A whole-step graph, inputs that stay on the device
        (as the last replayed plain step found them) and states that give a row back in place. Nothing of the last round's own state counts (an eager or
        dropped step, no room left)"""
        return len(sids) > 1 and self._graph_ok(len(sids)) and self._inputs_stay and all(s in self.sess for s in sids) and self._gives_back(tuple(sids))

    def _gives_back(self, key: tuple) -> bool:
        execs = tuple(id(self.sess[s]["ex"]) for s in key)
        had = self.__dict__.get("_gives")
        if had is None or had[0] != (key, execs):
            from kyojin_core.spec.state_iface import rewinds_in_place
            had = self._gives = ((key, execs), all(rewinds_in_place(s["ex"].state, s["pos"] + 2, s["pos"]) for s in map(self.sess.get, key)))
        return had[1]

    def give_back(self, sid: int) -> None:
        """the last row of a session was launched for a token it never took: its state goes back one row (a state that cannot: emptied, nothing of it is reused)"""
        from kyojin_core.spec.state_iface import rewind_states
        s = self.sess.get(sid)
        if s is None:
            return
        st, n = s["ex"].state, int(s["pos"]) - 1
        if rewind_states(st, {k: {"n": 0} for k in st}, n):
            s["pos"], s["logits"] = n, None
            drop_tap_rows(s, n)
        else:
            _reset_sess(s)

    def _decode_batch_eager(self, sids, nxt):
        return self._rows_round(sids, [[nxt[s]] for s in sids], sids)

    def _rows_round(self, sids, parts, want, rope=None, mixed: bool = False) -> dict:
        """one eager pass: session sids[i] reads parts[i] at its position; -> {sid: last-row logits} of the sessions in `want`"""
        ops, lanes = _ops(self), [SessionLane(self.sess[s]) for s in sids]
        self._check_rows([t for p in parts for t in p], row_positions([ln.n for ln in lanes], [len(p) for p in parts]), sids)
        self._advance_vision(sids, parts)                            # 1-D rope packs too (rope None): the image is placed by this count
        lg, taps = SessionRounds(self).batch_prefill(lanes, parts, head=[i for i, s in enumerate(sids) if s in want], return_logits=True,
                                                     reads=max(map(len, parts)) > 1, inputs=None if rope is None else {"rope_pos": rope})
        if mixed:                                                    # a prompt slice in it: no session keeps the taps of an earlier round, none holds the block's
            taps = [None if taps is None else ops.own_copy(t) for t in (taps or sids)]
        return self._fed(sids, [len(p) for p in parts], dict(zip([s for s in sids if s in want], lg if lg is not None else ())), taps)

    def _fed(self, sids, seg, rows: dict, taps=None) -> dict:
        """a round went through: every session moves by its rows, keeps its last-row logits and its taps (taps None = the round has none to hand out,
        an entry None = that session's are dropped)"""
        for i, sid in enumerate(sids):
            s = self.sess[sid]
            s["pos"] += seg[i]
            if sid in rows:
                s["logits"] = rows[sid]
            if taps is not None:
                if taps[i] is None:
                    self._last_taps.pop(sid, None)
                else:
                    self._last_taps[sid] = taps[i]
            if taps is None or taps[i] is None or getattr(s.get("gspec"), "vram_off", False):
                drop_tap_rows(s)                              # rows read and not kept: nothing older may join the next ones
            elif self.ring_rows:
                self._keep_tail(s, taps[i])
        return rows

    def _keep_tail(self, s: dict, taps) -> None:
        """the taps of the rows just read (they end at s["pos"]) join the session's host ring"""
        from kyojin_core.backends.torch_tap_ring import TapRing
        ring = s.get("ring")
        if ring is None:
            ring = s["ring"] = TapRing(self.ring_rows)
        ring.put(int(s["pos"]) - int(taps.shape[0]), taps)

    def tap_tail(self, sid: int, pos: int):
        """the kept tap rows [n, D] ending just before row `pos`, on the pool's device; None = none contiguous up to there"""
        ring = self.sess[sid].get("ring")
        return None if ring is None else ring.tail(pos, self.sess[sid]["ex"].be.dev)

    def reuse_prefix(self, sid: int, ids: list, fed: list) -> int:
        """prefix reuse on a KEPT session: `fed` = the tokens its state holds (len == its pos). Returns the number of leading tokens of `ids` already in the state (the caller
        prefills ids[n:]); the session's pos is left at n. At most len(ids) - 1 (one row is needed for the first logits). n == len(fed): continue as is (any state kind).
        n < len(fed): rewind in place when every state slot can (AppendKV kinds: the row counter moves back); else, when the engine marked the end of an earlier prompt
        (state_iface.mark_prefix -> s["psnap"]) that is a prefix of ids, restore that snapshot (recurrent / ring slots) and return its length; else full reset, 0."""
        from kyojin_core.spec.state_iface import note_ring_tops, rewind_states, rings_hold
        s = self.sess[sid]
        drop_tap_rows(s)                                             # another prompt's rows, or a restored state
        n = common_prefix(fed, ids)
        n = min(n, len(ids) - 1, int(s["pos"]))
        if n <= 0:
            return _reset_sess(s)
        if n < s["pos"]:
            note_ring_tops(s["ex"].state, int(s["pos"]))              # before anything moves back: the rows up to here stay in the rings
            try:
                ok = rings_hold(s["ex"].state, int(s["pos"]), n) and rewind_states(s["ex"].state, {k: {"n": 0} for k in s["ex"].state}, n)
            except Exception:                                          # noqa: BLE001  (a kind with another snapshot layout: no in-place rewind)
                ok = False
            if not ok:
                m = self._restore_mark(s, fed, n)
                if not m:
                    return _reset_sess(s)
                n = m                                                  # back to a marked turn cut: only the tokens after it are read again
        n = self._spec_mark_fallback(sid, ids, n)
        s["pos"], s["logits"] = n, None
        return n

    @staticmethod
    def _restore_mark(s: dict, fed: list, n: int) -> int:
        """the deepest marked snapshot of the session (the prompt end psnap, then the earlier turn cuts lead_snaps: state_iface.mark_prefix) at most
        n tokens long, a prefix of the tokens the state holds, that fits the state (an SWA ring still holding its window): restored, its length;
        else 0 (nothing restored, or a slot failed mid-restore: the caller resets)"""
        from kyojin_core.spec.state_iface import restore_prefix
        ps = s.get("psnap")
        cands = [e for e in [ps] + list(s.get("lead_snaps") or []) if e and 0 < len(e[0]) <= n and list(e[0]) == list(fed[:len(e[0])])]
        for e in sorted(cands, key=lambda e: len(e[0]), reverse=True):
            if restore_prefix(s["ex"].state, e[1], pos=int(s["pos"])):
                if e is not ps and ps and len(ps[0]) > len(e[0]):
                    s.pop("psnap", None)                               # the state is now below the prompt-end mark
                s["pos"] = len(e[0])                                   # a later restore must not count the old position against a restored ring
                return len(e[0])
        return 0

    def _spec_mark_fallback(self, sid: int, ids: list, n: int) -> int:
        """n past the marked prompt end (generated tokens that matched the next prompt, or an in-place rewind into them) leaves a draft head that only continues
        from a mark (saved hidden state at the prompt end) unable to: the request would run plain (no draft, eager prefill). Restore the prompt-end snapshot
        instead when the head can continue from it: only n - mark tokens are read again and the request keeps the speculative path."""
        from kyojin_core.spec.state_iface import restore_prefix
        s = self.sess[sid]
        gs, ps = s.get("gspec"), s.get("psnap")
        if gs is None or not gs.drafts or not ps or self.can_spec_prefix(sid, ids, n):
            return n
        m = len(ps[0])
        if not (0 < m < n and list(ps[0]) == list(ids[:m]) and self.can_spec_prefix(sid, ids, m)):
            return n
        if restore_prefix(s["ex"].state, ps[1], pos=int(s["pos"])):
            return m
        return _reset_sess(s)                                           # a slot failed mid-restore: start over

    def clone_prefix(self, src_sid: int, dst_sid: int, ids: list, fed: list, *, psnap_override=None, shared_point=False) -> int:
        """timed _clone_prefix (dst session "t_clone_ms": the admission trace splits open / clone / mark)"""
        t0 = time.perf_counter()
        try:
            return self._clone_prefix(src_sid, dst_sid, ids, fed, psnap_override=psnap_override, shared_point=shared_point)
        finally:
            if dst_sid in self.sess:
                self.sess[dst_sid]["t_clone_ms"] = round((time.perf_counter() - t0) * 1e3, 1)

    def _clone_prefix(self, src_sid: int, dst_sid: int, ids: list, fed: list, *, psnap_override=None, shared_point=False) -> int:
        """Clone up to `min(lcp(fed, ids), len(ids)-1, src.pos)` prefix rows from `src_sid` into fresh `dst_sid`
        without mutating `src_sid`, so multiple concurrent users sharing one kept prompt overlap immediately."""
        from kyojin_core.spec.state_iface import clone_prefix as _clone, reset_states
        src = self.sess[src_sid]
        dst = self.sess[dst_sid]
        drop_tap_rows(dst)
        n = common_prefix(fed, ids)
        src_pos = int(src["pos"])
        n = n0 = min(n, len(ids) - 1, src_pos)
        if n <= 0:
            return 0
        ps = psnap_override if psnap_override is not None else src.get("psnap")
        psnap = None
        if psnap_override is not None and ps and len(ps[0]) == n:
            psnap = ps[1]
        elif n < src_pos and ps and 0 < len(ps[0]) <= n and list(ps[0]) == list(fed[:len(ps[0])]):
            # a clone resumes from the kept / active session's prompt-end mark (the point the lone path reaches), never from a shorter
            # row cut: cutting the state at an arbitrary n within the ring slack returned a different cached point than the solo run
            reset_states(dst["ex"].state)
            n = len(ps[0])
            psnap = ps[1]
        if _clone(src["ex"].state, dst["ex"].state, n, src_pos=src_pos, psnap=psnap):
            dst["pos"], dst["logits"] = n, None
            self._inherit_leads(src, dst, ids, n)
            return n
        reset_states(dst["ex"].state)
        dst["pos"], dst["logits"] = 0, None
        # the prompt-end mark is longer than the shared point n (8 users sharing 8254 tokens, marks at 8256/8257): a recurrent slot
        # cannot clone at n without a snapshot, so the coalescing snapshot base_psnap (exactly the shared point) is the source
        bp = src.get("base_psnap") if (shared_point and psnap_override is None) else None   # only a live source's shared point: a kept wave keeps its prompt-end mark
        if bp and bp[1] is not None and 0 < len(bp[0]) <= n and list(bp[0]) == list(fed[:len(bp[0])]):
            if _clone(src["ex"].state, dst["ex"].state, len(bp[0]), src_pos=src_pos, psnap=bp[1]):
                dst["pos"], dst["logits"] = len(bp[0]), None
                self._inherit_leads(src, dst, ids, len(bp[0]))
                return len(bp[0])
            reset_states(dst["ex"].state)
        return self._clone_at_mark(src, dst, fed, n0)

    def _inherit_leads(self, src: dict, dst: dict, ids: list, n: int):
        """the clone keeps the source's lead marks it holds (shared read-only snapshots): an edit of a later message of the cloned conversation,
        or the next clone of it, still finds them (without this a conversation served through clones lost its system lead at the first one)"""
        lead = [e for e in (src.get("lead_snaps") or []) if 0 < len(e[0]) <= n and list(e[0]) == list(ids[:len(e[0])])]
        if lead:
            from kyojin_core.spec.state_iface import on_own_rows
            dst["lead_snaps"] = [(e[0], on_own_rows(dst["ex"].state, e[1])) for e in lead]
        else:
            dst.pop("lead_snaps", None)

    def _clone_at_mark(self, src: dict, dst: dict, fed: list, n: int) -> int:
        """no direct clone at n (a ring / recurrent slot past its slack, the prompt-end mark beyond n): the whole source state is cloned (its
        exact end: every kind) and set back to the deepest lead mark at most n tokens long that the prompt starts with (_restore_mark); the
        clone keeps the leads up to n. 0 = none fits (dst reset)"""
        from kyojin_core.spec.state_iface import clone_prefix as _clone, on_own_rows, reset_states
        src_pos = int(src["pos"])
        marks = [e for e in (src.get("lead_snaps") or []) if 0 < len(e[0]) <= n and list(e[0]) == list(fed[:len(e[0])])]
        if not marks or src_pos <= 0:                                  # (the prompt-end psnap was tried by the caller: same ring slack rule)
            return 0
        if _clone(src["ex"].state, dst["ex"].state, src_pos, src_pos=src_pos):
            dst["pos"], dst["logits"] = src_pos, None
            dst["lead_snaps"] = [(e[0], on_own_rows(dst["ex"].state, e[1])) for e in marks]
            m = self._restore_mark(dst, fed, n)
            if m:
                dst["pos"], dst["logits"] = m, None
                return m
        reset_states(dst["ex"].state)
        for k in ("psnap", "lead_snaps"):
            dst.pop(k, None)
        dst["pos"], dst["logits"] = 0, None
        return 0

    def _check_rows(self, toks, pos, sids=None):
        """host-side guard before any kernel launch: a token id outside the vocabulary or a position past the context would poison the CUDA context with an async device assert"""
        v = (getattr(self.g, "config", None) or {}).get("vocab_size")
        if isinstance(v, int) and v > 0:
            bad = [t for t in toks if not (0 <= int(t) < v)]
            if bad:
                raise ValueError(f"token id out of range (vocab {v}): {bad[:4]} sessions {sids} rows {[i for i, t in enumerate(toks) if not (0 <= int(t) < v)][:4]}")
        bad = [p for p in pos if not (0 <= int(p) < self.max_ctx)]
        if bad:
            raise ValueError(f"position out of range (context {self.max_ctx}): {bad[:4]} sessions {sids}")

    def step_mixed(self, items: list) -> dict:
        """ONE forward for decode rows and a prefill slice ("write while reading", Sarathi-style chunked prefill): items = [(sid, ids, want_logits)]; a session with ONE id is a
        decode row, with T > 1 ids a slice of its prompt (appended at its position). Row-wise blocks run once on all rows (weights read once), attention / recurrent state
        per session (graph.batch.run_batch with seg_lens). Returns {sid: last-row logits [V]} for the items with want_logits (a prefill slice only when it ends the prompt)."""
        for sid, ids, _ in items:
            if self.sess[sid]["pos"] + len(ids) > self.max_ctx:
                raise ValueError(f"session {sid}: context full ({self.max_ctx})")
        vis = [it for it in items if self._image_rows(it[0], len(it[1]))]
        if vis:                                                       # image rows: the eager per-session prefill (Executor.run -> vision hook: overlay,
            out = {}                                                  # DeepStack, the prompt's mrope ids); the other items stay batched
            rest = [it for it in items if it not in vis]
            if rest:                                                  # the decoding rows first: an image piece never runs ahead of them
                out.update(self.step_mixed(rest))
            for sid, ids, want in vis:
                lg = self.prefill(sid, ids, chunk=len(ids))           # one forward: a drafter needs the taps of every row of the slice
                if want:
                    out[sid] = lg
            return out
        if all(len(ids) == 1 for _, ids, _ in items) and self._rows_replay(items):     # nothing but one row each: a decode round
            out = self.decode_batch({sid: int(ids[0]) for sid, ids, _ in items})
            return {sid: out[sid] for sid, _, want in items if want}
        rope = self._prompt_rope(items)                               # text rows of an image prompt: their mrope ids, explicit
        return self._rows_round([it[0] for it in items], [it[1] for it in items], {it[0] for it in items if it[2]}, rope, mixed=True)

    def set_rope_delta(self, sid: int, delta: int):
        """the mrope delta of the request now on session sid (the engine computes it from the request: VisionRun.delta, 0 for text).
        executor.rope_delta is the ONE field (eager runs, run_batch, the captured decode / verify buffers); the draft heads get the same."""
        s = self.sess[sid]
        d = int(delta)
        s["ex"].rope_delta = d
        for dr in (getattr(s.get("gspec"), "dr", None), s.get("dr")):
            for h in (dr, getattr(dr, "m", None), getattr(dr, "head", None)):
                fn = getattr(h, "set_rope_delta", None)
                if fn is not None:
                    fn(d)
                    break

    def _vision_ctx(self, sid: int):
        """the image prompt still being read on session sid (graph.exec.Executor.vision = vision.graph_hook.VisionRun), else None"""
        ctx = getattr(self.sess[sid]["ex"], "vision", None)
        return None if ctx is None or ctx.done else ctx

    def _image_rows(self, sid: int, n: int) -> bool:
        ctx = self._vision_ctx(sid)
        if ctx is None:
            return False
        from kyojin_core.vision.base import touches
        a = int(self.sess[sid]["pos"])
        return touches(ctx.spans, a, a + n)

    def _prompt_rope(self, items):
        """int64 [3, rows] rope ids of a batched step holding text rows of an image prompt (VisionRun.rope_rows), every other session at
        pos + its delta. None when no such session (the step then runs as before, delta per session in run_batch / the captured buffers)."""
        if not any(self._vision_ctx(sid) is not None for sid, _, _ in items):
            return None
        import numpy as np
        if not getattr(self.sess[items[0][0]]["ex"], "_rope_in", False):
            return None                                               # a graph without mrope ids: nothing to feed (_advance_vision still counts rows)
        rows = []
        for sid, ids, _ in items:
            a = int(self.sess[sid]["pos"])
            host = np.arange(a, a + len(ids), dtype=np.int64)
            ctx = self._vision_ctx(sid)
            if ctx is not None:
                rows.append(np.asarray(ctx.rope_rows(host)))
            else:
                rows.append(np.broadcast_to(host + int(getattr(self.sess[sid]["ex"], "rope_delta", 0)), (3, host.size)))
        return _ops(self).asarray(np.ascontiguousarray(np.concatenate(rows, axis=1)))

    def _advance_vision(self, sids, parts):
        """the prompt rows a batched step read for an image request: VisionRun counts them (no Executor.run on this path)"""
        for sid, ids in zip(sids, parts):
            ctx = self._vision_ctx(sid)
            if ctx is not None:
                ctx.at = int(self.sess[sid]["pos"]) + len(ids)

    def _graph_ok(self, rows: int = 0) -> bool:
        """whole-step CUDA graph over all sessions: a CUDA backend whose blocks are capture-safe (static KV)
        rows == 1 (one session): the single-row verdict capture_safe() is enough (the blocks see T = 1, as in the 1u graph decode), so a backend
        whose multi-row verdict refuses (windowed MLA, engram, kpool value indexer: Hy4) no longer runs the one-row plain step eager."""
        # default ON since the Qwen gate (graph == eager rows to every digit, top-1 99.7 %, KL 1.6e-4 short / 5.8e-4 @8K vs solo)
        one = rows == 1
        cs = (getattr(self.be, "capture_safe", None) if one else None) or getattr(self.be, "capture_safe_multi", None) or getattr(self.be, "capture_safe", None)
        if cs is None or not cs():
            return False
        from ..backends import caps
        return caps.current().accel and caps.on_accel(self.dev)

    @staticmethod
    def _batch_spec_maxn() -> int:
        """most sessions the batched spec is offered to (KYOJIN_BATCH_SPEC_MAXN, default 8; ABBA showed >8 regresses 10u on RTX and Strix)."""
        return env_int("KYOJIN_BATCH_SPEC_MAXN", 8, lo=1)

    def _batch_spec_ok(self) -> bool:
        """speculative decode inside the batch (the engine's rounds, spec/batch_runner): KYOJIN_SPEC not off,
        a capture-safe CUDA backend (static KV + armed GDN: every slot rewinds in place)"""
        return self._batch_spec_why() is None

    def _batch_spec_why(self):
        """None when _batch_spec_ok holds, else why batched spec is off (shown by BatchEngine: a 4u run with drafts=0 names its cause)"""
        from kyojin_core.spec.graph_spec import spec_enabled
        if not spec_enabled():
            return "KYOJIN_SPEC off"
        cs = getattr(self.be, "capture_safe_multi", None) or getattr(self.be, "capture_safe", None)
        if cs is None or not cs():
            return f"backend {type(self.be).__name__} is not capture-safe for batched verify (capture_safe_multi / capture_safe)"
        from ..backends import caps
        if not (caps.current().accel and caps.on_accel(self.dev)):
            return f"device {self.dev} is not an accelerator device"
        return None

    def _row_groups(self, sids) -> list:
        """plain batched decode rows -> balanced groups of <= the backend's decode_rows_fast rows (0 / None = one group). A backend whose decode
        kernels are gated to few rows (ROCm: T <= 8) runs N > 8 rows on its prefill paths at ~2x the step time; two 8-row graphs beat one 16-row
        graph there."""
        m = int(getattr(self.be, "decode_rows_fast", 0) or 0)
        n = len(sids)
        if m <= 0 or n <= m:
            return [tuple(sids)]
        k = -(-n // m)
        base, extra = divmod(n, k)
        out, o = [], 0
        for i in range(k):
            w = base + (1 if i < extra else 0)
            out.append(tuple(sids[o:o + w]))
            o += w
        return out

    def arena_get(self, sids):
        """the SlotArena (KYOJIN_SLOT_ARENA=1), created on first use from the session sids[0]; None = off / not eligible. arena_rows > 1 (the engine's spec depth + 1):
        the sessions' states are armed for that many verify rows BEFORE they are adopted (arming reallocates), so one arena serves plain decode and verify rounds."""
        from .arena import enabled
        if not enabled():
            return None
        ar = self.__dict__.get("_arena")
        if ar is None:
            from .arena import SlotArena, spec_enabled as arena_spec
            ex0 = self.sess[sids[0]]["ex"]
            ar = SlotArena(self.g, self.max_sessions, self.plan_ctx, self.dev)
            ar.page_ctx = self.page_ctx
            why = ar.why_not(self.be, ex0)
            ar.lanes = self.__dict__.get("planned_lanes") or ar.S
            ar.peers = lambda: [s["ex"] for s in self.sess.values() if s.get("ex") is not None]
            if owes := self.__dict__.get("head_owes"):
                ar.head_owes = owes
            if getattr(self, "spec_head", None) is not None and getattr(self, "arena_rows", None) is None and arena_spec():
                rows = int(getattr(self.spec_head[0](), "depth", 3)) + 1
                if ar.rows_refusal(rows) is None:             # armed for the speculative verify rows from the start; a drafter too deep for the
                    self.arena_rows = rows                    # arena gets one-row slots, for the plain steps
            ar.off_why = why
            if why is None and not ar.plan(ex0, int(getattr(self, "arena_rows", None) or 1)):
                why = ar.off_why
            self._arena, self._ag = ar, {}
            print(f"[arena] slots={ar.S} rows={getattr(self, 'arena_rows', None) or 1} {'ON' if why is None else 'off: ' + why}", flush=True)
        if ar.off_why is not None or (ar.max_pos is not None and any(self.sess[s].get("pos", 0) + int(getattr(self, "arena_rows", None) or 1) > ar.max_pos
                                                                     or ar.outsized(self.sess[s]["ex"]) for s in sids)):
            return None                                               # past a hook's position bound: the per-set graphs, on the same (viewed) states
        return ar

    def arena_bucket(self, n: int) -> int:
        """the row bucket of a step of n sessions (graph/arena.row_bucket)"""
        from .arena import row_bucket
        return row_bucket(n, getattr(self, "planned_lanes", None) or self.max_sessions)

    def arena_outside(self, sids) -> bool:
        """one row of a session that holds no arena slot: it keeps its own state and captured graphs, as with the arena off (adopting it drops its decoder's
        graphs, captured again for every new session: a lone client of an 8-slot server, gfx1151, waves -4 %). Company adopts."""
        ar = self.__dict__.get("_arena")
        return len(sids) == 1 and (ar is None or sids[0] not in ar.views)

    def arena_adopt(self, ar, sid, ex) -> bool:
        """ar.adopt(sid, ex) + drop every captured graph of the session's own solo decoder (GraphSpec): adopting rebinds the state tensors to arena views, and a graph
        captured on the old ones would replay on freed memory"""
        if ar.ready(sid, ex):
            return True
        self._bg = self._gd1 = None
        self.__dict__.pop("_mg", None)
        gs = (self.sess.get(sid) or {}).get("gspec")
        if gs is not None:
            gl = list(getattr(gs, "_g", {}).values()) + list(getattr(gs, "_vg", {}).values()) + [getattr(gs, "_gd", None)]
            for g in gl:
                if g is not None and hasattr(g, "g"):
                    g.g = g.out = None
        ok = ar.adopt(sid, ex)
        if ok:
            self._arena_gen = self.__dict__.get("_arena_gen", 0) + 1
        return ok

    def arena_arm(self, sids):
        """arm the sessions that are not adopted yet for arena_rows verify rows (a no-op without a speculative engine). Only what the arena pool does not
        hold already (SlotArena.holds): an armed copy of a pooled state would be dropped at once, and N sessions joining together take N of them"""
        rows = int(getattr(self, "arena_rows", None) or 1)
        ar = self.__dict__.get("_arena")
        if ar is not None and ar.off_why is None:                      # a refused arena arms nothing (its sessions keep their own one-row state)
            from kyojin_core.spec.state_iface import arm_exact
            for s in sids:
                ex = self.sess[s]["ex"]
                if not ar.ready(s, ex):
                    arm_exact({n: st for n, st in ex.state.items() if not ar.holds(n)}, rows)     # the pool is built from this shape: exactly `rows`
                    self._arena_gen = self.__dict__.get("_arena_gen", 0) + 1

    def arena_seat(self, ar, sid) -> bool:
        """one session into the arena, armed only for what the pool is still to be built from, one session at a time. False = not adoptable, or no device
        memory left for it: its own state is served by the per-set graphs (never a failed step)"""
        try:
            self.arena_arm([sid])
            return self.arena_adopt(ar, sid, self.sess[sid]["ex"])
        except Exception as exc:                                     # noqa: BLE001
            from kyojin_core.engine.lanes import is_oom
            if not is_oom(exc):
                raise
            ar.give_up(sid)
            print(f"[arena] no device memory for session {sid} to join: per-set graphs", flush=True)
            return False

    def arena_holds(self, rows: int = 1) -> tuple:
        """the state names whose buffers, `rows` verify rows included, a slot of the arena already holds: sizing a session counts nothing for them"""
        ar = self.__dict__.get("_arena")
        return tuple(ar.fixed) if ar is not None and ar.off_why is None and ar.rows >= rows else ()

    def _arena_decode(self, sids, nxt, toks=None):
        """KYOJIN_SLOT_ARENA=1: plain decode rows of any session subset through ONE captured graph per row bucket (graph/arena.py); None = not eligible
        (the per-set graphs run). Counters in arena_stats()."""
        if self.__dict__.get("arena_plain_off"):
            return None                                               # the speculative rounds could not use the arena: plain steps stay per-set too (an arena plain graph would turn speculation off)
        ar = self.arena_get(sids)
        if ar is None or len(sids) > self.max_sessions:
            return None
        from kyojin_core.backends.cuda.graph_decode import ArenaGraphDecode
        execs = [self.sess[s]["ex"] for s in sids]
        for s in sids:
            if not self.arena_seat(ar, s):                              # rebinds the state tensors: every graph captured on the old ones is dropped there (also when a later session refuses)
                ar.n_refused += 1
                if ar.n_refused == 1:
                    print(f"[arena] session {s} not adoptable ({ar.off_why or 'state shape / cap / history depth'}): per-set graphs", flush=True)
                return None
        B = self.arena_bucket(len(sids))
        ag = self._ag.get(B)
        if ag is None:
            ag = self._ag[B] = ArenaGraphDecode(execs[0], ar, B)
            print(f"[arena] bucket {B} graph (slots in use {len(ar.slot)})", flush=True)
        ag.rows_meta = (execs, [ar.slot[s] for s in sids], [int(getattr(e, "rope_delta", 0)) for e in execs])
        lg = ag.run([nxt[s] for s in sids] if toks is None else toks, [self.sess[s]["pos"] for s in sids]).clone()
        replayed = bool(getattr(ag, "last_replayed", getattr(ag, "g", None) is not None))
        if replayed:
            self._plain = (tuple(sids), [ag])
            self._inputs_stay = ag.inputs_stay()
        self._plain_replayed = replayed
        taps = self._extract_taps(execs[0], ag.outputs())               # a drafter reads the row of every step, a plain one's too (the cat copied the graph's static rows)
        return self._fed(sids, [1] * len(sids), dict(zip(sids, lg)), None if taps is None else [taps[i:i + 1].detach() for i in range(len(sids))])

    def arena_stats(self) -> dict:
        ar = self.__dict__.get("_arena")
        if ar is None:
            return {}
        return {"off_why": ar.off_why, "refused": ar.n_refused, "slots_used": len(ar.slot), "buckets": {B: {"capture": g.n_capture, "replay": g.n_replay, "eager": g.n_eager}
                                                                                                     for B, g in self._ag.items()}}

    KEEP_WIDE = 1 / 16                                                # of the free memory: the graphs of a wide batch kept while fewer of its lanes decode

    def group_graphs(self, keys) -> dict:
        """the captured group graphs worth keeping when the groups `keys` decode: theirs, and those of the widest batch before them while they are small. Its
        lanes leave one by one, and the next burst runs on the same sessions: freed, that burst starts with eager rounds and a capture"""
        now = {k: g for k, g in (self.__dict__.get("_bg") or {}).items() if all(s in self.sess and g.execs[i] is self.sess[s]["ex"] for i, s in enumerate(k))}
        out = {k: g for k, g in now.items() if k in keys}
        top = max((len(k) for k in now), default=0)
        wide = {k: g for k, g in now.items() if len(k) == top > max(map(len, keys), default=0)}
        if wide:
            free = free_vram_bytes(getattr(self, "dev", None))
            if free is None or sum(getattr(g, "room", 0) for g in wide.values()) <= self.KEEP_WIDE * free:
                out.update(wide)
        return out

    def _decode_batch_graph(self, sids, nxt, toks=None):
        from kyojin_core.backends.cuda.graph_decode import BatchGraphDecode
        one_only = len(sids) == 1 and not self._graph_ok()
        if len(sids) > 1:                                            # one row keeps its own graph: through the slot table it costs more (rtx 35B: 8.6 ms against 8.3)
            r = self._arena_decode(sids, nxt, toks)
            if r is not None:
                return r
        if one_only:                                                 # one row through the 1-row verdict only: the single-session graph
            return self._decode_one_graph(sids[0], nxt[sids[0]])
        keys = self._row_groups(sids)
        bgs = self.__dict__.get("_bg") or {}                          # {row group (sids): BatchGraphDecode}; `_bg = None` frees them all
        # a changed set (join / leave wave): a capture costs 0.4-0.8 s, an eager round ~3x a replay; the new set captures only once it held
        # BG_STABLE_TICKS rounds in a row (max_seen=1: another set starts the count again), meanwhile eager (same logits)
        progs = Programs(bgs, self.__dict__.setdefault("_bg_seen", {}), (), "BatchGraphDecode")
        if len(sids) >= 4 and not all(k in bgs for k in keys) and progs.admit(tuple(sids), BG_STABLE_TICKS, max_seen=1, once=True) == "warm":
            self.stats_bg_hold = getattr(self, "stats_bg_hold", 0) + 1
            return self._decode_batch_eager(sids, nxt)
        bgs = self._bg = self.group_graphs(keys)                      # free a stale capture first
        out, at = {}, 0
        for k in keys:
            bg = bgs.get(k)
            if bg is None:
                bg = bgs[k] = BatchGraphDecode([self.sess[s]["ex"] for s in k])
            free = free_vram_bytes(self.dev) if getattr(bg, "g", True) is None else None
            lg = bg.run([nxt[s] for s in k] if toks is None else toks[at:at + len(k)], [self.sess[s]["pos"] for s in k])
            if free is not None and bg.g is not None:
                bg.room = max(0, free - free_vram_bytes(self.dev))
            at += len(k)
            lg = lg.clone()                                       # session logits must not alias the graph's private pool: a recapture / eviction releases that pool while sess[sid]["logits"] still holds a row of it (freed later into a dead pool = allocator free-list corruption, SEGV at N>=4)
            taps = self._extract_taps(self.sess[k[0]]["ex"], bg.outputs())
            if taps is not None:
                taps = taps.detach()                                  # _taps_from's cat already copied the graph's static rows: a view per session
            out.update(self._fed(k, [1] * len(k), dict(zip(k, lg)), None if taps is None else [taps[i:i + 1] for i in range(len(k))]))
        replayed = all(bool(getattr(bgs[k], "last_replayed", getattr(bgs[k], "g", None) is not None)) for k in keys)
        if replayed:
            self._plain = (tuple(sids), [bgs[k] for k in keys])
            self._inputs_stay = all(bgs[k].inputs_stay() for k in keys)
        self._plain_replayed = replayed
        return out

    def _decode_one_graph(self, sid, tok):
        """one session, a backend whose multi-row verdict refuses (Hy4: engram / windowed MLA / kpool value indexer): graph_decode.GraphDecode, which stages
        the host-side rows (engram hashed rows, PLE n-grams, embed rows) into static buffers OUTSIDE the capture (BatchGraphDecode does not: its capture
        fails on the host copy and the step stays eager). ONE such graph per pool (self._gd1 = (sid, GraphDecode)): another session takes the slot (the old
        capture is freed first), close(sid) frees it; a KV capacity change recaptures it."""
        from kyojin_core.backends.cuda.graph_decode import GraphDecode
        s = self.sess[sid]
        cur = getattr(self, "_gd1", None)
        if cur is None or cur[0] != sid or cur[1].ex is not s["ex"]:
            self._gd1 = None                                          # free the previous capture before a new one
            cur = self._gd1 = (sid, GraphDecode(s["ex"]))
        gd = cur[1]
        o = gd.run(int(tok), s["pos"])
        lg = o["logits"].reshape(-1)
        taps = self._extract_taps(s["ex"], o)
        return self._fed([sid], [1], {sid: lg},                       # lg: a static tensor after the capture, consume it before the next round
                         None if taps is None else [taps[-1:].detach().clone()])

    def decoder(self, sid: int):
        """the session's whole-prompt decoder, kept for the session (its CUDA graphs: decode, verify, draft persist across prompts):
        GraphSpec over the bound head (spec_head), else the shared greedy_decoder (the pack's own head when it has one, KYOJIN_SPEC=0 = plain graph decode)"""
        from kyojin_core.spec.graph_spec import GraphSpec, PlainDecode, greedy_decoder, spec_enabled
        s = self.sess[sid]
        gs = s.get("gspec")
        if gs is None:
            if self.spec_head is not None and spec_enabled():
                mk, taps = self.spec_head
                dr = mk()
                gs = (PlainDecode(s["ex"], copy=dr) if getattr(dr, "copy_only", False)    # no head: plain steps on the spec-off KV, measured copies
                      else GraphSpec(s["ex"], dr, taps, depth=getattr(dr, "depth", None)))
            else:
                gs = greedy_decoder(s["ex"])                                 # the pack's own head (Q27 MTP) lands here too: a GraphSpec as well
            if hasattr(gs, "reserve_floor") and (self.max_sessions == 1 or session_floor_max()):
                gs.reserve_floor = self.plan_ctx                             # the only session may reach it anyway: size its KV once at warm-up
            dr = getattr(gs, "dr", None)                                     # the head picks its KV format by the served ctx (mtp_gqa.head_kv_packed:
            for h in (dr, getattr(dr, "m", None), getattr(dr, "head", None)):   # packed above 131072 on CUDA). Nothing gave it the ctx on this path, so
                if h is not None and hasattr(h, "ctx") and h.ctx is None:   # a 1-slot 245K kept a fp16 head KV (988 MiB vs ~280 MiB packed)
                    h.ctx = self.plan_ctx
            if self.max_sessions > 1:                                        # lanes can leave a lone one behind
                from kyojin_core.spec import tap_ring
                self.ring_rows = tap_ring.ROWS if tap_ring.needs_taps(gs) else 0
            if (cost := getattr(gs, "cost", None)) is not None:              # what a pass costs is the card's: a decoder made for one more session does not try
                gs.cost = self.__dict__.setdefault("_pass_cost", cost)       # (and capture) every width again to learn it
            s["gspec"] = gs                                                  # (the start-up fit sees the real peak; no regrow + recapture per request)
        tp = tuple(getattr(gs, "taps", None) or ())                          # the session's own head reads the trunk's tap rows: the pool run of this
        try:                                                                  # session's executor returns them too (prefill on_chunk feeds the head)
            outs = tuple(s["ex"].g.outputs)
        except AttributeError:
            outs = ()
        if tp and all(n in outs for n in tp):
            s["ex"].taps = tp
        return gs

    def can_spec_prefix(self, sid: int, ids: list, cached: int) -> bool:
        """True if session `sid`'s decoder (GraphSpec or graphed PlainDecode) can continue from `cached` prefix tokens."""
        cached = int(cached or 0)
        if cached <= 0 or cached >= len(ids) or sid not in self.sess:
            return False
        gs = self.sess[sid].get("gspec")
        if gs is None:
            return False
        if not gs.drafts:
            return bool(getattr(gs, "graph", False))
        can = getattr(gs.dr, "can_reuse_prefix", None)
        if can is not None:
            return bool(getattr(gs, "cold_resume", False)) or bool(can(ids, cached))   # GraphSpec: a refused reuse runs with a cold head (generate)
        # Stateless / tap-less drafters (e.g. ngram, DSpark without head KV) can always continue from a prefix hit
        return not bool(getattr(gs.dr, "needs_taps", False))

    def stream(self, sid: int, ids: list, n_new: int, stop=(), emit=None, pick=None, reserve_ahead=None, should_handoff=None, mark_at=None, on_mark=None, cached: int = 0) -> list:
        """one whole prompt on the session's decoder (when cached == 0 states reset in place; when cached > 0 continues from prefix hit), prompt prefill chunked.
        emit / pick / reserve_ahead / should_handoff / mark_at / on_mark / cached: see GraphSpec.generate. Returns the new ids; s["spec_stats"] = draft counters."""
        s = self.sess[sid]
        if len(ids) + 1 > self.max_ctx:
            raise ValueError(f"session {sid}: {len(ids)} tokens > max_ctx {self.max_ctx}")
        n_new = max(1, min(int(n_new), self.max_ctx - len(ids)))
        gs = self.decoder(sid)
        a0, d0, r0 = getattr(gs, "acc", 0), getattr(gs, "drafted", 0), getattr(gs, "vrounds", 0)
        cached = int(cached or 0)
        if cached <= 0 and getattr(gs, "_used", None) is False:
            # a decoder resets the states itself only from its second prompt on (GraphSpec._used): a decoder made for a session whose executor already
            # ran rows (batch prefill / batch decode before the first solo prompt) would continue from the stale row counters, and the append KV
            # stores (MLA latent: rows written at state n) would put the new prompt after the old one (glm 32K: n 63617 = 31715 + 31902 stale rows)
            from kyojin_core.spec.state_iface import reset_states
            reset_states(s["ex"].state)
        s["pos"], s["logits"] = cached, None
        drop_tap_rows(s)
        kw = {}
        if should_handoff is not None or (mark_at is not None and on_mark is not None) or cached > 0:
            import inspect
            params = inspect.signature(gs.generate).parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if should_handoff is not None and (has_varkw or "should_handoff" in params):
                kw["should_handoff"] = should_handoff
            if mark_at is not None and on_mark is not None and (has_varkw or ("mark_at" in params and "on_mark" in params)):
                kw["mark_at"] = mark_at
                kw["on_mark"] = on_mark
            if cached > 0 and (has_varkw or "cached" in params):
                kw["cached"] = cached
        out = gs.generate(ids, n_new, stop, emit=emit, pick=pick, reserve_ahead=reserve_ahead, **kw)
        hp = getattr(gs, "_handoff_pos", None)
        if hp is not None:
            s["pos"] = int(hp)
        else:
            s["pos"] = len(ids) + len(out) - 1
        s["spec_stats"] = dict(accepted=getattr(gs, "acc", 0) - a0, drafted=getattr(gs, "drafted", 0) - d0, verify_rounds=getattr(gs, "vrounds", 0) - r0,
                               spec=type(gs).__name__, policy=dict(getattr(gs, "pstats", None) or {}))
        return out

    def spec_generate(self, sid: int, ids: list, n_new: int, stop=()) -> list:
        """greedy speculative decode of ONE session with the model's own head (spec/graph_spec.GraphSpec: one verify pass, in-place rewind of a rejected tail)"""
        return self.stream(sid, ids, n_new, stop)

    def generate(self, prompts: dict, n_new: int, argmax: Callable, batched: bool = None) -> dict:
        """greedy: prompts {sid: ids}; interleaved decode rounds; returns {sid: [new ids]}.
        ONE prompt + a bound head + KYOJIN_SPEC != 0 (default ON): speculative decode (greedy argmax of the target; argmax arg is ignored on that path)."""
        from kyojin_core._env import spec_env_on
        if self.spec_head is not None and len(prompts) == 1 and spec_env_on():
            sid, ids = next(iter(prompts.items()))
            return {sid: self.spec_generate(sid, ids, n_new)}
        if batched is None:                                           # N > 1 sessions: ONE pass per round (weights read once)
            batched = len(prompts) > 1
        res = {sid: [] for sid in prompts}
        for sid, ids in prompts.items():
            lg = self.prefill(sid, ids)
            res[sid].append(argmax(lg))
        for _ in range(n_new - 1):
            lg = (self.decode_batch if batched else self.decode_round)({sid: r[-1] for sid, r in res.items()})
            for sid, l in lg.items():
                res[sid].append(argmax(l))
        return res
