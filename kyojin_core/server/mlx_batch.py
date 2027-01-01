"""MlxEngine multi-session decode batching (KYOJIN_MLX_BATCH=auto|1|0, --slots).

The engine stays serial for one user (spec decode, pipelining, prefix cache, disk tier: unchanged). When slots > 1 and a second request is
waiting, the engine starts a Wave (`start`): up to `slots` sessions, each with its OWN stepper lane (executor + state, shared weights / backend, armed
with `--ablation` when active). The engine's admission (MlxEngine._next_request / _admit_one) admits into it, MlxEngine._tick runs its tick. Per tick:
  - admitted sessions reuse RAM prefix snapshots (`engine.snaps`, LRU) and disk checkpoints (`engine.disk`), reporting exact `cached_tokens`;
  - prefill runs in bounded sub-chunks (`PF_CHUNK`, default 1024; CED / pinned `engine_chunk` keeps its piece size): all prefilling
    lanes advance when nobody is decoding yet (enabling cooperative prefix sharing on shared system prompts), and at most one prefilling lane advances
    per tick (round-robin) once any lane is decoding, and only while the prefill ticks have not taken more than PF_SHARE of the wall time since
    lanes decode (one piece per decode round left 3 decoding lanes 4 tok/s in all while a 32K prompt was read);
  - all decoding sessions advance by one token in a single graph pass (backends/mlx_batch_decode.py: weights read once for N rows);
  - prefill checkpoints and clean post-decode continuations are saved back into `engine.snaps` (RAM-bounded LRU) so multi-turn 4u workloads hit cache.
New requests join between ticks. A request with images reads the pieces that still hold image rows alone on its lane (the vision hook places
them there); everything after its last image (cached images included) is a text lane: cross-lane passes, mixed steps, drafter."""
from __future__ import annotations

import contextlib
import time
import traceback

from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.backends import mlx_memory
from kyojin_core.backends.lane_store_mlx import MlxLaneStore
from kyojin_core.backends.lane_store_mlx_solo import MlxSoloStore
from kyojin_core.engine.lanes import is_handle_limit as is_reslimit, is_oom
from kyojin_core.engine import lane_ops, lone
from kyojin_core.engine.chunk import chunk_end, half_rows
from kyojin_core.engine.lane_ops import images_ahead, model_ids, rope_delta, set_lane_vision
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.lanes import LaneSet, bump_stats, exc_summary, prompt_left, spec_lane_cap_ok, tokens_left
from kyojin_core.engine.marks import disk_row
from kyojin_core.engine.prefix_cache import PrefixPolicy, prefix_digests
from kyojin_core.engine.prompt_read import tap_tail_add
from kyojin_core.engine.sched import bp_plan_ragged, want_points
from kyojin_core.engine.startup import LONG_CHUNK
from kyojin_core.engine.scheduler import PrefillCuts, PrefillShareGate, UnifiedRoundMixin, waiting_heads, wanted_prefix_key
from ._engine_common import OFF_VALUES
from kyojin_core.spec.arm import is_copy_only, taps_reach
from kyojin_core.spec.sampler import SampledRows, may_draft, pick_window
from kyojin_core.spec.state_iface import head_pick
from kyojin_core.spec.stepper_spec import EngineSpecMixin
from kyojin_core.backends.mlx_state import _Lane, _fresh_state
from kyojin_core.spec.lane_rounds import (                                   # noqa: F401  (the wave's lane names)
    _lane_plain, _lane_spec, _new_lane_stepper, batch_spec_depth, batch_spec_on, lane_drafts)
from . import mlx_meta

_clock = time.perf_counter            # the wall clock of the prefill / decode share and of the K-lane break-even (tests swap it)
PF_CHUNK = 1024                       # prefill sub-chunk rows in batch mode (raised to PF_CHUNK_BIG when RAM headroom allows)
PF_CHUNK_BIG = 2048                   # clears foreign_pfi8.MIN_ROWS (2048) and Q8Grouped.min_pairs (12288 at top-8)
PF_BIG_FREE_BYTES = 16 << 30          # reclaimable RAM floor before raising batch PF_CHUNK from 1024 to 2048
BATCH_PREFILL = "auto"   # cross-lane batched prefill (Wave._batch_prefill): auto = on for DSA-MLA and MoE graphs (moe_experts / moe_latent) and for dense graphs
# whose only states are attention KV (Wave._bp_auto). DS4.1 Mac, 8 agents: TTFT p50 -20 %, p95 -55 %, agg +19 %. 1 = every model, 0 = off.
# q35 (dense GDN, per-session recurrent loops): TTFT 2x worse batched, so off there
BP_MAX = 512   # mixed-step auto guard (and override hook for tests): prompts above this stay out of auto mixed steps
BP_PF_MAX = 2048   # cross-lane _batch_prefill ceiling when BP_MAX is at default: concurrent 1.8K-2K agent suffixes share MoE weight reads
MIX_AUTO_ROWS = 512   # KYOJIN_MLX_MIX_ROWS unset / -1: rows of a mixed step on a graph without recurrence (Wave._mix_auto), while every prompting
# lane has <= BP_MAX rows left (8K prompts mixed into decode: +4-6 % wall)
MIX_STATES = ("attn_", "kpool_", "engram")   # blocks whose state is a history of positions; a recurrent or convolution state stays off (there the mixed
# pass costs what the prefill and the step cost apart)


def mode() -> str:
    """KYOJIN_MLX_BATCH policy: 'auto' (default: batch when engine.batch_slots > 1), 'on' (force on), 'off' (opt-out)."""
    raw = _flags.value("mlx_batch").strip().lower()
    if raw in OFF_VALUES:
        return "off"
    if raw in ("1", "on", "true", "yes"):
        return "on"
    return "auto"


def enabled(engine=None) -> bool:
    m = mode()
    if m == "off":
        return False
    if engine is None:
        return m == "on"
    st = engine.st
    if st is None or st.rebuild is None or st.ex is None:
        return False
    return int(engine.batch_slots) > 1


def _pf_headroom_ok() -> bool:
    """True when active Metal memory is under 70% of the working-set budget and reclaimable RAM leaves >= PF_BIG_FREE_BYTES."""
    if _flags.value("mlx_chunk"):
        return False
    try:
        from kyojin_core.engine import kv_budget as KB
        rt = get_runtime("mlx")
        bud = int(rt.device_info().get("max_recommended_working_set_size") or 0)
        act = int(rt.active_bytes())
        free = KB.reclaimable_bytes()
        return bud > 0 and act < int(0.70 * bud) and free is not None and int(free) >= PF_BIG_FREE_BYTES
    except Exception:                                        # noqa: BLE001
        return False


def pf_chunk(engine) -> int:
    """Prefill sub-chunk size in batch mode (prevents decode starvation on joiners and matches snapshot stride).
    Pinned `engine_chunk` steppers (CED) keep their required piece size; default 1024 rises to PF_CHUNK_BIG when headroom allows."""
    C = max(1, int(engine.chunk_override or 1))
    if engine.st.engine_chunk:
        return C
    if PF_CHUNK <= 0 or C <= PF_CHUNK:
        return C
    if PF_CHUNK == 1024 and C >= PF_CHUNK_BIG and _pf_headroom_ok():
        return PF_CHUNK_BIG
    return PF_CHUNK


def _relieve(engine, incoming=()) -> None:
    """the engine's throttled memory-pressure check: asked at admission, at each prefill tick and each decode tick"""
    relieve = getattr(engine, "relieve_memory_pressure", None)
    if relieve is not None:
        relieve(incoming)


class Wave(PrefillCuts, UnifiedRoundMixin):
    """ONE MLX lane wave over the engine Scheduler (engine/scheduler.py, one loop over this wave's hooks): from K=1 (lone lane over engine.st: full-prompt prefill, vision, lone_arm, pipelined plain
    decode, promotion to K>1) to K>=2 batch lanes (own stepper state each, shared weights, cooperative prefix sharing, batch_step / batch_verify)."""

    lane_store_cls = MlxLaneStore                            # the per-lane stepper state behind the lane operations (engine/lane_ops.py)
    _spec_during_prefill = True
    lone = False                                             # a K=1 wave: its one lane is _Solo (engine.st by reference), nobody joins it
    admits = True                                            # the serve loop runs an admission round per tick

    def handover(self):
        """-> (request, token, pick) of the K=1 lane that handed over (the wave is detached), else None; token None: it handed over between
        two pieces of its prompt, no token yet"""
        return self.lanes.handover()

    def __init__(self, engine, K: int, idle=None, lone: bool = False):
        from kyojin_core.server import mlx_engine as ME
        self.K = 1 if lone else int(K)
        self.lone = self.K == 1
        self.engine, self.ME = engine, ME
        if self.lone:
            self.lane_store = MlxSoloStore(self)
            self.admits = False                  # the lone lane over engine.st: nobody joins it
        self.lanes = self._lanes_set = LaneSet(
            self.K,
            factory=lambda: _Lane(_new_lane_stepper(self.engine, self.spec), self.spec),
            idle=[] if self.lone and idle is None else idle,
            reuse_ok=lambda ln: ln.spec == self.spec,
            on_reuse=lambda ln: _lane_spec(ln.st),
            on_park=lambda ln, pool: ln.park(pool),
            on_sync=lambda _: self._sync_act(),
            admits=self.admits,
            lone=self.lone,
        )
        self._pf_gate = PrefillShareGate()
        self.queued = []
        self.BD = self.mx = self.lane_ver = self._defer = None   # _defer: [lane, ticks] a Metal resource limit parked out of the decode rounds
        self._pipe = self._dsamp = self._bp_a = self._mix_a = self._tight_ram_v = None   # the decode step in flight / device sampler / auto-policy and tight-RAM verdicts, memoized
        self.spec = self.coop_full = False
        self.depth = self.win = 0
        if self.lone:
            return
        from kyojin_core.backends import mlx_batch_decode as BD
        from kyojin_core.backends.mlx_runtime import load_mlx_core
        mx = load_mlx_core()
        self.BD, self.mx = BD, mx
        self.spec = batch_spec_on(engine)
        self.depth = batch_spec_depth(engine) if self.spec else 0
        self.win = int(engine.st.tap_window or 128) if self.spec else 0
        self.coop_full = bool(engine.batch_pf_full)
        # ONE round = spec.round.run_batch over the lanes' verify adapter: one batch_verify of every lane, per-lane rewind / replay, taps, push
        def _verify(lanes, rows, greedy):
            mlx_memory.other_work_ran()
            with head_pick(pick_window([ln.pk for ln in lanes])):
                return BD.batch_verify([ln.st for ln in lanes], rows) if greedy else BD.batch_verify([ln.st for ln in lanes], rows, greedy=False)
        self.lane_ver = EngineSpecMixin.lane_verifier(_verify, self._lane_replay, keep=self._on_taps, stats=engine.stats, count="batch_spec_")
        self.lane_ver.ragged = True

    # ------------------------------------------------------------------ lanes
    @property
    def idle(self) -> list:
        return self.lanes.idle

    def _sync_act(self):
        self.engine._batch_act = self.lanes.snapshot()

    def take(self) -> _Lane:
        return self.lanes.take()

    def arm(self, ln):
        """the lane read its whole prompt: arm its drafter like Wave.lone_arm (reset, prompt taps); the first token reaches it on its push"""
        ln.dr, ln.sp, ln.cp, ln.cp_n = None, [0, 0, 0], None, 0
        ln.gap_clear()
        dr = ln.st.drafter
        cpo = dr is not None and is_copy_only(dr)
        if not (self.spec and ln.spec and dr is not None and may_draft(ln.pk)):
            return
        ids = ln.s.ids if len(ln.fed) <= len(ln.s.ids) or cpo else ln.fed     # a lane adopted mid-decode: the head reads the reply so far too (_cp_text does it for copies)
        text = model_ids(ln.s, ids)                          # an image request: the drafter reads the image token, the prefix keys stay `ids`
        if dr.needs_taps:
            tt = ln.tt
            if not taps_reach(tt, len(ids), 1):   # a short tail (a lane that ended in plain rounds, then a short new suffix) still arms: the window fills
                resume = getattr(dr, "cold_resume", None)
                if resume is None and not getattr(dr, "cold_start", False):
                    self.engine.stats["batch_spec_no_taps"] += 1  # restored with no taps up to the prompt end: pad drafts
                    return
                if (rope := getattr(dr, "set_prompt_rope", None)) is not None:
                    rope(rope_delta(ln.s) if ln.s.vl else 0)
                dr.prompt_keys = list(ids) if ln.s.vl else None
                if resume is not None:
                    resume(text, len(ids))
                else:                                         # a head that joins at any row: an empty context at the next one, the verify rows fill it
                    dr.reset(text)
                    dr.state.n_ctx = len(ids)
                ln.tt = None                                  # stale pre-gap tail dropped; the next verify round restarts ln.tt at len(ids)
            else:
                ent = self.engine.prefix.entries.get(ln.pc_key) if ln.pc_key is not None else None
                self.engine._draft_ingest(dr, ids, tail=tt, pc=ent[2] if ent is not None else None,    # from the drafter state kept with the restored entry: O(tail), not O(ctx)
                                          **(dict(text=text, delta=rope_delta(ln.s)) if ln.s.vl else {}))
        elif cpo:                                            # the controller's copies are the drafts (as lone_arm): none where the controller refuses the request (arm.controlled, KYOJIN_SPEC_POLICY=0) -> plain lane
            ln.cp = self.engine._spec_policy(ln.pk)
            if ln.cp is None:
                return
            ln.cp.reset(text)
            dr.reset(text)
        else:
            dr.reset(text)
        ln.dr = dr

    # ------------------------------------------------------------------ copy-only lanes (the lone lane's rules, per lane)
    def _cp_text(self, ln) -> None:
        """the controller's text catches up with the lane: prompt + every emitted token up to ln.nxt (the one handed over, not yet fed). Lazy and idempotent:
        the prefill's first token, plain pipelined rounds and verify rounds all reach it the same way, before any copy lookup"""
        n = len(ln.s.ids)
        gen = ln.fed[n:] + ([ln.nxt] if ln.nxt is not None else [])
        if len(gen) > ln.cp_n:
            ln.cp.push(gen[ln.cp_n:])
            ln.cp_n = len(gen)

    def _cp_ready(self, ln) -> bool:
        """a copy-only lane with a copy that pays to verify now (what ends a pipelined plain stretch)"""
        if ln.cp is None or ln.nxt is None:
            return False
        left = tokens_left(ln.s)
        if left <= 0:
            return False
        self._cp_text(ln)
        return bool(ln.cp.copy_ready(left))

    def _copy_drafts(self, dec: list) -> list:
        """the drafts of a copy round: each copy-ready lane's controller decides (copy / plain on value); the others ride the pass with no draft"""
        out = []
        for ln in dec:
            d = []
            if self._cp_ready(ln):
                left = tokens_left(ln.s)
                if ln.cp.decide(left) == "ng":
                    d = list(ln.cp.draft(ln.dr, left))[:max(0, left)]
            out.append(d)
        return out

    # ------------------------------------------------------------------ K=1 lone lane: its speculative run is engine/lone (state: ln.spec, a LoneRun)
    def _now(self) -> float:
        return self.ME.time.perf_counter()               # the engine module's clock (the tests' virtual clock swaps it, as the lone run always read it)

    def lone_arm(self, ln, pick=None):
        """the speculative run of the lone lane `ln` (engine/lone.LoneRun over this backend's verify adapter), None when the engine cannot
        arm it (MlxEngine._spec_arm)"""
        if not self.engine._spec_arm(ln.s, pick):
            return None
        return lone.LoneRun(self.engine, ln.s, pick, clock=self._now, concat=self.ME._rows,
                            samp=SampledRows([pick]) if pick is not None else None)

    def lone_round(self, ln):
        """one round of the lone lane over engine.st: the finish reason, or None to go on"""
        return ln.spec.round(ln, self.engine.st, mlx_meta.plain_cover_frac)

    def adopt(self, first, adopt) -> _Lane:
        """promotion: the K=1 state moves into a lane (a shallow snapshot: MLX arrays are values). Without a token (the prompt is half read) the
        lane stays a prefiller from the rows it holds: this wave reads the rest and arms its drafter at the prompt's end"""
        engine = self.engine
        tok, pk = adopt
        ln = self.take()
        rows = len(engine.fed) if tok is None else len(first.ids)
        ln.st.restore(engine.st.snapshot())
        if ln.st.ex is not None:
            set_lane_vision(ln.st.ex, first, rows)               # the rope delta goes with the state
        ln.tt = engine.tap_tail if self.spec else None
        ln.s, ln.pos, ln.pc_key = first, rows, None
        ln.fed, ln.fed_ns = list(engine.fed), engine.fed_ns
        ln.disk_pending, engine.disk_pending = engine.disk_pending, None     # its checkpoint goes with it: the solo lane's next request would write over it
        ln.nxt, ln.pk = None, (None if pk is engine.pick else pk)
        ln.s.t_last = time.perf_counter()
        engine.stats["batch_promoted"] += 1
        sp = engine.__dict__.pop("_lone_sp", None)
        if tok is not None:
            self.arm(ln)
        if sp and sp[0] is first:
            ln.sp = [ln.sp[i] + sp[1][i] for i in range(3)]
        return ln

    def join(self, ln, tok):
        """the adopted lane joins: its first token is already handed over, its drafter reads it (no token: it reads on as a prefiller)"""
        self.lanes.admit(ln)
        self.engine.stats["batch_admitted"] += 1
        if tok is None:
            return
        ln.nxt = int(tok)
        if ln.dr is not None:
            ln.dr.push([ln.nxt])

    def admit(self, s) -> bool:
        mlx_memory.other_work_ran()
        _relieve(self.engine, (s.ids,))
        return lane_ops.admit_lane(self, s)

    def _watch_queue(self, engine) -> None:
        with engine.cv:
            self.queued = [list(q.ids) for q in engine.q][:self.K]
        if engine.pc_on:
            engine.prefix.wanted = self._wanted

    def room(self, q) -> bool:
        """under engine.cv: a lane is free and the queue head may join"""
        return self.lanes.room(q)                                                            # (nobody joins a K=1 wave)

    def _fail(self, lanes, exc, what: str):
        """one forward failed: its lanes end (an OOM ends every lane and frees the retained memory); the server goes on"""
        self.engine.log(f"mlx batch: {what} failed:\n" + traceback.format_exc())
        oom = is_oom(exc)
        diag = {"error": self._reslimit_diag(lanes)} if is_reslimit(exc) else {}
        targets = [ln for ln in (self.lanes.values() if oom and what == "decode" else lanes) if ln in self.lanes]
        self.lanes.fail(
            "memory" if oom else "error",
            lanes=targets,
            on_lane=lambda ln, r: self._leave(ln, r, {**self.engine._err(ln.s, exc)[1], **diag}),
            on_error=lambda _ln, exc2: self.engine.log(f"mlx batch: leaving lane failed: {exc_summary(exc2, 200)}"),
        )
        if oom or is_reslimit(exc):                          # the Metal buffer limit: held snapshots and the cache are the buffers to give back
            if what != "decode":                             # a prompt pass, alone or mixed: its states are half written
                for ln in lanes:
                    _fresh_state(ln.st)
            self.engine._free_retained()

    def _reslimit_diag(self, lanes) -> str:
        """the one line a Metal resource limit is reported with (log, request error)"""
        rt, g = get_runtime("mlx"), lambda f: f"{f() / 2 ** 30:.2f}"
        kv = sum(len(ln.fed) for ln in self.lanes.values())
        return (f"Metal buffer resource limit exceeded (active={g(rt.active_bytes)} GiB, cache={g(rt.cache_bytes)} GiB, lanes={len(self.lanes)}, "
                f"step_lanes={len(lanes)}, live_kv_toks={kv}, pc_snapshots={len(self.engine.prefix.entries)})")

    def _reslimit_recover(self, dec: list, exc, retried: bool):
        """a decode step hit the Metal buffer limit: log, free the allocator cache, then the lanes to run again: the same (first time), without the
        largest lane (parked out of the rounds for a while: the others finish and free buffers), or None (one lane left, already retried, or a state
        that already took rows of the failed pass: run again it would read them twice and go on with wrong tokens; it fails)"""
        self.engine.log(f"mlx batch: decode: {self._reslimit_diag(dec)}: {exc_summary(exc, 120)}")
        with contextlib.suppress(Exception):
            get_runtime("mlx").empty_cache()
        if any(ln.st.n != len(ln.fed) for ln in dec):
            return None
        if not retried:
            return dec
        if len(dec) < 2:
            return None
        big = max(dec, key=lambda ln: len(ln.fed))
        self._defer = [big, 64]
        self.engine.log(f"mlx batch: parked the largest lane ({len(big.fed)} toks) for up to 64 rounds")
        return [ln for ln in dec if ln is not big]

    # ------------------------------------------------------------------ tick hooks (engine.tick.Tick)
    @staticmethod
    def _clock_now() -> float:
        return _clock()

    def _tok(self, ln, row):
        if isinstance(row, int):                             # a mixed step's greedy lane: its argmax token already
            return row
        return int((ln.pk or self.engine.pick)(row))

    def _last_row_decodes(self, ln) -> bool:
        """a greedy lane whose drafter reads no taps of that row, with no snapshot due after it: fed like a sampled token, its argmax is the first of the reply
        (a sampled lane draws its first token from its own stream: the prompt forward keeps it)"""
        n = len(ln.s.ids)
        if self.lone or ln.off < 1 or ln.pk is not None or images_ahead(ln.s, n - 1) or (self.spec and ln.spec) or n in self._cut_points(ln):
            return False
        ln.off = n
        self._slice_marks(ln, None, True)
        ln.nxt = int(ln.s.ids[-1])
        bump_stats(self.engine.stats, prompt_rows_decoded=1)
        return True

    def _gate_facts(self) -> dict:
        return dict(pc_on=self.engine.pc_on, grain=pf_chunk(self.engine))

    def _flush_pipe(self) -> None:
        """a prefill forward is about to run between two decode rounds: evaluate the decode step in flight first (its tokens stay in self._pipe and are
        emitted, in order, by the next _decode_rows) so the prefill never overlaps / reorders it"""
        pipe = self._pipe
        if pipe is not None:
            self.mx.eval(pipe[1])

    def _batch_prefill(self, pres, dec) -> bool:
        """CROSS-LANE BATCHED PREFILL (Tick._batch_prefill hook): when two or more greedy lanes read their prompts, ONE forward reads rows of each (bp_plan_ragged: up to each lane's own stop,
        no padding: lane states advance exactly like a lone prefill), so the expert / weight read of a MoE forward is paid once for all of them instead
        of once per lane (DS4.1 Mac: 0.65 s fixed per prompt). Same admission rules as _prefill_lanes (leaders of a shared prefix first, decoders keep
        their share of the wall); returns False to leave the tick to the one-lane path.
        Short and long are judged by the rows left AFTER each lane restored its cached prefix (an agent's continuation is a few rows of a long
        prompt). The short prompts share the pass; one long prompt (a compaction, a fresh paste) rides along with one piece, so it neither turns
        the pass off for the others nor waits behind every later short one; that pass is charged to the decoders' share."""
        _relieve(self.engine)
        if BATCH_PREFILL in OFF_VALUES:
            return False
        if len(pres) < 2 or any(images_ahead(ln.s, ln.pos) or ln.pos >= len(ln.s.ids) for ln in pres):
            return False
        if dec and self._mix_ok(pres, dec):                  # decoders wait for a pure prefill forward: the mixed step (Tick) reads these prompts next to them
            return False
        if BATCH_PREFILL == "auto" and not self._bp_auto(pres[0]):
            return False
        pres = self._gate_prefills(pres, dec)
        if len(pres) < 2:
            return False
        self._watch_queue(self.engine)
        for ln in pres:
            self._prefill_begin(ln)
        bp_max = BP_PF_MAX if BP_MAX == 512 else BP_MAX
        long = [ln for ln in pres if prompt_left(ln) > bp_max]
        if long:
            short = [ln for ln in pres if prompt_left(ln) <= bp_max]
            if not short:
                return False                                 # long prompts only: one reads big pieces alone
            pres = [*short, long[0]]
        left, room = [], []
        for ln in pres:
            left.append(prompt_left(ln))
            room.append(self._prefill_end(ln, 0) - ln.pos)
        if min(left) <= 0 or min(room) <= 0:
            return False
        rows, ending = bp_plan_ragged(left, room, self._piece(), [half_rows(ln) for ln in pres])    # a lane may pass the CED tail: the ragged pass cuts its decoder half, as when it reads alone
        if long and self._pf_gate is not None:
            self._pf_gate.ran()
        if self._run_packed([], [(ln, ln.s.ids[ln.pos:ln.pos + r], i in ending) for i, (ln, r) in enumerate(zip(pres, rows))]):
            bump_stats(self.engine.stats, bp_passes=1, bp_rows=sum(rows), bp_lanes=len(pres))
        return True

    # ------------------------------------------------------------------ mixed step hooks (engine.tick.Tick._tick_mixed): decode rows + prompt slices in ONE batch_prefill forward
    def _mix_flag(self) -> int:
        """rows of a mixed step in this wave: KYOJIN_MLX_MIX_ROWS when >= 0 (0 = off), else by the graph; a lone wave has none"""
        if self.lone:
            return 0
        n = int(_flags.value("mlx_mix_rows") or -1)
        if n >= 0:
            return n
        if not self._mix_auto() or any(prompt_left(ln) > BP_MAX for ln in self.lanes.values() if ln.s is not None and ln.nxt is None):
            return 0
        return MIX_AUTO_ROWS

    def _mix_auto(self) -> bool:
        """auto policy of mixed steps: a graph whose every state is a history of positions (attention KV, indexer pool, n-gram tokens).
        A recurrent or convolution state keeps the alternating ticks"""
        a = self._mix_a
        if a is None:
            ln = next(iter(self.lanes.values()), None)
            if ln is None:
                return False
            try:
                held = [n.block for n in ln.st.ex.g.nodes if n.state]
                a = bool(held) and all(b.startswith(MIX_STATES) for b in held)
            except Exception:                                # noqa: BLE001  (a stepper without a graph: alternating ticks)
                a = False
            self._mix_a = a
        return a

    def _mix_ok(self, pres: list, dec: list) -> bool:
        """a mixed step runs: _mix_flag > 0 (never a lone wave), no image row left to read, and every lane's stepper taps alike (one forward reads one tap layout)"""
        if self.BD is None or self._mix_flag() <= 0 or not hasattr(self.BD, "batch_prefill"):  # duck: a stubbed batch runtime (CPU tests) has no batch_prefill
            return False
        lanes = [*dec, *pres]
        if any(images_ahead(ln.s, ln.off) for ln in pres):
            return False                                     # image rows are placed by the lane's own forward
        return len({bool(ln.st.aux) for ln in lanes}) == 1

    def _mix_waits(self) -> bool:
        """a prompt waits for a mixed step: no decode step is launched ahead (it would already hold the rows the mixed step feeds)"""
        return any(ln.s is not None and ln.nxt is None for ln in self.lanes.values()) and self._mix_flag() > 0

    def _prompt_behind_step(self) -> bool:
        """mixed steps on: a prompt waits one tick behind the decode step already launched (its tokens are read first; _mix_waits launches no other),
        then shares the decoders' forward. Without the wait a pipelining wave always has a step in flight and every late prompt is read alone"""
        return self._pipe is not None and self._mix_waits()

    def _mix_budget(self) -> int:
        n = self._mix_flag()
        if n <= 0 or self._pipe is not None:    # a decode step in flight: its tokens are read first
            return 0
        lanes = [ln for ln in self.lanes.values() if ln.s is not None]
        pres = [ln for ln in lanes if ln.nxt is None]
        dec = [ln for ln in lanes if ln.nxt is not None]
        if not self._mix_ok(pres, dec):
            return 0
        for ln in pres:                                      # prefix restore + snapshot points of each prompt before it is packed (the lone path's _prefill_begin)
            self._prefill_begin(ln)
        if any(ln.pos >= len(ln.s.ids) for ln in pres):      # a whole-prompt hit: the lone path ends it
            return 0
        return n

    def _lane_taps(self, ln):
        t = ln.mt
        ln.mt = None
        return t

    def _bp_auto(self, ln) -> bool:
        """auto policy: ragged batched prefill shares the weight read across prefilling lanes: DSA-MLA and MoE graphs, and graphs whose every state is
        attention KV (a recurrent or convolution state on a dense graph keeps one pass per lane)"""
        a = self._bp_a
        if a is None:
            try:
                nodes = ln.st.ex.g.nodes
                held = [n.block for n in nodes if n.state]
                a = any(n.block in ("attn_mla_dsa", "moe_experts", "moe_latent", "moe_decode") for n in nodes) \
                    or bool(held) and all(b.startswith("attn_") for b in held)
            except Exception:                                # noqa: BLE001  (a stepper without a graph: no batched prefill)
                a = False
            self._bp_a = a
        return a

    def _prefill_lanes(self, pres: list, dec: list) -> list:
        self._pf_hits(pres)
        chosen = super()._prefill_lanes(pres, dec)
        if chosen and not self.lone:
            self._watch_queue(self.engine)
        return chosen

    def _pf_hits(self, pres: list) -> None:
        """the prefix hit each prefilling lane will restore at its first chunk (_prefill_begin), looked up once per request so the
        shortest-remaining-first order (engine.scheduler.order_prefills) sees a cached continuation as the short prompt it is"""
        engine = self.engine
        if not engine.pc_on or len(pres) < 2:
            return
        ns = self.ME._pc_ns()
        for ln in pres:
            if ln.pf_hit_s is ln.s:
                continue
            ln.pf_hit_s, ln.pf_hit = ln.s, 0
            try:
                ln.pf_hit = engine._peek_snap(ln, ln.s.ids, ns)
            except Exception:                                # noqa: BLE001  (a hint only: no hit = the whole prompt)
                pass

    def _wanted(self, key) -> bool:
        """True when any active prefilling lane or queued request still needs snapshot `key`."""
        return wanted_prefix_key(key, self.lanes.values(), self.queued, digest_fn=prefix_digests)

    def _prefill_begin(self, ln):
        if self.lone:
            return                                           # its prefix was taken at admission
        engine, s = self.engine, ln.s
        ln.leads = []
        ns = self.ME._pc_ns()
        if engine.pc_on:
            s.cached += engine._lane_catch_up(ln, s.ids, ns, self.spec)
        if s.vl and ln.st.ex is not None:
            set_lane_vision(ln.st.ex, s, ln.pos)                  # a snapshot may have carried it past its images
        # snapshots only at points another request can restore (want_points): with fixed-capacity KV buffers a snapshot costs a whole lane
        # of RAM, so one at every pf_chunk grid point evicts the shared ones (Q27/Q35 4u turn 2: cached=0)
        if engine.pc_on and ln.fed_ns == ns:
            n = len(s.ids)
            ln.leads = want_points(s.ids, ln.pos, pf_chunk(engine), self._C(), waiting_heads(self.lanes.values(), self.queued, but=ln),
                                   cuts=s.cuts, forks=s.forks)
            row = disk_row(n, s.cuts or ()) if engine.disk is not None else 0
            tail = getattr(ln.st, "half_tail", 0)                 # points another prompt goes on from with no more rows than that: read whole
            heads = waiting_heads(self.lanes.values(), self.queued, but=ln) if tail else ()
            ln.whole = {row, *(s.cuts or ()), *(s.forks or ()), *(p for o, held in heads if (p := PrefixPolicy.wait_point(o, held, s.ids, ln.pos, pf_chunk(engine))) and len(o) - p <= tail)}
            if row > ln.pos and row not in ln.leads:
                ln.leads = sorted([*ln.leads, row])
            if n % self._C() == 0:                            # a prompt end on the grid; any other one: the leave snapshot supersedes it
                ln.leads.append(n)

    def _C(self) -> int:
        return max(1, int(self.engine.chunk_override or 1))

    def _piece(self) -> int:
        """the rows of a prompt pass of this wave: the long layout's long piece only while nobody writes beside the read (a writer waits for the whole
        pass), else half of it; less where the machine's memory has no room for it (mlx_memory.piece_rows)"""
        C = self._C()
        return mlx_memory.piece_rows(LONG_CHUNK // 2 if C >= LONG_CHUNK and getattr(self._pf_gate, "has_dec", False) else C)

    def _prefill_end(self, ln, budget: int) -> int:
        if self.lone:
            return len(ln.s.ids)                              # alone: the whole prompt in one tick (_feed_prompt cuts its pieces)
        cuts = self._slot_cuts(ln, ln.pos, None)
        if self.coop_full and not self._pf_gate.has_dec:              # nobody decodes: read up to the next snapshot point in one piece (bounded by C)
            return chunk_end(ln.pos, len(ln.s.ids), (mlx_memory.piece_rows(self._C()),), cuts, least=half_rows(ln))
        return chunk_end(ln.pos, len(ln.s.ids), (min(pf_chunk(self.engine), self._piece()), self._C()), cuts, least=half_rows(ln))

    def _compose(self, dec: list) -> list:
        _relieve(self.engine)
        dec = [ln for ln in dec if ln.handover is None]    # a promoted K=1 lane decodes in its batch wave
        d = self._defer
        if d is not None:
            rest = [ln for ln in dec if ln is not d[0]]
            d[1] -= 1
            if rest and d[1] > 0 and d[0] in self.lanes.values():
                return rest                                # the parked lane waits while others decode
            self._defer = None
        return dec

    def _tight_ram(self) -> bool:
        """True when active memory already consumes >= 70% of Metal's working-set budget (e.g. ~200 GB model on 256 GB Mac):
        batch spec is capped then (engine/lanes.spec_lane_cap_ok, KYOJIN_SPEC_RAM_CAP) to keep K*(1+depth) verify transients + drafter KV blowing past macOS wired-memory limits."""
        v = self._tight_ram_v
        if v is None:
            v = False
            try:
                rt = get_runtime("mlx")
                info = rt.device_info()
                bud = int(info.get("max_recommended_working_set_size") or 0)
                act = int(rt.active_bytes())
                v = bud > 0 and act >= int(0.70 * bud)
            except Exception:                                # noqa: BLE001
                v = False
            self._tight_ram_v = v
        return v

    def _push_tok(self, ln, t) -> bool:
        """hand token t of ln to its client; True when the request ended (stop / length / cancelled)"""
        r = self._push(ln.s, t)
        if r is not None:
            self._leave(ln, r)
            return True
        return False

    def _on_taps(self, i, kept, n0):                         # a lane's kept taps: its tap tail, then its drafter
        ln = self.lane_ver.lanes[i]
        if ln.spec:
            ln.tt = tap_tail_add(ln.tt, kept, n0, self.win)
        if ln.dr is not None and ln.dr.needs_taps:
            ln.dr.feed(kept)

    def _lane_replay(self, ln, toks):
        _, tr = self.BD.batch_verify([ln.st], [toks])
        return tr[0] if tr is not None else None

    def detach(self) -> list:
        """the requests of the lanes still in flight, each once, taken off their lanes (the lanes go back to the pool, unfinished: the caller
        ends them, close() with 'error' / 'memory', the engine's stop with 'shutdown')"""
        pipe = self._pipe
        if pipe is not None:
            get_runtime("mlx").materialize(pipe[1])
            self._pipe = None
        return self.lanes.detach()

    def close(self):
        """the wave ends: a lane still in flight (only on an unexpected exit) ends 'error': nobody is left hanging; batch lanes keep no KV
        between waves (K=1 keeps engine.st live state for prefix continuation)"""
        engine = self.engine
        for s in self.detach():
            engine._finish(s, "error")
        if engine.prefix.wanted == self._wanted:
            engine.prefix.wanted = None
        if self.mx is None:
            return
        for ln in self.idle:
            _fresh_state(ln.st)
        get_runtime("mlx").empty_cache()

    def release(self):
        """after a failed step ended its requests: a lone wave's snapshots go, a batch wave frees its states"""
        if self.lone:
            self.engine._clear_snaps()
        else:
            self.close()


def start(engine, first, adopt=None, K: int | None = None):
    """a Wave with `first` as its lane 0 (on the engine thread, `first` already taken off the queue); None when `first` did not get a lane
    (admit ended it). K=1 starts a lone-lane wave over engine.st (no extra lane stepper, preserves prefix continuation, pipelining, lone_arm,
    vision); K>=2 (default engine.batch_slots) starts a batch wave. adopt = (tok, pick): `first` was served in a K=1 wave up to its token `tok`
    (engine.st holds everything before it, `tok` is handed over, not yet fed): it becomes batch lane 0 (promotion)."""
    from kyojin_core.server import mlx_engine as ME

    K = max(1, int(engine.batch_slots)) if K is None else int(K)
    if K == 1:
        if adopt is not None:
            raise RuntimeError("mlx_batch.start: adopt needs >= 2 slots")
        w = Wave(engine, 1, [], lone=True)
        if w.admit(first):
            return w
        w.close()                                            # admit ended `first` itself ('error' / 'memory')
        return None
    if K < 2:
        raise RuntimeError("mlx_batch.start: a wave needs >= 2 slots")
    idle = engine._lane_pool
    if idle is None:
        idle = engine._lane_pool = []
    w = Wave(engine, K, idle)
    adopted = w.adopt(first, adopt) if adopt is not None else None

    # Preserve the live K=1 state as a snapshot (within RAM budget) and reset engine.st so K batch lanes don't coexist with an extra live lane.
    if adopted is None and engine.pc_on and engine.fed and engine.fed_ns == ME._pc_ns() and engine.st is not None:
        try:
            engine._save_snap(engine.fed, engine.st.snapshot(), engine.tap_tail, engine.fed_ns)
        except Exception:                                    # noqa: BLE001
            pass
    if engine.st is not None and engine.empty is not None:
        try:
            engine._reset()
        except Exception:                                    # noqa: BLE001
            pass

    if adopted is not None:
        w.join(adopted, adopt[0])
    elif not w.admit(first):                                 # admit ended `first` itself ('error' / 'memory')
        w.close()
        return None
    return w


def serve_batch(engine, first, adopt=None) -> None:
    """`first` (and the queue's eligible requests while lanes are free) as one wave to its end, on the calling thread (warm-up, tests: the
    server admits through MlxEngine._admit_one and ticks through its serve loop): the engine's steps until no lane is in flight"""
    if int(engine.batch_slots) < 2:
        if adopt is not None:
            raise RuntimeError("serve_batch: adopt needs >= 2 slots")
        engine._start_wave(first, K=1)
        engine._drain()
        return
    engine._start_wave(first, adopt)
    engine._drain()
