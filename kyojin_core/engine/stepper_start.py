# SPDX-License-Identifier: MIT
"""Start-up and life of an engine that drives one Stepper per lane: its state, the load, the context / slot plan fed with the backend's readings
(engine/startup), the lane warm-up, the re-trace after a flag change.

The backend class gives: runtime_key, rt, memory (free_unified_bytes, cache_limit_bytes, system_memory_budget, lane_kv_bytes, _ram_bytes), meta
(plan constants, probe helpers, /health records), flags, greedy_pick, _has_device(), _read_memory(active_fail), _memory_budget(), _active_bytes(), _snap_parts(snap), _join_rows(rows),
_prefix_ns(), _wave_mod(), _batch_ops(), _stepper_builder(model_type) -> (factory, chunk_of)."""
from __future__ import annotations

import contextlib
import os
import time
import traceback

from kyojin_core.engine import startup, warmup
from kyojin_core.engine import warm as WU
from kyojin_core.engine.kv_budget import CHUNK_ROW_BYTES
from kyojin_core.engine.kv_disk import open_kv_disk
from kyojin_core.engine.stepper_prefix import StateEntries
from kyojin_core.graph.mrope import section
from kyojin_core.weights.ids.traits import serving


def _state_maps(st):
    """the state maps of a stepper: its graph's and those its drafter holds (a block head's window states, a head with an executor of its own)"""
    yield st.ex.state
    dr = getattr(st, "drafter", None)
    for holder, name in ((getattr(dr, "state", None), "states"), (getattr(dr, "ex", None), "state")):
        if isinstance(states := getattr(holder, name, None), dict):
            yield states


def _widen_stepper(st, rows: int) -> None:
    """every growable fixed state of `st` and of its drafter may hold `rows` rows, and so may the states of every stepper `st.rebuild` makes"""
    for states in _state_maps(st):
        for v in states.values():
            if getattr(v, "maxcap", None) is not None:
                v.maxcap = max(int(v.maxcap), int(rows))
    make = st.rebuild
    if make is None or getattr(make, "rows", 0) >= rows:
        return

    def widened():
        new = make()
        _widen_stepper(new, rows)
        return new

    widened.rows = rows
    st.rebuild = widened


class StepperStartMixin:
    # defaults of what is set once loaded / planned / first used (read directly: every engine has them)
    drafter = None
    spec_depth = 0
    spec_depth_fixed = 0
    spec_depth_load = None        # (depth, fixed depth) bound and warmed at load; None before
    batch_unsafe = False          # from_pack: the model id's batch_env flag set to 0 keeps its lanes serial
    _lane_pool = None             # pooled idle batch lanes (warm_batch / the wave's pool)
    _ceiling_room = None          # (bytes for the states, bytes per token) of the after-load plan: what a ceiling is sized from
    _be_prior = None              # spec/arm.engine_prior: the BreakEvenPrior kept across this engine's requests
    _budget = _lane_need = _pf_transient = _pf_explicit_piece = None   # _plan_after_load: lanes + snapshots budget, one sequence, prefill peak
    _pf_static = False
    _graph_states = None          # the graph's state specs (set at load)
    _probe_cfg = None             # warmup.vocab_cfg of the loaded graph: the memory probes draw their token ids from it

    @classmethod
    def from_pack(cls, meta, ctx: int, reserve: int = 256, chunk: int | None = None, slots: int | None = None, **kw):
        """meta: what load_meta returns. The stepper builder is the backend's (by the id's stepper mechanism, else generic).
        The state capacity is ctx + reserve, built once."""
        factory, chunk_of = cls._stepper_builder(meta.model_type)
        for note in cls.meta.kv_format_notes(cfg=meta.cfg):      # KV-format knobs this engine would silently drop: said at load, listed on /health
            kw.get("log", print)(f"{cls.runtime_key} engine: WARNING {note}")
        chunk = int(chunk or chunk_of(ctx))
        cap = ctx + max(int(reserve), chunk)
        eng = cls(factory(meta.path, meta.cfg, cap, chunk, log=kw.get("log", print)), ctx, chunk=chunk, slots=slots, cfg=meta.cfg, state_cap=cap, **kw)
        eng.open_disk(meta.path, meta.model_type)
        # a model id may name an env flag that, set to 0, keeps its lanes serial (weights/ids/traits.SERVING batch_env)
        flag = serving(meta.model_type).get("batch_env")
        eng.batch_unsafe = bool(flag) and os.environ.get(flag, "1") == "0"
        return eng

    def open_disk(self, pack, model_type=None):
        """the disk KV tier (engine/kv_disk.from_env): on by default (V1 Mac parity), KYOJIN_KV_DISK=DIR (--kv-disk) moves it, KYOJIN_KV_DISK_OFF=1
        (--no-kv-disk) turns it off. The namespace holds the pack identity, the chunk, the KV format and CED env, the runtime version"""
        old, self.disk_args = self.disk, (pack, model_type)
        self.disk_ns = self._prefix_ns()                               # the CED signature the tier's files are read / written under
        # mrope: image KV of an mrope pack written at 1-D positions is never replayed
        ns = ((self.runtime_key, pack, self.chunk_override), dict(model_type=model_type, ced=self.disk_ns, cap=self._state_cap,
                                                                 mrope="rope_pos" if section(getattr(self, "_cfg", None)) else None))   # cap: a snapshot restores into the live state AS IT IS (fixed KV / idx-key rows of ITS capacity): one made at another ctx read out of bounds (Metal page fault at 1M)
        open_kv_disk(self, *ns, on=self.pc_on)
        if old is not None:
            old.close()

    def _snap_bytes(self, snap) -> int:
        """total bytes of the unique arrays a Stepper snapshot holds"""
        return sum(self._snap_parts(snap).values()) if snap is not None else 0

    def _init_stepper(self, make_stepper, ctx: int, log=print, warm_ids=None, pick=None, chunk: int | None = None,
                      slots: int | None = 1, cfg: dict | None = None, state_cap: int | None = None, ctx_auto: bool = False):
        self.make_stepper, self.ctx, self.log = make_stepper, int(ctx), log
        self.ctx_auto = bool(ctx_auto)        # the context came from default_ctx (no -c): the after-load check may lower it (_plan_after_load)
        self.ctx_plan = None                  # /health 'ctx_plan': what bounds the context and how many sequences of it fit
        self.pick = pick or self.greedy_pick
        self.warm_ids = list(warm_ids or ())
        self.chunk_override = chunk
        self._req_slots = None if slots is None else max(1, int(slots))
        self.batch_slots = 1                  # resolved after load by _configure_batch_and_pc (RAM-safe cap)
        self.batch_pf_full = False            # batch lanes may read a prompt piece up to the full chunk while nobody decodes (RAM-checked)
        self._batch_act = ()                  # snapshot tuple of active batch lanes for thread-safe status()
        self._cfg = cfg
        self._state_cap = int(state_cap) if state_cap is not None else int(ctx) + int(chunk or 256)
        self._init_admission()
        self.mem = {}
        self.st = None
        self.empty = None                     # snapshot of the empty state (reset = restore it)
        self._init_prefix(StateEntries(self._snap_parts))
        self.tap_tail = None                  # (pos0, mx.array [<=window, F]) last committed prompt/decode taps for head drafters
        self.drafter = None
        self._batch_be = {}                   # break-even gate per lane count K (mlx_batch_helpers.batch_be)
        self.spec_depth = 0
        from kyojin_core.spec.policy import CostModel
        self.spec_cost = CostModel()          # spec/policy: measured verify / draft ms of this engine's drafter (kept across requests: the hardware's)
        self.spec_cost_source = None          # KYOJIN_SPEC_POLICY_FROZEN: where the frozen table came from
        self.n_snaps = max(8, max(1, int(self._req_slots or 1)) * 2)
        self._snap_budget_bytes = None        # None = count-bounded only (fake tests); int >= 0 = unified-RAM byte cap for retained snapshots
        self._measured_state_bytes = 0        # live bytes of one warmed Stepper state (measured after warmup, before _reset)
        self.disk_args = None                 # (pack, model_type): the tier reopens under a new namespace when /admin/flags changes a flag
        self.disk_ns = None                   # the prefill namespace (_pc_ns) the disk tier was opened under
        self.disk_pending = None              # (ids, snapshot, tap_tail) to checkpoint once the current request has its reply
        self.ablation = None                  # --ablation spec path (server/ablation.install_mlx): armed on every (re)built stepper by _arm_ablation
        self.ablation_report = None

    def _apply_spec_depth(self):
        """KYOJIN_SPEC_DEPTH (live, <= the load depth; unset = the load depth) -> the engine's round depth, before the re-warm"""
        base, base_fixed = self.spec_depth_load or (self.spec_depth, self.spec_depth_fixed)
        if not base:
            return
        v = self.flags.value("spec_depth")
        n = min(base, max(1, int(v))) if v and v.strip().lstrip("-").isdigit() else base
        self.spec_depth = n
        self.spec_depth_fixed = min(base_fixed, n) if base_fixed else 0

    def _status_extra(self) -> dict:
        out = {"decoder": f"{self.runtime_key}-stepper", "state_tokens": len(self.fed), "pc_snapshots": len(self.prefix.entries),
               "pc_snapshot_bytes": int(self.prefix.bytes), "pc_max_snapshots": self.n_snaps, "pc_budget_bytes": self._snap_budget_bytes,
               "pc_ns": self._prefix_ns(), "prefill_chunk": self.chunk_override,
               "mem_pressure_reliefs": 0, "mem_pressure_snaps_evicted": 0,      # self.stats overrides them once they count
               "drafter": type(self.drafter).__name__ if self.drafter is not None else None}
        out.update(self.meta.CACHE_INFO)
        out.update(self.meta.KV_INFO)
        out.update(self.mem)
        from kyojin_core.spec.sampler import COUNTS
        out["sampler_mx_draws"], out["sampler_mx_host"] = COUNTS["draws"], COUNTS["host"]     # device sampler: draws / host fallbacks
        return out

    def _probe_skip(self) -> str | None:
        return self.meta.probe_skip_reason(int(self.rt.active_bytes()), self.memory._ram_bytes())

    def _measure_prefill_transient(self, rows: int) -> int | None:
        """Peak unified memory above the loaded state of one prefill piece of `rows` rows on a throwaway state (None when it cannot run)."""
        return warmup.measure_prefill_transient(
            self.rt,
            self.st,
            self._probe_cfg or self._cfg,
            rows,
            probe_piece_cap=self.meta.PROBE_PIECE_CAP,
            probe_ids_fn=self.meta.probe_ids,
            measure_peaks_fn=self.meta._measure_prefill_peaks,
            probe_need_fn=self.meta.probe_need,
            log_fn=self.log,
        )

    def _probe_memory(self, piece: int, slots) -> tuple | None:
        """six prompt pieces of `piece` rows on a throwaway state -> (growth, transient_fixed, transient_per_key) or None."""
        return warmup.probe_memory(
            self.rt,
            self.st,
            self._probe_cfg or self._cfg,
            piece,
            slots,
            probe_skip_fn=self._probe_skip,
            probe_piece_fn=self.meta.probe_piece,
            probe_budget_s_fn=lambda: self.meta.PROBE_BUDGET_S,
            probe_clock_cls=self.meta.ProbeClock,
            probe_budget_exc_cls=self.meta.ProbeBudgetExceeded,
            probe_ids_fn=self.meta.probe_ids,
            log_fn=self.log,
        )

    def _verify_copy_bytes(self) -> int:
        """bytes a speculative verify step copies per sequence: the arrays of fixed (in-place updated) states that their kind's snapshot still
        references. 0 without speculation."""
        if not (int(self.spec_depth or 0) > 0 or self.drafter is not None):
            return 0
        return warmup.verify_copy_bytes(self.rt, self.st)

    def _state_room(self) -> int:
        """bytes the plans may always give the sequence states, where the backend says so (memory.state_room_bytes); else 0"""
        room = getattr(self.memory, "state_room_bytes", None)
        return 0 if room is None else int(room())

    def _plan_after_load(self) -> None:
        """engine/ctx_plan.after_load with the resident weights and one allocated sequence state: the memory still free bounds a full prompt of the
        states that grow while it is read (slope measured on a throwaway state, only for a planned context) and the number of sequences that fit.
        A planned context that does not fit is lowered (one log line); an explicit -c is kept and flagged. Result on /health as 'ctx_plan'."""
        if not self._has_device() or self.st.rebuild is None:
            return
        from kyojin_core.engine import ctx_plan as CP
        MB = self._wave_mod()
        cost = CP.state_cost(self._graph_states or {}, self._cfg or {}, self.meta.current_kv_format())
        modeled = CP.dsa_growth(self._graph_states, self._cfg or {}) if cost.growing else None
        grown = startup.measure_growth(self.ctx, self.ctx_auto, cost.growing, modeled, self.chunk_override, self.meta.BIG_CHUNK,
                                       probe=self._probe_memory, probe_rows=self.meta.probe_piece,
                                       peak=self._measure_prefill_transient, peak_rows=lambda: MB.pf_chunk(self))
        self._pf_explicit_piece = grown.explicit_piece
        from kyojin_core.weights.rowtable import release_probe_row_caches, row_cache_budget_bytes
        release_probe_row_caches()                                      # the probes above read the tables: free that floor-sized cache before reading free RAM
        active, free, cache = self._read_memory()
        row_cache = int(row_cache_budget_bytes())                      # fixed app-level hot-row cache budget (one resident copy, no OS page cache)
        budget = self._memory_budget() if active is not None else None
        copy = self._verify_copy_bytes()                                # a verify step's copy of the buffers a snapshot still references
        old = self.ctx
        rows = int(self.chunk_override or self.meta.BIG_CHUNK)
        if (bound := getattr(self.memory, "plan_piece", None)) is not None:    # a backend whose passes are cut to the room they find: the plan counts the shortest
            piece, grown.t_fixed = bound(rows, grown.t_fixed)
            if piece != rows:
                rows = self._pf_explicit_piece = piece
        P = startup.plan_context(old, grown, planned=self.ctx_auto, free=free, cache=cache, active=active, budget=budget,
                                 piece_bytes=rows * CHUNK_ROW_BYTES, margin=self.meta.CTX_MARGIN_BYTES,
                                 row_cache=row_cache, copy=copy, state_bytes=int(self._measured_state_bytes or 0), least_room=self._state_room())
        slope, t_key, room = grown.slope, grown.t_key, P.room
        self._ceiling_room = (room, None if slope is None else slope + t_key)   # measured here, read after the warm-up (_raise_ctx)
        if P.ctx < old:
            self.log(f"{self.runtime_key} engine: context lowered {old} -> {P.ctx}: a full prompt needs {((slope or 0) + t_key) * old / 2 ** 30:.1f} GiB "
                     f"(state growth + prefill transient), {(room or 0) / 2 ** 30:.1f} GiB free after the weights, cache, prefill piece, "
                     f"margin and snapshot pool")
            self.ctx = P.ctx
        self._budget = budget
        self.kv_room_bytes, self.kv_per_token_bytes = room or 0, (slope or 0.0) + cost.per_token
        self._lane_need, self._pf_transient, self._pf_static = P.lane_need, P.pf_transient, P.pf_static
        if (note := getattr(self.memory, "note_piece_cost", None)) is not None:     # a backend that bounds its cache per prompt piece
            note(0 if P.pf_static else P.pf_transient, self._pf_explicit_piece or self.chunk_override or self.meta.BIG_CHUNK)
        g = lambda v: None if v is None else round(v / 2 ** 30, 2)
        self.ctx_plan = {"ctx": self.ctx, "users": P.users, "limit": P.limit, "kv_format": self.meta.current_kv_format(), "room_gb": g(room),
                         "lane_gb": g(P.lane), "growing_slots": len(cost.growing), "growth_kib_per_token": None if slope is None else round(slope / 1024, 2), "growth": grown.basis, "budget_gb": g(budget),
                         "transient_gb": g(self._pf_transient), "transient_kib_per_token": round(t_key / 1024, 2), "transient": grown.t_basis,
                         "snap_pool_gb": g(P.pool), "verify_copy_gb": g(copy), "row_cache_gb": g(row_cache), "modeled_kib_per_token": round(cost.per_token / 1024, 2), "auto": self.ctx_auto,
                         "kv_reason": CP.KV_PICK.get("kv_reason")}
        self.log(f"ctx plan after load: {self.ctx_plan}")

    def _configure_batch_and_pc(self) -> None:
        """RAM-safe batch slot count and snapshot cache budget after load / warmup (or retrace): engine/startup.plan_batch on this device's bytes"""
        MB = self._wave_mod()
        can_batch = self.st is not None and self.st.rebuild is not None and self.st.ex is not None and not self.batch_unsafe
        measured = self.st is not None and self.st.ex is not None and self._has_device()   # host-RAM sizing only for a graph-backed stepper (a device library merely imported must not make a fake one read the host's free memory)
        state_bytes = int(self._measured_state_bytes) if measured else 0
        if measured and state_bytes <= 0:
            state_bytes = self._snap_bytes(self.empty)
        active = free = cache = None
        if measured:
            active, free, cache = self._read_memory(0)
        lbytes = self.memory.lane_kv_bytes(self._cfg, self._state_cap, state_bytes, states=self._graph_states)
        need = int(self._lane_need or 0)                 # one sequence at the planned context, growing states included
        if need > int(lbytes or 0):
            lbytes = need
        pf_rows = MB.pf_chunk(self)
        if (bound := getattr(self.memory, "plan_piece", None)) is not None:
            pf_rows = bound(pf_rows, None)[0]
        P = startup.plan_batch(lane_room=self._state_room(), mode=MB.mode(), can_batch=can_batch, req=self._req_slots, measured=measured, free=free, active=active,
                               cache=cache, ram=self.memory._ram_bytes(), lane_bytes=lbytes, state_bytes=state_bytes, budget=self._budget,
                               pf_rows=pf_rows, full_rows=self.chunk_override or 1, pf_plan=self._pf_transient,
                               pf_static=self._pf_static, explicit_piece=self._pf_explicit_piece, measure=self._measure_prefill_transient,
                               log=lambda s: self.log(f"{self.runtime_key} engine: " + s),
                               max_cap=getattr(self.memory, "BATCH_MAX_CAP", startup.CAP_DEFAULT))
        self.batch_slots, self.batch_pf_full, self.n_snaps, self._snap_budget_bytes = P.slots, P.pf_full, P.n_snaps, P.snap_budget
        # planned from a memory reading, with lbytes covering a full context per lane: the live-token cap never goes under those lanes
        self.kv_planned_tokens = P.slots * int(self.ctx) if need and free is not None and P.slots > 1 else 0

    def _load(self):
        self.st = self._arm_ablation(self.make_stepper())
        ex = self.st.ex
        g = getattr(ex, "g", None) or getattr(getattr(ex, "p", None), "graph", None)  # duck: the executor is a graph Executor or a pipeline wrapper (.p.graph)
        self._graph_states = dict(g.states or {}) if g is not None else {}
        self._probe_cfg = warmup.vocab_cfg(g, self._cfg)
        if g is not None:
            self.meta.kv_info_graph(g, log=self.log)                        # TQ coverage of the real graph's kv states (/health kv_tq_states)
        ec = self.st.engine_chunk            # the stepper factory asks for its prompt piece size (CED layout: its own prompt piece size)
        prev_chunk = self.chunk_override
        if ec:
            self.chunk_override = int(ec)
        if self.chunk_override is None:
            self.chunk_override = int(self.st.chunk)
        if self.chunk_override != prev_chunk and self.disk_args is not None:
            self.open_disk(*self.disk_args)                    # the post-load chunk probe may shrink the chunk: the disk tier namespaces it by chunk
        self.drafter = self.st.drafter
        self.spec_depth = int(self.st.spec_depth or 0)
        self.spec_depth_fixed = int(self.st.spec_depth_fixed or 0)      # depth of the rounds no controller drives (0 = spec_depth)
        self.spec_depth_load = (self.spec_depth, self.spec_depth_fixed)                # the depths bound (and warmed) at load: KYOJIN_SPEC_DEPTH may only go down from here
        self.empty = self.st.snapshot()

    def warm_batch(self):
        """the first K-lane decode round of a server builds / compiles the batched step (DS4.1 4u: ~11 s before the
        first token of every user, a second burst took 1.6 s). Run it here instead, on the lanes that stay pooled for the wave: each lane
        reads a short prompt, then the rounds a burst opens with run (warm.lane_plan). The others and a long first lane are pieces for the
        idle time after the port opens (engine/warm_idle)."""
        if self.batch_slots < 2 or not self.warm_ids:
            return
        MB = self._wave_mod()
        t0 = time.time()
        spec, k = MB.batch_spec_on(self), min(self.batch_slots, 8)
        first, rest = WU.lane_plan(k, MB.batch_spec_depth(self) if spec else 0)
        long_ids = WU.long_prompt(self.warm_ids, self.ctx)
        why = self.meta.probe_skip_reason(self._active_bytes(), self.memory._ram_bytes()) if (long_ids and self._has_device()) else None
        if why:
            self.log(f"{self.runtime_key} engine: batch warm-up long prompt skipped ({why})")
        elif long_ids:
            rest.append((k, WU.LONG))
        for _ in self._lane_pieces(first, k, spec, long_ids):
            pass
        self.log(f"{self.runtime_key} engine batch warm-up K={k} spec={spec} {time.time() - t0:.1f}s")
        if rest:
            self._after_port("lanes", lambda: self._lane_pieces(rest, k, spec, long_ids))

    def _lane_pieces(self, todo: list, k: int, spec: bool, long_ids):
        """the pieces of `todo` (warm.lane_rounds) on k pooled lanes, which go back to the pool empty at the end or when a request arrives"""
        MB, BD = self._wave_mod(), self._batch_ops()
        pool = self._lane_pool
        if pool is None:
            pool = self._lane_pool = []
        lanes = []
        try:
            while pool and len(lanes) < k:
                ln = pool.pop()
                if ln.spec == spec:
                    lanes.append(ln)
            while len(lanes) < k:
                lanes.append(MB._Lane(MB._new_lane_stepper(self, spec), spec))
            for ln in lanes:
                MB._fresh_state(ln.st)
            yield from WU.lane_rounds([ln.st for ln in lanes], WU.cycle(self.warm_ids, 16), todo, long_ids, pick=self.pick, step=BD.batch_step,
                                      verify=BD.batch_verify, traces=lambda: BD.STAT["traces"], fresh=MB._fresh_state, plain=MB._lane_plain,
                                      spec=MB._lane_spec,
                                      draft=(lambda *a: WU.lane_draft(*a, join=self._join_rows)) if spec else None)
        finally:
            for ln in lanes:
                with contextlib.suppress(Exception):
                    ln.fresh()
                pool.append(ln)

    def _warmup_body(self):
        self.warm_sequence()                       # engine/warm.StepperWarmMixin

    def _arm_ablation(self, st):
        """--ablation hook: the refusal-direction projection on the stepper's graph executor (ablit.load_patches), set BEFORE the first trace
        so the compiled programs include it. Raises when the spec does not fit, or the stepper has no graph executor: a load error, never a silent no-op"""
        if not self.ablation:
            return st
        from kyojin_core import ablit
        ex = st.ex
        if ex is None or not hasattr(ex, "patch") or not hasattr(ex, "g"):  # duck: only a graph Executor can carry the ablation patches
            raise ValueError(f"--ablation: this model's MLX stepper ({type(st).__name__}) has no graph executor to hook")
        patches, rep = ablit.load_patches(self.ablation, ex.g)
        if not patches:
            raise ValueError(f"--ablation {self.ablation}: the spec hooks no site of this graph (all weights 0?)")
        ex.patch = {**ex.patch, **patches}
        self.ablation_report = rep
        self.log(f"[kyojin] ablation armed on MLX: {rep}")
        return st

    def _warm(self):
        self.warmup()
        self._freeze_spec_cost()

    def _after_warm(self):
        """the state is warm: its bytes, then the context / slot plan over them, then the batched step on the lanes that stay pooled"""
        self._size_state()
        self._plan_after_load()
        self._configure_batch_and_pc()
        try:
            self.warm_batch()
        except Exception:                                              # noqa: BLE001
            self.log("engine batch warm-up failed:\n" + traceback.format_exc())
        self._raise_ctx(*(self._ceiling_room or (None, None)), self.batch_slots)
        self._mem()                                                    # /health has the memory figures before the first request

    def _after_reopen(self):                                           # the context planned at start-up stays; the slots are planned again
        if self.ctx > self.plan_ctx and (why := self._fixed_state()) is not None:   # the new flags fixed a state's size: no ceiling
            self.log(f"{self.runtime_key} engine: context back to {self.plan_ctx} per conversation: {why}")
            self.ctx, self._plan_ctx = self.plan_ctx, 0
        self._size_state()
        self._configure_batch_and_pc()

    def _fixed_state(self, rows: int = 0) -> str | None:
        """why a state of this stepper cannot hold `rows` positions (0: the served ctx), or None. A conversation grows past the planning
        context only on states that grow: append stores, constant ones, and fixed buffers with a `maxcap` to widen"""
        from kyojin_core.engine.ctx_plan import CONST_KINDS
        rows = int(rows or self.ctx)
        for name, v in (getattr(self.st.ex, "state", None) or {}).items():
            kind = str((self._graph_states.get(name) or {}).get("kind"))
            if v is None or kind in CONST_KINDS:
                continue
            if kind == "swa_pool":                                     # its position tables are sized once: a later position would be clipped
                return f"state {name} ({kind}) has fixed position tables"
            if getattr(v, "maxcap", None) is not None:
                if getattr(v, "window", 0) and not v.slides and rows > v.window_cap:
                    return f"state {name} ({kind}) would start sliding its window"
                continue
            if getattr(v, "fixed", False):
                return f"state {name} ({kind}, {type(v).__name__}) has a fixed size"
        return None

    def _grow_to(self, n: int) -> str | None:
        """widen the fixed buffers that have a `maxcap` (they still grow with the live rows, so a short conversation holds what it did), in
        the stepper, the pooled lanes and every stepper rebuilt from them"""
        rows = n + self._state_cap - self.ctx                          # the same reserve past the context as the stores were built with
        if not self._graph_states or getattr(self.st, "ex", None) is None:
            return "this stepper has no graph states to check"
        if (why := self._fixed_state(rows)) is not None:
            return why
        for st in (self.st, *(ln.st for ln in self._lane_pool or ())):
            _widen_stepper(st, rows)
        self.ctx = n
        return None

    def _size_state(self):
        self._measured_state_bytes = self._measure_state_bytes()
        self._reset()

    def _reopen(self):
        """a flag changed: a new Stepper over the same weights (its programs re-trace under the new flags), an empty state, the snapshots and the pooled batch
        lanes dropped, the disk tier under its new namespace"""
        self._apply_spec_depth()
        if self.idle_warm is not None:
            self.idle_warm.clear()                                     # pieces for the stepper and the lanes that go away
        if self.disk_args is not None:
            self.open_disk(*self.disk_args)
        rb = self.st.rebuild if self.st is not None else None
        if rb is None:
            return False
        self.st = self._arm_ablation(rb())                             # a failed arm keeps the old (armed) stepper: never served unablated
        self.empty = self.st.snapshot()
        self._clear_snaps()
        self._drop_work()

    def _drop_work(self) -> None:
        """the pooled batch lanes, their states emptied first (a lane still referenced elsewhere holds no KV), and the checkpoint waiting for the disk"""
        self.disk_pending = None
        for ln in self._lane_pool or ():
            with contextlib.suppress(Exception):
                self._wave_mod()._fresh_state(ln.st)
        if self._lane_pool:
            self._lane_pool.clear()

    def _measure_state_bytes(self) -> int:
        """live bytes of one warmed stepper state; 0 when it cannot be measured (the engine thread must never die on a sizing probe)"""
        try:
            return self._snap_bytes(self.st.snapshot()) if self._has_device() else 0
        except Exception:                                              # noqa: BLE001
            return 0

    def _mem(self):
        self.mem = warmup.mem_snapshot(self.rt) or self.mem
