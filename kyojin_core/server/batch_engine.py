# SPDX-License-Identifier: MIT
"""The torch serving engine of the graph server (every --slots value): BatchGraphEngine, up to `slots` requests decoding together, one batched pass per step.

Requests join and leave the batch between steps (SessionPool.decode_batch: row i = request i at its own position, weights read once per step). Per tick:
  1. cancelled requests leave (their session is closed: KV freed);
  2. WRITE WHILE READING: when requests are decoding and another one is joining, ONE forward = every decode row + a slice of the joiner's prompt under a row budget
     (default 512 rows per step; pool.step_mixed: weights read once for both). Nobody to protect, or no mixed budget: one PREFILL_CHUNK then a decode step;
  3. otherwise one decode step for every request that has its first token (decode_round when only one, decode_batch otherwise; the CUDA-graph batch where the backend allows it).
Per request: greedy = argmax of its row, sampled = make_pick(sampling) on its row (own seeded generator), its own stop ids / max_new / cancel, its own stats.
A request that arrives while the engine is idle runs on the single-session path (GraphSpec with the pack's own head when it has one: speculative; at
--slots 1 every request runs there, FIFO). If another request arrives while it runs, it HANDS OFF after the current verify round and finishes in the batch from the same
session (its KV and recurrent state are in place); with N > 1 there is no drafting (the batched pass is plain T = 1 rows). Spec per request in the batch is phase 2.
PREFIX REUSE (agentic turns): a finished request keeps its session and the tokens it holds (KYOJIN_PC_KEEP sessions, default 2, 0 = off); a request whose prompt shares >= KYOJIN_PC_MIN
(256) leading tokens with a kept one rewinds that session to the common prefix (pool.reuse_prefix: AppendKV slots move their row counter; a recurrent / ring slot cannot rewind ->
the session is reset, cached 0; continuing exactly at the end of the kept tokens works for every kind) and prefills only the rest, on the plain decode path (no draft), cached_tokens reported.
The Qwen GDN state needs a prompt-end snapshot to rewind (phase 2). A device error ends the active requests (memory / error) and frees their sessions, never the server.
--slots 1: one slot = the single-session pool (max_sessions 1), one request at a time on the speculative path."""
from __future__ import annotations

import copy
import gc
import math
import os
import time
import traceback
import types

from kyojin_core._env import env_int
from kyojin_core.backends import caps as _caps
from kyojin_core.backends import torch_sampler
from kyojin_core.engine import kv_budget, lane_ops, pick
from kyojin_core.engine.host_park import HostPark
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.graph.arena import enabled as _arena_enabled, lanes_owe
from kyojin_core.kv import window_rows
from .engine import Engine
from kyojin_core.engine import warm as WU
from kyojin_core.engine.warmup import mem_snapshot
from kyojin_core.engine.lanes import LaneSet, bump_stat, bump_stats, decode_round, exc_summary, prompt_left, shared_class_hook, spec_lane_cap_ok, tokens_left
from kyojin_core.engine.prefix_cache import Candidate, PrefixCache, PrefixPolicy
from kyojin_core.engine.prompt_read import RowCost, metered
from kyojin_core.engine import sched
from kyojin_core.engine.tick import CRAWL_ROWS, MIN_SLICE
from kyojin_core.engine import scheduler as _sched_mod
from kyojin_core.spec.policy import batch_gates
from kyojin_core.engine.lanes import is_oom
from kyojin_core.backends.lane_store_torch import TorchLaneStore as _TorchLaneStore, _slot_can_draft
from . import batch_vram as _vram
from .batch_slots import BatchSlotsMixin, _fresh_dr, _usable_hit
from .batch_vram import session_drafter as _session_drafter
from .graph_engine import _alloc_bytes, _free_gb, make_pick   # noqa: F401  (make_pick: the lane store reads it here)
from kyojin_core.engine.startup import CtxOver, warm_fit
from kyojin_core.spec.sampler import may_draft, target_probs
from kyojin_core.vision.base import Encode, Encoded, prepare_spans, uncached
from kyojin_core.ext.mlx import flags as _flags


def _ex_state(sess):
    """the executor state dict of a pool session entry (None: no session / no executor yet)"""
    ex = sess.get("ex")
    return ex.state if ex is not None else None


def _gspec_dr(sess):
    """the draft head the session's decoder drives (None: no decoder yet, or a plain one)"""
    gs = sess.get("gspec")
    return gs.dr if gs is not None else None


ARENA_RETRY_S, ARENA_RETRY_MAX_S = 30.0, 600.0    # wait before a transient arena refusal is asked again, doubled per refusal

class _NoPush:
    """the drafter run_batch pushes to for a slot that left in the round (its head is not told the round's tokens)"""
    @staticmethod
    def push(toks):
        pass


_NO_PUSH = _NoPush()

PREFILL_CHUNK = 2048


def _fixed_rows(backend=None) -> int:
    """the build's fixed rows per mixed step and per prefill tick (caps.prefill_rows: 2048 on ROCm, where each step streams every MoE expert
    weight once, so 256-row slices left joiners waiting ~23 steps: FN 8u TTFT 19 s -> 8 s at 2048); 0 = the defaults / free-VRAM rules.
    The profile is the backend's declared device kind, else its device."""
    try:
        if backend is None:
            return _caps.of("").prefill_rows
        dk = backend.device_kind
        return _caps.of(dk if dk is not None else backend.dev).prefill_rows
    except Exception:                                                # noqa: BLE001  (no torch)
        return 0


def mix_budget(backend=None) -> int:
    """rows of a mixed step (decode rows + prefill slice) before one was timed, and the fewest after (scheduler.LongReadGate.rows): 512, a fixed-rows build
    (caps.prefill_rows) those"""
    return _fixed_rows(backend) or 512


def prefill_budget(backend=None, measured: bool = False) -> int:
    """max total prefill rows per tick when no request is decoding yet (bounds GTT/activation memory and packs concurrent joiners into one forward pass).
    Honors KYOJIN_PREFILL_BUDGET and `backend.prefill_chunk` when set; defaults to 2048 on discrete CUDA (amortizes EXL3 reconstruct) and ROCM_BUDGET on ROCm APU."""
    raw = os.environ.get("KYOJIN_PREFILL_BUDGET")
    if raw:
        try:
            v = int(raw)
            if v > 0:
                from kyojin_core.spec.graph_spec import profile_chunk_cap
                return profile_chunk_cap(v)
        except ValueError: pass
    be_ch = backend.prefill_chunk if backend is not None else None
    if be_ch and int(be_ch) > 0:
        return min(PREFILL_CHUNK, int(be_ch))
    if _fixed_rows(backend):
        from kyojin_core.spec.graph_spec import solo_prefill_rows
        return solo_prefill_rows(backend) or PREFILL_CHUNK      # lone prefill only: mix_budget keeps the fixed rows (engine.chunk.solo_chunk)
    try:                                                             # <= 28 GiB cards with < 4.5 GiB free: the solo prefill chunk stays at 1024. A guess:
        #                                                              `measured` = the caller caps the rows by the bytes a row of its passes took (_vram_rows)
        if not measured and _rt().accel() and _rt().mem_info()[1] / 2 ** 30 <= 28.0 and _caps.alloc_free_bytes() / 2 ** 30 < 4.5:
            return 1024
    except Exception:                                                  # noqa: BLE001
        pass
    return PREFILL_CHUNK



def batch_draft_for(drs):
    """the batched draft class of a round's drafters: their own `batch_draft` (spec/batch_spec.LoopBatchDraft),
    else the fused BatchMTPDraft of the Qwen / GLM heads"""
    cls = shared_class_hook(drs, "batch_draft")
    if cls is not None:
        return cls
    from kyojin_core.spec.heads.mtp_gqa import BatchMTPDraft
    return BatchMTPDraft



def arena_draft_refusal(drs, dev) -> tuple:
    """(drafts over a HeadArena, why the slot arena has no draft graph for these drafters or None, the target's plain steps stay on the arena)"""
    from kyojin_core.spec.batch_spec import LoopBatchDraft
    from kyojin_core.spec.heads.mtp_gqa import BatchMTPDraft
    cls = batch_draft_for(drs)
    d0_appends = getattr(drs[0], "KV_APPENDS", False)                  # an Executor's KV (layer-graph head): not arena rows
    mtp = cls is BatchMTPDraft and not d0_appends                      # drafts over KV rows of the arena (HeadArena); a LoopBatchDraft reads each drafter's own context
    if not mtp and not issubclass(cls, LoopBatchDraft):                # store, no session-bound state of the target: any subset drafts as it is
        return mtp, "drafter without an arena draft graph", False
    if mtp and (m0 := getattr(drs[0], "m", None)) is not None:
        if len(getattr(m0, "_slot", (None,))) != 1:
            return mtp, f"MTP head ({getattr(m0, 'kind', '?')}) has indexer state (no head arena)", True
        if m0.kv_packed(dev):
            return mtp, "head KV is the packed store (served ctx above HEAD_KV_FP16_MAX)", True
        if _caps.on_accel(dev):                                        # before any capture: the arena's eager loop must never be recorded
            from kyojin_core.backends.draft_attn import slot_arena_refusal
            if why := slot_arena_refusal(m0.nh, m0.nkv, m0.hd):
                return mtp, why, True
    return mtp, None, False


BS_STABLE_TICKS = 4   # decode ticks a changed batched-verify set must hold before its runner is rebuilt: an admit wave / drain (8 -> 7 -> 2)
                      # re-captured the verify + draft graphs at every step for a set that lived 1-3 ticks (glm 8u strix: 0.5-3.4 s ticks)


LOST_ROUNDS = 2048   # plain batch rounds before a batch width that lost to plain rounds may try batched spec again

def _rt():
    return get_runtime("torch")                                        # BatchGraphEngine serves the torch backends (CUDA / ROCm)


def batch_spec_cost(records: dict) -> dict:
    """/v1/stats view of the AdaptGate records {width: record}. t_ahead_ms: the plain price of rounds nothing slowed; probe_price_ms / probe_rounds:
    the plain price the width's last probe was compared with, and its priced drafted rounds; probe_net_rounds: their net time against plain rounds, in
    plain rounds (positive = lost); retry_clarity: the share of RETRY_S a lost width waits. steady_rounds / capture_rounds: the width's drafted
    rounds, apart from the captures and warming rounds; last_spec_ms / last_plain_ms: the last steady round of each kind"""
    def ms(v):
        return None if v is None else round(v * 1e3, 2)
    return {str(n): {"t_spec_ms": ms(a["t_spec"]), "t_plain_ms": ms(a["t_plain"]), "t_ahead_ms": ms(a.get("t_ahead")),
                     "probe_price_ms": ms(a.get("probe_price")), "probe_rounds": a.get("probe_rounds", 0),
                     "probe_net_rounds": round(a.get("probe_net", 0.0), 2), "retry_clarity": round(a.get("clarity", 1.0), 3),
                     "steady_rounds": a.get("steady_rounds", 0), "capture_rounds": a.get("capture_rounds", 0),
                     "last_spec_ms": ms(a.get("spec_s")), "last_plain_ms": ms(a.get("plain_s")),
                     "tok_per_slot": round(a["rate"], 2), "cool": a["cool"],
                     "probes": a.get("probes", 0), "expired": a.get("expired", 0)} for n, a in sorted(records.items())}


def pick_rows(dec, rows):
    """the next token of every decoding slot from its logits row: greedy = argmax, sampled = its own seeded draw, all on the device, then
    ONE host read for the N slots."""
    return pick.pick_rows([sl.pick for sl in dec], rows, target_probs, torch_sampler)


class _Slot:
    __slots__ = ("sid", "s", "off", "pick", "nxt", "keep", "marked", "dr", "hb", "draft_n", "draft_acc", "spec_rounds", "coal", "coal_marked", "leads", "resume", "encoded")

    def __init__(self, sid, s, pick, keep=False, marked=False, dr=None):
        self.sid, self.s, self.off, self.pick, self.nxt, self.keep, self.marked, self.dr = sid, s, 0, pick, None, keep, marked, dr
        self.hb = 0                                                 # head frame base of this lane's drafter: row 0 = prompt row hb (> 0 after a cold head resume)
        self.draft_n = self.draft_acc = self.spec_rounds = 0
        self.coal, self.coal_marked = 0, False                      # shared-prefix coalescing point (a waiting follower clones the snapshot marked there)
        self.leads = []                                             # lead cuts still ahead in this prefill (mark_plan minus the prompt end), ascending
        self.resume = []                                            # resume marks still wanted (sched.resume_points), ascending: not split points
        self.encoded = set()                                        # image plans whose rows this lane was given: not stepped through the tower again


ADMIT_HORIZON_MIN, ADMIT_HORIZON_DEFAULT, ADMIT_HORIZON_MAX = 512, 4096, 8192
SMALL_SLICE_PASSES = 32                                            # mixed passes read in MIN_SLICE rows after one did not fit even once retried



OOM_AGAIN = 3                                                       # out-of-memory steps in a row that keep every reply (_lane_preempt)
OOM_EXTRA, OOM_EXTRA_MAX = 768 << 20, 2304 << 20   # device bytes more kept free at admission after each _lane_preempt, and at most

class BatchGraphEngine(_sched_mod.PrefillCuts, _sched_mod.EngineLifecycleMixin, BatchSlotsMixin, Engine):
    runtime_key = "torch"
    _mark_cost = (0, {})                                           # (bytes one mark copies beside window rows, window_rows.ring_bytes): batch_vram.session_marks
    _kv_win = (0.0, 0)                                             # (bytes per row, window) of the window layers on live rows
    _kv_per = _dr_kv_per = _row_bytes = _step_base = 0.0           # VRAM admission measures (_vram_admits / _vram_end)
    _spec_idle = False                                             # the verify graphs held have served no round since a plain one
    _kv_fixed = 0
    _pc_reach = False                                              # state_iface.tap_reach once read (None = any number of rows)
    _small_slices = 0                                              # mixed passes left in MIN_SLICE rows (_forward_mixed)
    _pc_snap_need = _pc_taps = None                                # prefix-reuse facts, decided once from the first session holding content
    _dead_gen = 1                                                  # bumped whenever a session/graph is dropped; gates _admit_flush against per-tick GC spin
    _reclaimed_gen = 0
    _rf_said = False                                               # the one "spec prefix reuse refused" line went out
    lane_store_cls = _TorchLaneStore                               # the pool state behind the lane operations (engine/lane_ops.py)
    vision_capable = True                                          # image prompts: eager per-session prefill of their image rows, text rows + decode batched

    def __init__(self, pool, ctx: int | None = None, slots: int = 8, log=print, reserve_ahead: int | None = None, warm_ids=None):
        self.pool, self.log = pool, log
        self.park = HostPark(log)
        self.headroom = _vram.Headroom(getattr(pool, "dev", None) or "cuda", self._bump)
        from kyojin_core.spec.graph_spec import spec_enabled
        self.spec_at_load = spec_enabled()                             # off at load: no MTP graph taps were added, spec cannot come back live
        self.ctx = int(ctx or pool.max_ctx)
        self.reserve_ahead = int(reserve_ahead if reserve_ahead is not None else 2048)
        self.warm_ids = list(warm_ids or ())
        self.sid = pool.open()
        self._init_admission()
        self.stats["spec_reread"] = 0                               # /v1/stats shows the re-read count even before it fires (0 = never paid)
        self.stats["drafter_dropped_taps"] = 0                      # drafters dropped for a slice without every row's taps (engine/tick)
        self.nslots = max(1, int(slots))
        pool.planned_lanes, pool.head_owes, pool.launched = self.nslots, self._head_owes, self._room_beside
        from kyojin_core.spec.graph_spec import set_served_slots
        set_served_slots(self.nslots)                                  # the tight-VRAM prefill chunk gates keep headroom per extra slot
        sched._KEEP_DEFAULT[0] = max(2, self.nslots)
        self._lanes_set = LaneSet(cap=self.nslots, on_sync=self._lanes_changed)
        self._pf_gate = _sched_mod.PrefillShareGate()                 # the decoders' wall share when a tick alternates prefill and decode
        self._long_gate = _sched_mod.LongReadGate()                   # ... and when long prompts are read in packed passes
        self.prefix = PrefixCache(None, 0, 0)                       # its resident tier = the finished sessions kept for prefix reuse (`kept`)
        self._bs = self._bs_no_fit = self._bs_built = None         # cached stepped BatchSpec runner for current sids / sids that did not fit / sids it was built for
        self._bs_wait = (None, 0)                                  # (sids waited on, ticks waited) before a batch-spec rebuild
        self._bs_adapt: dict[int, dict] = {}                        # per-N adaptive cost model (greedy batches)
        self._bs_adapt_sampled: dict[int, dict] = {}                # per-N adaptive cost model (sampled batches; shares warm-up gaps with greedy)
        self._bs_len: dict = {}                                     # (N, kmax) -> spec.policy.BatchLength
        self._plain_rt: dict[int, list] = {}                         # per-N plain batch round time seen on the regular plain path: [n, ema] (seeds t_plain)
        self._bs_gates = batch_gates(adapt_args=(self._bs_adapt,))   # batched-round SpecPolicy per rule (spec.policy)
        self._bs_gates["adapt_sampled"] = type(self._bs_gates["adapt"])(self._bs_adapt_sampled, gaps=self._bs_gates["adapt"].gaps)
        self.batch_spec_off_why = None                              # last reason a slot decoded plain because batched spec cannot run (_spec_off)

    def _adapt(self, dec=None):
        """Batched AdaptGate for `dec`: greedy and sampled batches track verdicts independently while sharing warm-up gaps."""
        g = self._bs_gates
        if dec is not None and "adapt_sampled" in g and any(sl.pick is not None for sl in dec):
            return g["adapt_sampled"]
        return g["adapt"]

    wants_stages = False

    def _note_spec(self, st):
        """a lone spec request's controller stats (SpecController.stats): the last one as /v1/stats spec_policy, the counts summed in timing"""
        pol = (st or {}).get("policy")
        if not pol:
            return
        self.spec_policy_last = pol
        bump_stats(self.stats, **{"n_spec_" + k: int(pol.get(k) or 0) for k in ("head_rounds", "plain_rounds", "off_rounds", "probes", "catch_n", "catch_rows")})
        self.stats["t_spec_catch_s"] += float(pol.get("catch_ms") or 0.0) / 1e3
        cum = self.__dict__.setdefault("spec_pos_cum", {})                # per drafter mode: acceptance by draft position
        for mode, rows in (pol.get("pos_reached") or {}).items():
            for key, src in (("reached", rows), ("accepted", (pol.get("pos_accepted") or {}).get(mode) or [])):
                dst = cum.setdefault(mode, {}).setdefault(key, [0] * len(src))
                dst.extend([0] * (len(src) - len(dst)))
                for j, v in enumerate(src):
                    dst[j] += int(v)

    thread_name = "kyojin-graph-engine"
    live_flags = frozenset({"KYOJIN_SPEC"})                           # /admin/flags: re-applied by on_flags_changed (the decoders are rebuilt)

    def decoder(self):
        return self.pool.decoder(self.sid)

    def warmup(self):
        if self.ceiling is not None:                                   # the ceiling to come: packed page tables are sized for it, before any capture
            from kyojin_core.engine import ctx_plan as CP
            self.pool.page_ctx = min(CP.CEILING_CTX, int(self.ceiling[2]))
        super().warmup()

    def _warmup_body(self):
        try:                                                           # seed ROCm dense-GEMM cache before the first dense GEMM loads it once
            from kyojin_core.ext import dense_tune
            dense_tune.seed_if_rocm()
        except Exception:                                              # noqa: BLE001
            pass
        t0 = time.time()
        gs = self.decoder()
        if gs.reserve_floor is not None and int(gs.reserve_floor or 0) < self.plan_ctx:
            gs.reserve_floor = self.plan_ctx                           # sized for the planned ctx once, now: the start-up fit sees it, no recapture later
        if gs.drafts:                                      # captured at the KV cap a short request reserves (no recapture in the first request)
            gs.warmup(self.warm_ids, extra=self.reserve_ahead)
        if gs.drafts:                                 # KYOJIN_SPEC_POLICY_FROZEN: calibrate + freeze the controller's cost table now
            ft = gs.freeze_cost(self.warm_ids)
            if ft is not None:
                self.log(f"spec policy cost table frozen ({gs.spec_cost_source or '?'}, plain-step units): {ft}")
        self._warm_reply()
        self.log(f"graph engine warm-up: {type(gs).__name__} {time.time() - t0:.1f}s")
        self._see_decoder(gs)
        try:                                                           # ROCm exl3: pay the dense-GEMM tuner here, not as a 40-100 s stall inside a request
            from kyojin_core.ext import dense_tune
            mc = env_int("KYOJIN_PREFILL_CHUNK", 2048)
            if gs.drafts:                          # the engine's real long-prompt chunk (glm 4096): its GEMM class is primed here, not tuned inside the first request
                mc = max(mc, int(gs._prefill_chunk(1 << 15)))
            keys, secs = dense_tune.prime(30.0, max_class=min(max(mc, 256), 8192), log=self.log)
            if keys:
                self.log(f"dense GEMM prime: {keys} keys {secs:.1f}s")
        except Exception as e:  # noqa: BLE001
            self.log(f"dense GEMM prime skipped: {e}")
        self._warm_long()                                    # after the tuner prime: the full-size chunk runs against primed GEMM keys, so the first real long prompt finds them cached

    def _warm_reply(self) -> None:
        """a few tokens of a reply on the warm prompt, so the path a request takes has run once. Its drafted passes are cold: their times are no
        price, and the table of pass prices stays as the warm-up timed it (the first sample of a row count rescales every row count no round has
        measured yet, so a cold one prices them all too high until a round runs each of them)"""
        table = self.pool.__dict__.get("_pass_cost")                   # one for every session's decoder (SessionPool.decoder)
        was = None if table is None else copy.deepcopy(vars(table))
        try:
            self.pool.stream(self.sid, self.warm_ids, 8)
        finally:
            if was is not None:
                vars(table).clear()
                vars(table).update(was)

    def _say_paths(self) -> None:
        """One slot: the pack's own draft head is bound with the session's decoder, which a server without a warm-up only made at its first
        request. Make it now: the fast path report and the status line then say what requests will run, not "draft head: none bound"."""
        sess = self.pool.sess.get(self.sid)
        if self.nslots == 1 and self.pool.spec_head is None and sess is not None and sess.get("gspec") is None:
            try:
                self.decoder()
            except Exception as exc:                                   # noqa: BLE001  (the first request binds it, or reports why not)
                self.log(f"[kyojin] draft head not bound at load: {type(exc).__name__}: {exc}")
        super()._say_paths()

    def _after_warm(self) -> None:
        self._warm_wave()
        self.rate2u.clear()                                          # warm-up rounds are no measure
        if self.ceiling is not None:
            import gc
            gc.collect()
            if _rt().accel():
                _rt().synchronize()
            room, grow = self._plan_inputs(startup=True) or (None, None)
            if room is not None:                                     # a full re-read at the ceiling must clear admission's margin, not only the start-up reserve
                from .fit import reserve_bytes
                room -= max(0, kv_budget.admit_margin(self._unified(), 0, 0) - reserve_bytes())
            self._raise_ctx(room, grow, self.nslots, head_per_token=self._head_per_token())

    def _head_per_token(self) -> float:
        """bytes a token takes in the draft head's own KV (0: none): a conversation grows it beside the target's"""
        drs = [_session_drafter(s) for s in self.pool.sess.values()]
        return max((float(f()) for d in drs if (f := getattr(d, "kv_bytes_per_token", None)) is not None), default=0.0)

    def _lone_drafts(self) -> bool:
        sl = next(iter(self.act.values()), None)
        if sl is not None and not may_draft(sl.pick):
            return False
        gs = (self.pool.sess.get(self.sid if sl is None else sl.sid) or {}).get("gspec")
        return (sl is not None and sl.dr is not None) or bool(gs is not None and gs.drafts)

    def _forget_costs(self) -> None:
        self.rate2u.clear()
        self._plain_rt.clear()
        self._bs_adapt.clear()
        self.__dict__.setdefault("_bs_adapt_sampled", {}).clear()
        self._bs_len.clear()
        self._bs_built = self._bs_no_fit = None
        self._bs_wait = (None, 0)
        old = self.__dict__.get("_bs_gates")
        self._bs_gates = batch_gates(adapt_args=(self._bs_adapt,))
        if old:                                                      # what following drafters cost a plain round is the machine's, not a first run's
            self._bs_gates["adapt"].gaps = old["adapt"].gaps
        self._bs_gates["adapt_sampled"] = type(self._bs_gates["adapt"])(self._bs_adapt_sampled, gaps=self._bs_gates["adapt"].gaps)

    def _warm_gap(self, k: int) -> None:
        gate = self._bs_gates["adapt"]
        if not gate.enabled() or not self._batch_spec_ready():
            return
        gate.calibrating, t0 = True, time.time()
        try:
            for n in range(k, 1, -1):                                   # widest first: a slow start-up measures the widths that cost the most
                hs = [self.submit(ids, max_new=new) for new, ids in WU.gap_plan(self.warm_ids, n, self.ctx)]
                while self.q or self._busy():
                    self._guarded_step()
                    if time.time() - t0 > WU.BURST_S:
                        for h in hs:
                            h.cancelled.set()
                if time.time() - t0 > WU.BURST_S:
                    break
        finally:
            gate.calibrating = False
        why = "" if gate.gaps else {None: " (no plain round ran)", False: " (never launched ahead: a followed round costs what a free one does)",
                                    True: " (launched ahead, but the measure failed)"}[gate.ran_ahead]
        self.log(f"{self.thread_name}: followed plain rounds cost more, by lanes (ms): {dict((n, round(1e3 * g, 2)) for n, g in sorted(gate.gaps.items()))}{why}, {time.time() - t0:.1f}s")

    def _long_plan(self) -> tuple:                                     # two full prefill pieces + a tail, next to the rows a request reserves ahead
        gs = self.decoder()
        piece = int(gs._prefill_chunk(1 << 15)) if gs.drafts else 2048
        return self.ctx - int(self.reserve_ahead or 0), 2 * piece + 64

    def _read_long(self, long_ids) -> None:
        """the long warm prompt, its forwards measured: the prefill memory plan sizes a pass by what this pack took here (graph_spec.prefill_big_chunk)"""
        rt = _rt()
        if not rt.accel():
            self.pool.stream(self.sid, long_ids, 1)
            return
        with metered(RowCost(rt)) as cost:
            self.pool.stream(self.sid, long_ids, 1)
        if cost.row_bytes and cost.reach >= getattr(self.pool.be, "prefill_row_cost", (0, 0))[1]:     # a re-warm on a shorter prompt keeps the longer measure
            self.pool.be.prefill_row_cost = cost.row_bytes, cost.reach
            self.log(f"prompt row cost: {cost.row_bytes / 2 ** 20:.3f} MiB, from a {cost.rows}-row pass, used up to {cost.reach} rows of context")

    def _pc_needs_snapshot(self) -> bool:
        """does prefix reuse on this engine need marked snapshots (recurrent / hybrid / ring state)? Decided once from the first session holding
        content (state_iface.prefix_rewinds_anywhere); True until then: the safe side, a pure-KV pool only pays one extra small prefill split"""
        v = self._pc_snap_need
        if v is not None:
            return v
        from kyojin_core.spec.state_iface import prefix_rewinds_anywhere
        try:
            for sess in list(self.pool.sess.values()):
                r = prefix_rewinds_anywhere(sess["ex"].state)
                if r is not None:
                    self._pc_snap_need = not r
                    return self._pc_snap_need
        except Exception:                                              # noqa: BLE001  (a state the probe cannot read: keep the safe default)
            pass
        return True

    def _batch_spec_ready(self) -> bool:
        return self.pool.spec_head is not None and self.pool._batch_spec_ok()

    def _mark_dead(self) -> None:
        self._dead_gen += 1

    def _clear_batch_graphs(self) -> None:
        if self.pool.__dict__.get("_bg") is not None or "_mg" in self.pool.__dict__:
            self._mark_dead()
        self.pool._bg = None
        self.pool.__dict__.pop("_mg", None)

    def _drop_idle_solo(self) -> None:
        """out of device memory: the single session no request runs on gives its KV back. Giving up the kept sessions frees only its marks (_evict), and
        admission closes it only above its margin; its conversation, when it was kept, is in host RAM by now"""
        if self.cur is None and self.sid not in self.act:
            self._reset_session()

    @staticmethod
    def _drop_marker(s) -> str:
        """where the lane set of the last graph drop is noted, one per caller: a queued request (s) and a hard-cut prompt pass (None). Sharing one,
        each overwrote the other's: with more clients than slots and cut passes the graphs were dropped again and again"""
        return "_spec_drop_key" if s is not None else "_pass_drop_key"

    def _droppable_spec_graphs(self, s) -> bool:
        """True when droppable speculative graphs (`_bs` or `_abk` — never plain arena `pool._ag`, never while `_flying`) exist and have not
        already been dropped for this caller (_drop_marker) under the current active set."""
        if self._flying is not None:
            return False
        if not self._spec_idle and self.__dict__.get(self._drop_marker(s)) == (id(s), tuple(sorted(self.act))):
            return False                                               # (graphs idle since a plain round cost nothing to drop: no limit)
        return (self._bs is not None
                or any(k["vg"] or k["bd"] for k in self.__dict__.get("_abk", {}).values()))

    def _drop_spec_for_admit(self, s) -> None:
        """Drop captured speculative graphs (`_bs`, `_abk`) without touching plain arena graphs (`pool._ag`) or disarming active decoding lanes,
        gated once per `(queued head, active set)` to prevent per-tick capture/drop thrash. s: the queued request; None = a hard-cut prompt pass"""
        setattr(self, self._drop_marker(s), (id(s), tuple(sorted(self.act))))
        if self._spec_idle:
            self._spec_drop()                                          # the lanes decode plain: their verify records go too
        if self._bs is not None:
            sids = self._bs["sids"]
            if not self._bs.get("arena"):
                self.pool.arena_plain_off = False                     # as _drop_bs: no per-set graph owns the pool any more
            self._bs = None
            self._bs_no_fit = None
            for sid in sids:
                if sid not in self.act:                                # never disarm active decoding lanes on an admission check
                    self._disarm(sid)
        for k in self.__dict__.get("_abk", {}).values():
            k["vg"].clear()
            k["bd"] = None
        self._mark_dead()
        self._reclaim_dead()

    def _free_spec_graphs(self) -> None:
        """the speculative set's verify and draft graphs and its records, and the pool head's captured passes, give their memory back; a later round
        captures them again (plain arena graphs stay)"""
        self._spec_drop()
        self._drop_arena_graphs(plain=False)
        bound = getattr(self.pool, "spec_head", None)                 # (drafter factory, taps): a pool-bound head's factory is BoundHead.new
        head = getattr(getattr(bound[0], "__self__", None), "head", None) if bound else None
        if (drop := getattr(head, "drop_passes", None)) is not None:
            drop()
            self._empty_cache()

    def _free_for_retry(self) -> None:
        """a prompt pass ran out of device memory and runs again (batch_vram.retry_on_oom): everything kept only for speed goes first"""
        self._oom_watch = dict(self.act.items())                          # their mixed passes copy states until they are done (_copy_ahead)
        self._clear_batch_graphs()
        self._free_spec_graphs()
        self.pool._plain = None                                       # it holds the plain round's graphs
        self.pool._plain_replayed = False
        self._free_retained()                                         # batched records, kept sessions, the allocator cache (last)
        self._drop_idle_solo()
        self._bump("oom_retry")
        self.log("graph engine: a prompt pass ran out of device memory: kept sessions and captured graphs dropped")

    def _lone_failed(self, sl, gs, at: int, exc) -> bool:
        """the lone drafted rounds of lane `sl` (session decoder `gs`) died holding `at` rows of tokens sent. Out of memory, and the state goes back to
        them (what a round writes lies past the last token sent): memory is given back and the lane goes on in plain rounds, its drafter gone.
        False = not out of memory, or a state that cannot go back: the error goes up and ends the reply."""
        from kyojin_core.engine.graph_decode_ops import fix_state_n
        from kyojin_core.engine.lanes import is_oom
        from kyojin_core.graph.sessions import drop_tap_rows
        from kyojin_core.spec import state_iface
        ss = self.pool.sess[sl.sid]
        if not is_oom(exc) or not state_iface.pass_rewinds(ss["ex"].state, at, gs.vdepth + 1):
            return False
        _vram._cleared(exc)
        gs.arm_ahead(0, 0)
        gs.drop_tree()                                                # a verify pass launched ahead: it did not happen
        gs.pend.rows.clear()
        gs._g.clear()                                                 # its graphs' memory; a later step captures what it needs
        gs.vram_off = gs.oom_off = True                               # (_spec_again arms it back once memory is free, between requests)
        ss["pos"] = at
        drop_tap_rows(ss, at)
        fix_state_n(ss["ex"].state, at)
        ss.pop("dr", None)
        sl.dr, sl.nxt = None, sl.s.out[-1]
        self._disarm(sl.sid)
        self._free_for_retry()
        self._bump("oom_lone")
        return True

    _oom_watch = {}                                                   # the lanes in flight at the last out of memory

    def _copy_ahead(self, rows: int) -> bool:
        """does a mixed pass of `rows` rows copy its in-place states before it runs? Copying costs a share of every pass, so only where it may run
        out: a row never measured, the card alone (no allocator cache, capped by the available RAM on unified memory) under the margin beside the
        pass, or after a failure while requests of that time are in flight. Wrong about it: replies ended by an error, never a wrong one."""
        if self._oom_watch:                                              # those still in flight
            flight = [sl.s for sl in self.act.values()]
            self._oom_watch = {sid: sl for sid, sl in self._oom_watch.items() if any(sl.s is s for s in flight)}
        if self._oom_watch or self._row_bytes <= 0 or _vram.device_free() is None:
            return True
        free = _vram.dev_free_bytes(self._unified(), self._host_mem_info)
        return free < _vram.VRAM_ROW_MARGIN_BYTES + self._step_base + rows * self._row_bytes

    def _unified(self) -> bool:
        rt = _rt()
        return bool(rt.accel() and getattr(rt, "shares_host_memory", lambda: False)())

    def _cuts(self, ids, cuts) -> tuple:
        batch_spec = self.nslots > 1 and self._batch_spec_ready()
        return self._align_cuts(sched.default_cuts(ids, cuts, tail=self._pc_needs_snapshot(), grid=sched.pc_grid_for(batch_spec)))

    @property
    def fork_cuts(self) -> bool:
        """a fork point is worth a snapshot only where the state cannot rewind to any row (recurrent / ring marks); a row-counter KV moves back in place"""
        return self._pc_needs_snapshot()

    def _align_cuts(self, cuts: tuple) -> tuple:
        g = int(self._tap_grain()) if cuts else 1                       # down to the tap grain, deduplicated
        return tuple(sorted({c - c % g for c in cuts if c - c % g > 0})) if g > 1 else cuts

    def _tap_grain(self) -> int:
        """the row grain of this pool's mark taps (state_iface.tap_grain), 1 when its marks split the prefill or need no taps"""
        if not self._marks_free():
            return 1
        from kyojin_core.spec.state_iface import tap_grain
        self._learn_taps(True)
        for sess in list(self.pool.sess.values()):
            st = _ex_state(sess)
            if isinstance(st, dict):
                return tap_grain(st)
        return 1

    def _learn_taps(self, apply: bool) -> None:
        """a slot sets st["_tap_ok"] in its op's first forward: a session that has not run yet (a fresh lane) would read its first prompt past the marks
        untapped (the mark then took the live state, rows past the cut: qsa n 2128 in a 2112 mark, restore -> attn mask 500). The same slot of any other
        session says it taps: learned here, set on the sessions without it"""
        hint = self.__dict__.setdefault("_tap_hint", {})
        sess = [s for s in list(self.pool.sess.values()) if isinstance(_ex_state(s), dict)]
        for s in sess:
            for name, v in s["ex"].state.items():
                if isinstance(v, dict) and v.get("_tap_ok"):
                    hint[name] = v["_tap_ok"]
        if apply and hint:
            for s in sess:
                for name, v in s["ex"].state.items():
                    if isinstance(v, dict) and name in hint and not v.get("_tap_ok"):
                        v["_tap_ok"] = hint[name]

    ctx_plan = None                                                    # /health 'ctx_plan' (Engine.status): the start-up plan's numbers

    pooled_static = True                                              # the torch static k-pool store (Engine._raise_ctx)

    def _plan_inputs(self, startup: bool):
        """(room, growing bytes per token) for engine/ctx_plan.after_load, the one context rule of every backend; None off an accelerator or
        without a row-growing KV (nothing grows with the request). growing = the KV bytes per row of the sessions (fit.kv_row_bytes); room =
        what one request's KV can use: the allocator's capacity (free + cached; shared memory: free is at most MemAvailable) plus what the sessions already
        hold (_kv_held: the warmed one at start-up, then all of them; admission queues the request until they make way). The prefill transient is not extrapolated: the engine sizes
        its prefill chunk to the free memory and the attention kernel changes with the length, so a short probe's slope does not hold at the
        full context (measured: 434 KiB per key at 8K, 5 at 262K); the start-up side keeps a 1 GiB reserve for it, and _ctx_over keeps the
        admission margin for a request."""
        from .fit import reserve_bytes
        if not _rt().accel():
            return None
        ents = [self.pool.sess.get(self.sid) or {}] if startup else list(self.pool.sess.values())
        grow, held = self._kv_held(_ex_state(e) for e in ents)
        if not grow:
            return None
        room = alloc_free = _caps.alloc_free_bytes()
        if self._unified():                                            # shared memory: the driver's free bytes can exceed the RAM the host has left
            host_free = _vram.dev_free_bytes(True, self._host_mem_info) + _vram.cached_bytes()
            room = min(alloc_free, host_free)
            if startup:
                self.log(f"ceiling room terms: alloc_free={alloc_free / 2 ** 30:.2f} GiB, host_avail+cached={host_free / 2 ** 30:.2f} GiB, held={held / 2 ** 30:.2f} GiB")
        room += held
        return (room - reserve_bytes() if startup else room), grow

    def _ctx_over(self, n: int, startup: bool):
        """None when one request reaches n context rows under ctx_plan.after_load (explicit: never lowered here), else the reason (an
        out-of-memory text: the fit search and server/engine.is_oom read it as one)"""
        from kyojin_core.engine import ctx_plan as CP
        r = self._plan_inputs(startup)
        if r is None:
            return None
        room, grow = r
        if not startup:
            room = max(0, room - int(kv_budget.admit_margin(self._unified(), 0, 0)))
        _, _, limit = CP.after_load(int(n), room, grow, 0, explicit=True)
        if startup:
            self.kv_room_bytes, self.kv_per_token_bytes = room, grow
            self.ctx_plan = {"ctx": int(n), "limit": limit, "room_gb": round(room / 2 ** 30, 2), "growth_kib_per_token": round(grow / 1024, 2)}
        if limit != "explicit-over":
            return None
        return (f"out of memory for the context: ctx {n} needs {grow * n / 2 ** 30:.2f} GB of KV ({grow / 1024:.0f} KiB per token), "
                f"{room / 2 ** 30:.2f} GB room (engine/ctx_plan.after_load)")

    def _kv_fit(self, n):
        """start-up side of the context plan: the warmed session must reach n context rows, else an OOM (fit_ctx then searches the largest
        context that does)"""
        msg = self._ctx_over(n, True)
        if msg:
            raise CtxOver(msg)

    def kv_admit(self, n_tokens: int) -> None:
        """request side of the context plan (server/app.App.admit, before the engine sees the request): a prompt the free memory cannot hold
        is refused (PromptTooLong, HTTP 413) instead of ending in an out-of-memory stop mid-prefill"""
        from .api import PromptTooLong
        try:
            msg = self._ctx_over(int(n_tokens) + 1, False)
        except Exception:                                              # noqa: BLE001  (a pool changing under the reading: no check)
            return
        if msg:
            raise PromptTooLong(f"prompt too long for the device memory: {msg}")

    def _warm(self):
        """the warm-up at self.ctx and, out of memory, the largest context that warms: engine/startup.warm_fit over this engine's hooks"""
        from .fit import fit_ctx, need_gb, reserve_bytes

        def spill_margin():                                            # the drafter's pool margin when speculation is on
            if not self.spec_at_load:
                return 0
            from kyojin_core.spec.binder import size_need_gib
            return size_need_gib(0) * 2 ** 30
        self.warm_report = warm_fit(self, fit_ctx=fit_ctx, need_gb=need_gb, reserve_bytes=reserve_bytes, spill_margin=spill_margin)

    def _set_ctx(self, n: int) -> None:
        self.ctx = self.pool.max_ctx = n

    def _grow_to(self, n: int) -> str | None:                          # the torch stores grow by live length
        self.pool.raise_ctx(n)
        self.ctx = n
        return None

    def _widen_lane(self, ln, rows: int) -> None:
        self.pool.widen(ln.sid, rows)

    def _alloc(self):
        return _alloc_bytes()

    def _free(self):
        return _free_gb()

    def _spill(self):
        """the backend's routed-expert spill to pinned host memory, or None"""
        be = self.pool.be
        return be.spill_experts if be.can_spill_experts else None

    def _disk_restore(self, sid, ids, reached: int, rope_delta: int | None = None, tier=None) -> int:
        """after the RAM reuse (`reached` = the prefix the session really holds: the @thebigen01 rule), a deeper checkpoint of `tier` (default the disk)
        replaces it"""
        from kyojin_core.engine import kv_disk
        return kv_disk.pool_restore(tier or self.disk, self.pool, sid, ids, reached, log=self.log, rope_delta=rope_delta, stats=self.stats if tier in (None, self.disk) else None,
                                    room=lambda: self._room_for_restore(sid))

    def _room_for_restore(self, sid) -> None:
        """a checkpoint did not fit in device memory beside what is only kept: the kept sessions (to host RAM), the drafting graphs and the idle single
        session go. The plain step's graphs stay (a launched step may run on them), as in TorchLaneStore.make_room"""
        self._free_spec_graphs()
        self._free_retained()
        if sid != self.sid:
            self._drop_idle_solo()
        self._reclaim_dead()
        self._bump("restore_retry")

    def _disk_save(self, sid) -> None:
        """a finished request: checkpoint its prompt mark (psnap) to disk; the file is written on the tier's thread"""
        from kyojin_core.engine import kv_disk
        kv_disk.pool_end_of_request(self.disk, self.pool, sid, self.stats, self.log)

    @classmethod
    def from_pack(cls, pk, ctx: int, slots: int = 8, **kw):
        """one slot: the single-session pool (max_sessions 1: one KV, the start-up fit sizes it, no parked copy) whose drafter the by-config
        binder builds per session (graph_spec.greedy_decoder); several: the pool-bound heads the batched verify drafts with, + 1 spare session"""
        from kyojin_core.graph.sessions import SessionPool
        from kyojin_core.spec.graph_spec import spec_enabled
        from kyojin_core.spec.binder import forced_kind
        from kyojin_core.spec.lookup_mix import mix_asked
        from kyojin_core.spec.policy import policy_enabled
        g = pk.graph
        spec_head = pk.spec_head
        bind_mtp = False
        from kyojin_core.spec.binder import vram_ok
        spec_fits = vram_ok(pk.backend.dev)            # low free VRAM after the trunk: no drafter weights / graph pools (plain decode), one log line
        if not spec_fits:
            spec_head = None
        pool_head = (spec_fits and spec_head is None and slots > 1 and spec_enabled() and _flags.value("spec").strip().lower() not in ("lookup", "ngram")
                     and forced_kind() in (None, "mtp") and not (mix_asked() and not policy_enabled()))                 # several slots: a pool-bound head for the batched draft
        if pool_head:
            from kyojin_core.spec.heads import mtp_gqa
            k = mtp_gqa.pack_mtp_kind(g, pk.weights)
            if k is not None:
                tap = mtp_gqa.mtp_tap(k[0])
                if tap not in tuple(g.outputs):
                    g = mtp_gqa.with_taps(g, (tap,))
                bind_mtp = True
            else:                                                 # a trunk with its own MTP layer graph
                from kyojin_core.spec.binder import bind_batch_mtp
                spec_head = bind_batch_mtp(pk)
                if spec_head is not None:
                    g = mtp_gqa.with_taps(g, spec_head[1])
        pool = SessionPool(g, pk.backend, pk.weights, pk.new_state, max_ctx=ctx, max_sessions=slots + 1 if slots > 1 else 1)
        if spec_head is not None:
            pool.spec_head = spec_head
        elif bind_mtp:
            from kyojin_core.spec.heads import mtp_gqa
            if mtp_gqa.bind_spec_head(pool, fp16_kv=not mtp_gqa.head_kv_packed(pool.dev, ctx)) and slots > 1 and pool._batch_spec_ok():
                why = mtp_gqa.head_store_refusal(pool.spec_head[0]().m, pool.dev)     # the batched graph draft will run: probe the head's real
                if why:                                                                # KV store (after its ensure); refuse at load, not mid-request
                    raise ValueError(why)
        from .graph_engine import open_disk
        return open_disk(cls(pool, ctx=ctx, slots=slots, **kw), pk)

    @property
    def _head_bound(self) -> bool:
        return self.pool.spec_head is not None

    def _reopen(self) -> None:                                         # a flag changed: the sessions and the batched graphs were built under its old value
        self._drop_kept()
        if self.park is not None:                                      # the host copies hold the old flag's state format too
            self.park.clear()
        self._drop_bs()
        self._reset_session()

    _bound = (None, None)          # (decoder class, drafter label) last seen: at warm-up, then at any status with a live session

    def _see_decoder(self, gs) -> None:
        if gs is None:
            return
        from kyojin_core.server.env_scope import drafter_label
        try:
            drafter = drafter_label(gs)
        except Exception:                                              # noqa: BLE001  (a name for /health, never a failed warm-up)
            drafter = None
        self._bound = (type(gs).__name__, drafter)

    def _status_extra(self) -> dict:
        self._see_decoder((self.pool.sess.get(self.sid) or {}).get("gspec"))    # the session may be gone or hold none: the names stay
        out: dict = {"decoder": self._bound[0], "drafter": self._bound[1]}
        out.update(mem_snapshot(_rt()))
        if self.batch_spec_off_why:
            out["batch_spec_off"] = self.batch_spec_off_why
        try:
            ar = self.pool.__dict__.get("_arena")                      # /health + /v1/stats: slot arena on / off (and why off, spec rounds on it)
            a = {"on": bool(_arena_enabled() and ar is not None and ar.off_why is None), "enabled": bool(_arena_enabled())}
            if ar is not None and ar.off_why is not None:
                a["off_why"] = ar.off_why
            if ar is not None and ar.t:
                a["bytes"] = ar.nbytes()
                a["slots"] = ar.S
            if self.__dict__.get("_abad"):
                a["spec_off_why"] = self._abad
            if self.pool.__dict__.get("arena_plain_off"):
                a["plain_off"] = True                                  # ... and the plain steps left the arena with them
            out["slot_arena"] = a
        except Exception:                                              # noqa: BLE001
            pass
        if self._bs_adapt:                                             # the per-N cost model (ms per round, accepted+1 tokens per slot per spec round) behind a skipped batched spec
            out["batch_spec_cost"] = batch_spec_cost(self._bs_adapt)
        if self._bs_adapt_sampled:
            out["batch_spec_cost_sampled"] = batch_spec_cost(self._bs_adapt_sampled)
        try:
            from kyojin_core.spec.state_iface import prefix_bytes
            out["pc_snapshot_bytes"] = sum(prefix_bytes(sess["psnap"][1]) for sess in self.pool.sess.values() if sess.get("psnap"))
        except Exception:                                              # noqa: BLE001
            pass
        out["pc_marks"] = {str(sid): sorted(len(e[0]) for e in (self.pool.sess.get(sid) or {}).get("lead_snaps") or [])
                           for sid, _ in self.kept}                    # the turn cuts each kept session can still restore (an edit reuses the deepest below it)
        return out

    # ------------------------------------------------------------------ loop
    def _admit_allow(self, s) -> bool:
        # the shared live KV-token cap (EngineLifecycleMixin) between the hold and the VRAM ladder, which evicts and so runs last
        ok = not self._coalesce_hold(s) and super()._admit_allow(s) and not self._burst_hold() and self._vram_admits(s)
        if ok and self.act and self._spec_idle:
            self._spec_drop()                                          # admitted beside plain lanes: its memory goes before the idle graphs'
        return ok

    def _unified_free(self):
        """free host bytes where the device allocates from host RAM; None elsewhere"""
        hm = self._host_mem_info()
        return hm[0] if hm and hm[1] and self._unified() else None

    def _burst_hold(self) -> bool:
        """engine.kv_budget.BurstPacer: a queued request waits a moment while lanes run and admitting it now would drop free memory too fast"""
        free = self._unified_free() if self.act and self._pacer is not None else None
        if free is None or not self._pacer.hold(free, kv_budget.admit_margin(True, self._row_bytes, mix_budget(self.pool.be), self._step_base), max(1, min(len(self.q), self.nslots - len(self.act))),
                                               time.monotonic()):
            return False
        self._bump("admit_burst_hold")
        return True

    def _kv_rows(self, sid):
        """(bytes per KV row, KV rows allocated, fixed bytes) of a pool session."""
        return _vram.session_kv_rows(self.pool.sess.get(sid))

    def _held(self, sid) -> tuple:
        """(_kv_rows, drafter_kv, window_kv, drafter_fixed, session_marks) of a pool session, walked once per length of the session: the requests of a wave are admitted one
        after the other and every one of them asks for all the sessions (8 users, 48 layers: 11 ms per request with the card idle)"""
        sess = self.pool.sess.get(sid)
        if sess is None:
            return self._kv_rows(sid), (0.0, 0), (0.0, 0, 0), 0, (0, 0, {})
        ar = self.pool.__dict__.get("_arena")
        key = (sess.get("pos"), id(sess.get("ex")), id(sess.get("gspec")), id(sess.get("dr")), id(ar), getattr(ar, "off_why", None))
        marks = [sess.get("psnap"), sess.get("base_psnap"), *(sess.get("lead_snaps") or ())]
        got = sess.get("held")
        if got is None or got[0] != key or len(got[2]) != len(marks) or any(a is not b for a, b in zip(got[2], marks)):
            got = sess["held"] = key, (self._kv_rows(sid), _vram.drafter_kv(sess), _vram.window_kv(sess), _vram.drafter_fixed(sess), _vram.session_marks(sess)), marks
        return got[1]

    def _held_bytes(self, sid) -> float:
        (p, c, f), (dp, dc), (wp, wc, _), dfx, (m, _, _) = self._held(sid)
        return p * c + wp * wc + f + dp * dc + dfx + m

    def _parkable(self, spare=()) -> float:
        """bytes the kept sessions hold that may leave the card: not the single one's, nor those in `spare`"""
        return sum(self._held_bytes(sid) for sid, _ in self.kept if sid != self.sid and sid not in spare)

    _solo_refused = None                                               # (session, position) of the idle single session no host copy could be made of

    def _solo_at(self) -> tuple:
        return self.sid, (self.pool.sess.get(self.sid) or {}).get("pos")

    def _idle_solo(self, spare=()) -> bool:
        """the single session holds a state no running or arriving request reads, and its host copy was not refused since a request last ended: rounds
        and passes ask every time, and each would empty the allocator cache and try the same copy again"""
        sid, pos = at = self._solo_at()
        return self.cur is None and sid not in self.act and sid not in spare and bool(pos) and at != self._solo_refused

    def _copy_gain(self, got: float) -> float:
        """what `got` bytes leaving the device as host copies gain it: on shared memory a copy takes of the same RAM"""
        if self._unified() and (host := self._host_mem_info()) is not None:
            return min(got, max(0, host[0] - _rt().mem_info()[0]))
        return got

    def _give_back_solo(self, spare=()) -> bool:
        """the idle single session closes; the conversation it keeps goes to host RAM first (its next turn copies it back). No copy: it stays"""
        if not self._idle_solo(spare):
            return False
        ent = next((e for e in self.kept if e[0] == self.sid), None)
        if ent is not None:
            if self._copy_gain(self._held_bytes(self.sid)) <= 0 or not self._park_evicted(ent):
                self._solo_refused = self._solo_at()
                return False
            self._flush_session_leaf(self.sid)
        self._reset_session()
        return True

    def ensure_device_room(self, fits, key: str, spare=(), worth=None, graphs: bool = False, say=None) -> bool:
        """make fits() true with what is kept only for speed, the cheapest to get back first; False: it stays short.
        1. the allocator cache;
        2. the idle single session: its conversation goes to host RAM and the session closes;
        3. the kept sessions, oldest first, copied to host RAM, when worth(the bytes they hold) says that makes the room (None: any bytes count);
        4. graphs: the captured draft graphs, once per caller and lane set (a later drafted round captures them again), then 3 again.
        spare: sessions the caller reads. key: the caller, in /v1/stats (<key>_room_*, and room_freed_<step>_mib for all callers).
        say(): what stayed short, for one log line in 10 s"""
        if fits():
            return True
        free, freed = lambda: _rt().mem_info()[0], {}

        def gave(step: str, before: int) -> None:
            mib = max(0, free() - before) >> 20
            freed[step] = freed.get(step, 0) + mib
            self.stats[f"room_freed_{step}_mib"] = self.stats.get(f"room_freed_{step}_mib", 0) + mib

        def parked() -> bool:
            got = self._parkable(spare)
            if got <= 0 or (worth is not None and not worth(got)):      # short by more than they make up: none goes for nothing
                return False
            before = free()
            while not fits() and self._park_victim(spare):
                self._mark_dead()
                self._bump(f"{key}_room_park")
                self._reclaim_dead()
            gave("kept", before)
            return fits()

        if _vram.cached_bytes() > 0:
            before = free()
            self._empty_cache()
            self._reclaimed_cached = _vram.cached_bytes()
            gave("cache", before)
            if fits():
                return True
        before = free()
        if self._give_back_solo(spare):
            self._bump(f"{key}_room_solo")
            gave("solo", before)
            if fits():
                return True
        if parked():
            return True
        if graphs and self._droppable_spec_graphs(None):
            before = free()
            self._drop_spec_for_admit(None)
            self._bump(f"{key}_room_drop_spec")
            gave("graphs", before)
            if fits() or parked():
                return True
        if say is not None:
            said, now = self.__dict__.setdefault("_room_said", {}), time.monotonic()
            if now - said.get(key, -math.inf) >= 10.0:
                said[key] = now
                self.log(f"graph engine: {say()} ({free() / 2 ** 30:.2f} GiB free, {self._parkable(spare) / 2 ** 30:.2f} GiB in kept sessions, "
                         f"{len(self.act)} lanes; given back: {', '.join(f'{k} {v} MiB' for k, v in freed.items()) or 'nothing'})")
        return False

    def _copy_room(self, sid, rows: int, spare=None) -> bool:
        """may a copy of the first `rows` rows of session `sid` go on the device (a conversation kept beside the request that takes its session)?
        What is only kept goes when that makes the room (ensure_device_room), never `sid` nor `spare` (the session the copy goes into). False: it cannot. Admission bills the request only: a long
        conversation copied on a full card ran out of device memory and the request was admitted a second time"""
        if not _rt().accel():
            return True
        (p, c, f), (dp, dc), (wp, wc, _), dfx, _ = self._held(sid)
        need = p * min(rows, c) + wp * min(rows, wc) + f + dp * min(rows, dc) + dfx + _vram.VRAM_ROW_MARGIN_BYTES
        unified = self._unified()
        free = lambda: _vram.dev_free_bytes(unified, self._host_mem_info)
        return self.ensure_device_room(lambda: free() >= need, "copy", spare={sid, spare}, worth=lambda got: need - free() <= self._copy_gain(got))

    def _last_used(self) -> tuple:
        return tuple(sid for sid, _ in self.kept[-1:])

    @staticmethod
    def _host_mem_info():
        """(MemAvailable, MemTotal) in bytes on Linux (/proc/meminfo), or None elsewhere."""
        return _vram.host_mem_info()

    def _admit_horizon(self) -> int:
        ema_gen = (getattr(self, "rates", None) or {}).get("gen")
        if ema_gen and ema_gen > 0:
            return min(ADMIT_HORIZON_MAX, max(ADMIT_HORIZON_MIN, int(ema_gen * 1.5)))
        return ADMIT_HORIZON_DEFAULT

    @staticmethod
    def _kv_held(states) -> tuple:
        """(growing KV bytes per row, bytes those buffers hold now in ALL the sessions): what a request can use beside the free memory, since
        a kept session is evicted for it and a running one ends"""
        from .fit import kv_row_bytes, kv_rows_held
        grow = held = 0.0
        for st in states:
            p = float(kv_row_bytes(st) or 0.0) if isinstance(st, dict) else 0.0
            if p > 0:
                grow, held = max(grow, p), held + p * float(kv_rows_held(st) or 0)
        return grow, held

    def _kv_token_budget(self) -> int:
        """Recompute live KV-token ceiling from current alloc_free_bytes() + session-owned KV (fallback: startup ctx_plan)."""
        try:
            if _rt().accel() and self.kv_per_token_bytes > 0:
                grow, held_bytes = self._kv_held(_ex_state(e) for e in list(self.pool.sess.values()))
                grow = max(float(self.kv_per_token_bytes), grow)
                room = float(_caps.alloc_free_bytes()) + held_bytes
                if room > 0 and grow > 0:
                    return max(8192, int((room - (512 << 20)) / grow))
        except Exception:                                              # noqa: BLE001
            pass
        return super()._kv_token_budget()

    def _vram_admits(self, s) -> bool:
        """VRAM-AWARE ADMISSION (generic, CUDA/ROCm): the backend's memory numbers and kept sessions into engine.kv_budget.admit_bytes."""
        if self._oom_hold and len(self.act) >= self._oom_hold:         # _lane_preempt: these lanes are what the card holds
            return False
        if self.nslots == 1:
            return True
        try:
            if not _rt().accel():
                return True
            # before the walk: it sizes every session again once a lane has moved a row (ms per step on a deep model)
            if self.act and self._refusals.holds(self._refusal_key(s), self._admit_room(), time.monotonic()):   # alone it is always let in
                self._bump("admit_vram_wait")
                return False
            per, caps, fcaps, fixed = self._kv_per, {}, {}, 0
            dper, dcaps, dfix, dfixed = self._dr_kv_per, {}, {}, 0
            (wper, win), wcaps = self._kv_win, {}
            (each, rings), marked = self._mark_cost, {}
            for sid in list(self.pool.sess):
                (p, c, f), (dp, dc), (wp, wcaps[sid], wt), dfix[sid], (marked[sid], one, ring) = self._held(sid)
                each, rings = max(each, one), ring or rings
                per, caps[sid], fcaps[sid], fixed = max(per, p), c, f, max(fixed, f)
                dper, dcaps[sid] = max(dper, dp), dc
                wper, win = max(wper, wp), max(win, wt)
                dfixed = max(dfixed, dfix[sid])
            fixed = fixed or self._kv_fixed
            self._kv_per, self._kv_fixed, self._dr_kv_per = per, fixed, dper
            self._kv_win, self._mark_cost = (wper, win), (each, rings)
            full, per = per, per + wper                                # bytes in rows of `per`: a window layer holds its live store or its ring
            rows_of = lambda n, w: math.ceil((full * n + wper * w) / per) if wper else n
            fixed += dfixed                                            # the queued request is armed with a drafter too; a running lane without one owes none
            fresh = any(int((self.pool.sess.get(sl.sid) or {}).get("pos", 0) or 0) == 0 and (self._enc is None or self._enc[0] is not sl)
                        for sl in self.act.values())
            early = kv_budget.admit_unmeasured(per, fixed, self._row_bytes or self._step_base, fresh)
            if early is not None:
                if not early:
                    self._bump("admit_vram_hold")
                return early
            horizon = self._admit_horizon()
            self.stats["admit_horizon"] = horizon
            from kyojin_core.server.slots import free_bytes
            from kyojin_core.spec.state_iface import marks_due
            from kyojin_core.kv.live import lane_cap

            reach = lambda r: min(self.ctx, len(r.ids) + min(int(r.max_new), horizon))

            def marks_of(r):
                """bytes the prefix marks of a request hold once its prompt is read"""
                if sched.pc_keep() <= 0 or not (each or rings):
                    return 0
                cuts = sorted({int(c) for c in getattr(r, "cuts", None) or ()}) or [len(r.ids)]
                wanted = sched.resume_points(len(r.ids), cuts=cuts) if self._pc_needs_snapshot() else []
                return marks_due(sorted({*wanted, *cuts}), reach(r), rings, each, free_bytes(self.pool.dev))

            def want(r):
                need = reach(r)
                return rows_of(lane_cap(need, 0, self.ctx), window_rows.rows_of(win, need) if wper else 0)

            _ram_ranked_memo, _held_rows = None, 0

            def copied(above):
                """the rows of the prompt a host copy or a checkpoint holds, when more than `above` (else 0)"""
                tiers = (getattr(self, "park", None), getattr(self, "disk", None)) if self.prefix_disk_ok() else ()
                pays = lambda t, n: not above or not hasattr(t, "_faster") or t._faster(s.ids, n, above)      # as placement judges it (lane_ops.reuse_prefix)
                return max((n for t in tiers if t is not None and (n := t.peek(s.ids, above=above)) and pays(t, n)), default=0)

            def _ram_ranked():
                nonlocal _ram_ranked_memo, _held_rows
                if _ram_ranked_memo is None:
                    ranked = self.prefix.ranked(s.ids, sched.pc_min())
                    if not ranked:
                        _ram_ranked_memo = []
                    else:
                        deeper = copied(ranked[0][0])
                        _held_rows = max(ranked[0][0], deeper)
                        _ram_ranked_memo = [] if deeper else ranked
                return _ram_ranked_memo

            def spare():
                """the kept sessions holding the request's prefix, the one it is placed on first: the ladder keeps them all, and gives up the others
                (the lanes of an earlier wave) only when that does not make room. Empty when host park or disk holds a deeper hit (placement will
                restore into a fresh session, so kept sessions must not be spared or priced as in-place)"""
                try:
                    return [ent[0] for _, ent in _ram_ranked()]
                except Exception:                                      # noqa: BLE001
                    return []

            def first_try():
                """the placement's first try (PrefixPolicy.tries, as batch_slots.prefix_starts runs it); None: no kept session holds the prefix"""
                ranked = _ram_ranked()
                if not ranked:
                    return None
                kept = [Candidate("kept", n, ent, ent[0] in self.act) for n, ent in ranked]
                share = bool(self.act) or any(o is not s for o in list(self.q))
                usable = lambda c: _usable_hit(self.pool.sess.get(c.ref[0]), s.ids, c.ref[1])
                kept = PrefixPolicy.by_reach(kept, usable) if share else kept
                first = next(PrefixPolicy.tries(len(s.ids), kept, None, share=share, least=sched.pc_min(), rewindable=lambda: kept[0],
                                                usable=usable,
                                                asked=lambda c: int((self.pool.sess.get(c.ref[0]) or {}).get("asked", 0)),
                                                full=len(self.pool.sess) >= self.pool.max_sessions))
                return first

            def in_place():
                """the first try continues the kept session itself"""
                first = first_try()
                return first is not None and first[0] != "fork"

            def held_kv():
                """(trunk, drafter) KV bytes the session continued in place already holds, its fixed state and marks aside; (0, 0) when it is not the
                best holder (which the ladder may give up) or when the shared prefix is too short to continue that session in place"""
                sid, toks = first_try()[1].ref
                hit = _usable_hit(self.pool.sess.get(sid), s.ids, toks) or 0
                if sid != spare()[0] or hit < sched.solo_need(len(s.ids), floor=False):
                    return 0, 0
                (per, cap, _), (dper, dcap), (wper, wcap, _), _, _ = self._held(sid)
                return per * cap + wper * wcap, dper * dcap

            def solo_over(margin):
                if self.cur is not None or self.sid in self.act or any(e[0] == self.sid for e in self.kept):
                    return False
                sess = self.pool.sess.get(self.sid)
                if sess is None:
                    return False
                sp, scap, sfix = self._kv_rows(self.sid)
                wp, wc, _ = _vram.window_kv(sess)
                dp, dc = _vram.drafter_kv(sess)
                return (sp * scap + wp * wc + sfix + dp * dc + _vram.drafter_fixed(sess) + marked.get(self.sid, 0)) > 0

            def reclaimable():
                """bytes the kept sessions and the idle single one hold; None = one of them cannot be sized"""
                ids, total = {e[0] for e in self.kept}, 0.0
                if ids - set(self.pool.sess):
                    return None
                if self.sid in self.pool.sess:
                    ids.add(self.sid)
                for sid in ids - set(self.act):
                    got = self._held_bytes(sid)
                    if not got and sid != self.sid:
                        return None
                    total += got
                return total

            def evict_one(spare):
                if not self._evict_victim(spare):
                    return False
                self._mark_dead()
                return True

            def drop_kept():
                self._drop_kept()
                self._mark_dead()

            def rows_to_read():
                """the rows of its prompt no session, host copy or checkpoint holds"""
                _ram_ranked()
                return len(s.ids) - (_held_rows or copied(0))

            held = lambda sl: fcaps.get(sl.sid, 0) + (dfix.get(sl.sid, 0) if sl.dr is not None else dfixed)
            active_specs = [(want(sl.s), rows_of(caps.get(sl.sid, 0), wcaps.get(sl.sid, 0)), held(sl), dcaps.get(sl.sid, 0), sl.dr is not None) for sl in self.act.values()]
            ops = types.SimpleNamespace(cached=_vram.cached_bytes, flush=self._admit_flush, kept=lambda: len(self.kept),
                                        running=lambda: len(self.act), note=self._bump, trace=self.stats.__setitem__, spare=spare, in_place=in_place, held_kv=held_kv,
                                        evict_one=evict_one, drop_kept=drop_kept, solo_over=solo_over, reset_solo=self._reset_session,
                                        drop_spec=(lambda: self._drop_spec_for_admit(s)) if self._droppable_spec_graphs(s) else None,
                                        evict=not self._no_evict, reclaimable=reclaimable)
            hm = self._host_mem_info()
            new_want = want(s)
            unread = [sl for sl in self.act.values() if int((self.pool.sess.get(sl.sid) or {}).get("pos", 0) or 0) < len(sl.s.ids)]
            marks = marks_of(s) + sum(max(0, marks_of(sl.s) - marked.get(sl.sid, 0)) for sl in unread)
            self.stats["admit_marks_mib"] = round(marks / 2 ** 20, 1)
            if kv_budget.admit_bytes(per, fixed, dper, self.pool.spec_head is not None, new_want, active_specs, row_bytes=self._row_bytes, base_bytes=self._step_base,
                                     mix_rows=mix_budget(self.pool.be), unified=self._unified(),
                                     dev_free=lambda unified: _vram.dev_free_bytes(unified, self._host_mem_info) - self._oom_extra - self._encode_reserved(),
                                     ops=ops, marks=marks):
                if not self.act:                                       # it takes a session of its own: the next request may ask for as much (_make_room)
                    left, end = rows_to_read(), len(s.ids)
                    stops = [end - left, *(sched.mark_plan(getattr(s, "cuts", None), end - left) if sched.pc_keep() > 0 else ()), end]
                    most = max(b - a for a, b in zip(stops, stops[1:]))        # a pass ends at a mark (PrefillCuts._next_cut): the widest stretch between two
                    self._next_read = None if in_place() else (*ops.asked, left, most, marks)
                return True
            if self.act:                                                # read again: the ladder may have dropped sessions or graphs
                self._refusals.refused(self._refusal_key(s), self._admit_room(), time.monotonic())
        except Exception as exc:                                       # noqa: BLE001  (a sizing failure never blocks the queue, but it is said:
            self._say_once(("admit_vram", type(exc).__name__), f"[kyojin] VRAM admission is off: {exc_summary(exc)}")      # every request is admitted)
            self._bump("admit_vram_error")
            return True
        self._bump("admit_vram_hold")
        return False

    @property
    def _refusals(self):
        return self.__dict__.setdefault("_refusal_hold", kv_budget.RefusalHold())

    def _refusal_key(self, s) -> tuple:
        """what a refusal of `s` stands on (kv_budget.RefusalHold): the request, the lanes (one that finishes its prompt owes no more marks), every
        session held, the single one, what the ladder may still give up. A lane's store growing into what it was billed changes none of it: the backoff covers that"""
        lanes = tuple((sid, sl.dr is not None, int((self.pool.sess.get(sid) or {}).get("pos", 0) or 0) < len(sl.s.ids)) for sid, sl in self.act.items())
        solo = self.pool.sess.get(self.sid) or {}                       # the idle single session: given up only while no request is on it
        return (id(s), len(s.ids), self._no_evict, self._oom_extra, lanes, tuple(self.pool.sess), self.cur is None, id(solo.get("ex")), solo.get("pos"), tuple(e[0] for e in self.kept), self._droppable_spec_graphs(s))

    def _admit_room(self) -> int:
        """device free (as the ladder reads it) + allocator cache, less what an encode between two of its blocks may still take: what
        kv_budget.RefusalHold watches. No flush: it only moves bytes between the two"""
        unified = self._unified()
        return _vram.dev_free_bytes(unified, self._host_mem_info) + _vram.cached_bytes() - self._encode_reserved()

    def _bump(self, key: str) -> None:
        bump_stat(self.stats, key)

    def _hold_headroom(self) -> None:
        """the park / snapshot reserve is held again; no room: kept sessions go to host RAM, oldest first, until it fits (their park runs in what is left of it)"""
        while self.headroom is not None and not self.headroom.fill():
            if not self._evict_victim():
                return                                                 # nothing kept to give up: asked again next tick
            _rt().empty_cache()
            self._bump("headroom_evict")

    def _free_retained(self) -> None:
        if self.headroom is not None:
            self.headroom.release()                                    # after an OOM it is free memory like the rest
        super()._free_retained()

    _next_read = None                                                  # (state bytes, margin, rows, widest pass, bytes of its marks) of the last request read; None: it went on in a session held

    _tick_room = 0                                                     # free bytes when this tick began, beside the state of the prompt it reads

    def _full_pass(self, rows: int, most: int, room: float) -> int:
        from kyojin_core.spec.graph_spec import full_pass_free
        return full_pass_free(self.pool.be, rows, most, room, (self.pool.sess.get(self.sid) or {}).get("ex"))

    def _make_room(self, spare=(), reading=None) -> bool:
        """new conversations come one after the other: before a next one like the last needs it, the least recently used session goes to host RAM, one per
        call, until that prompt would be read in the largest passes the kept sessions can make room for. A copy that fails keeps its session and ends this.
        reading: that last prompt is still being read; the free bytes beside its state before this pass (its marks are still to come)"""
        if self._next_read is None or not _rt().accel() or not (others := self._parkable(spare)):
            return False
        need, margin, rows, most, marks = self._next_read
        need, free = (need, self._admit_room()) if reading is None else (need + marks, reading)
        short = need + max(margin, self._full_pass(rows, most, free + others - need)) - free
        if not 0 < short <= others:                                    # short by more than they hold: none goes for nothing
            return False
        if not self._park_victim(spare):
            self._next_read = None
            return False
        self._mark_dead()
        self._bump("room_park")
        return True

    def _idle_room(self) -> bool:
        if not self._make_room(self._last_used()):                     # its next turn may be seconds away
            return False
        self._admit_flush()
        return True

    def _lone_read(self):
        """the one lane, its prompt still being read, when room for a next one like it is looked for; else None"""
        lanes = self._lanes() if self._next_read is not None else ()
        return lanes[0] if len(lanes) == 1 and lanes[0].nxt is None else None

    def _room_beside(self) -> None:
        """the lone prompt's pass was just launched: the copy the next conversation needs is made while the device reads this one, nobody waits for it.
        The session used before this one goes last, and not before half of the prompt is read"""
        lane = self._lone_read()
        if lane is None:
            return
        half = 2 * int((self.pool.sess.get(lane.sid) or {}).get("pos") or 0) >= len(lane.s.ids)
        try:
            with _rt().beside():
                self._make_room(() if half else self._last_used(), reading=self._tick_room)      # read before the pass: its scratch is not free yet
        except Exception as exc:                                       # noqa: BLE001  (never the request being read)
            self._next_read = None
            self.log(f"kv-park: no room made ahead: {exc_summary(exc)}")

    def _idle_mind(self) -> None:
        if self.park is not None and self.park.trim():
            self._bump("park_trim")

    def _tick(self):
        self._idle_mind()                                              # a busy server gives host RAM back too
        self._hold_headroom()
        if self.kept and self.act and _rt().accel():
            self._vram_room()
            if (lane := self._lone_read()) is not None:
                fresh = int((self.pool.sess.get(lane.sid) or {}).get("pos") or 0) <= int(lane.s.cached or 0)
                self._tick_room = self._admit_room() - self._next_read[0] * fresh      # before its first pass a prompt's state is still to be allocated
        super()._tick()
        self._oom_again = 0                                            # a step went through

    def _vram_room(self) -> None:
        """a round under the admission margin takes the memory of kept sessions back, oldest first: admission evicts them too, but only for a request it
        lets in, and the requests still running need room for their rows and captures. With no lane decoding the tick reads up to prefill_budget rows"""
        unified = self._unified()
        rows = mix_budget(self.pool.be) if any(sl.nxt is not None for sl in self.act.values()) else prefill_budget(self.pool.be)
        margin = kv_budget.admit_margin(unified, self._row_bytes, rows, self._step_base)
        short = lambda: _vram.dev_free_bytes(unified, self._host_mem_info) < margin
        if short() and (self._idle_solo() or self.prefix.victim({self.sid}) is not None):
            if not self.ensure_device_room(lambda: not short(), "round"):
                while short() and self._evict_victim():                # no host copy to be had: the running requests need the room all the same
                    _rt().empty_cache()
                    self._bump("round_vram_drop_kept")

    def _vram_end(self, a0, rows: int, after=None, marks: int = 0):
        """Update the transient peak line (bytes per row, base bytes) after a mixed step (skips tiny slices and doubling/snapshot peaks)."""
        fresh = sum(1 for sl in self.act.values() if int((self.pool.sess.get(sl.sid) or {}).get("pos", 0) or 0) <= rows)
        line = _vram.measure_step(self.__dict__.setdefault("_step_peaks", {}), a0, rows, self._kv_per + self._kv_win[0], self._dr_kv_per, self._kv_fixed, fresh, after, marks)
        if line is not None:
            self._row_bytes, self._step_base = line
            self.stats["admit_row_kib"], self.stats["admit_base_mib"] = round(self._row_bytes / 1024, 1), round(self._step_base / 2 ** 20, 1)

    HARD_CUT_ROWS = 4 * CRAWL_ROWS                                    # a pass under this (and under half of what was asked) is hard cut

    def _vram_rows(self, rows: int, n_dec: int = 0) -> int:
        """Clamp mixed-step prefill rows against free device memory. A pass the card would cut first takes the room of the idle single session,
        then of the kept sessions when they hold what it lacks (ensure_device_room). A hard cut pass also takes kept sessions that make it at
        least twice as wide, then the captured graphs: passes of a few hundred rows read a long prompt for as long as those stay on the card"""
        unified = self._unified()
        cap = lambda: _vram.vram_row_cap(rows, n_dec, self._row_bytes, base=self._step_base, flush=self._admit_flush,
                                         unified=unified, host_mem_fn=self._host_mem_info)
        fit, capped = cap()
        if capped and _rt().accel():
            hard = lambda: capped and fit < min(rows // 2, self.HARD_CUT_ROWS)

            def whole() -> bool:
                nonlocal fit, capped
                fit, capped = cap()
                return not capped

            def worth(got: float) -> bool:
                short = _vram.VRAM_ROW_MARGIN_BYTES + self._step_base + (rows + n_dec) * self._row_bytes - _rt().mem_info()[0]
                return short <= got or hard() and _vram.vram_row_reach(rows, n_dec, self._row_bytes, got, base=self._step_base, unified=unified,
                                                                       host_mem_fn=self._host_mem_info) >= 2 * fit
            if hard() or self._idle_solo() or (got := self._parkable()) and worth(got):     # a mild cut with nothing to take costs nothing
                self.ensure_device_room(whole, "pass", worth=worth)
            if hard():
                self.ensure_device_room(whole, "pass", worth=worth, graphs=True, say=lambda: f"prompt pass cut to {fit} of {rows} rows for device memory")
                if hard():
                    self._bump("pass_cut_hard")                        # every one of them; the log line says it once in 10 s
        if capped:
            self._bump("prefill_vram_capped")
        return fit

    def _marks_free(self) -> bool:
        """a prompt slice of this pool is not cut at a mark: its sessions rewind in place to any length (row-counter KV) or tap their recurrent
        state at the marks inside the forward (state_iface.prefix_taps_at, _tap_marks); the mark is taken from the longer state (state_iface.mark_prefix:
        row counters set back, tapped values) and the drafter follows the pieces"""
        return sched.pc_keep() > 0 and (not self._pc_needs_snapshot() or self._pc_taps_at())

    def _pc_taps_at(self) -> bool:
        """state_iface.prefix_taps_at of this pool, decided once from the first session holding content; False until then (the split, the safe side)"""
        v = self._pc_taps
        if v is not None:
            return v
        from kyojin_core.spec.state_iface import prefix_taps_at
        try:
            for sess in list(self.pool.sess.values()):
                r = prefix_taps_at(sess["ex"].state)
                if r is not None:
                    self._pc_taps = bool(r)
                    return self._pc_taps
        except Exception:                                              # noqa: BLE001  (a state the probe cannot read: keep the split)
            pass
        return False

    def _tap_reach(self):
        """state_iface.tap_reach of this pool, read from the first session holding content (every session has the same windows)"""
        if self._pc_reach is False:
            from kyojin_core.spec.state_iface import prefix_taps_at, tap_reach
            for sess in list(self.pool.sess.values()):
                if prefix_taps_at(sess["ex"].state) is not None:
                    self._pc_reach = tap_reach(sess["ex"].state)
                    break
            else:
                return 0
        return self._pc_reach

    def _tap_marks(self, sl, a: int, b: int, cuts) -> None:
        sess = self.pool.sess.get(sl.sid)
        if sess is not None and isinstance(_ex_state(sess), dict):
            from kyojin_core.spec.state_iface import tap_rows
            st = sess["ex"].state
            self._learn_taps(b > a)
            tap_rows(st, a, b, cuts)

    def _drop_work(self) -> None:
        self._encode_abort()                                           # its lane starts it again from the first block
        self._drop_bs()

    def _drop_bs(self):
        self._bs_no_fit = None
        if self._bs is not None:
            was_per_set = not self._bs.get("arena")
            self._bs = None
            self._spec_idle = False
            self._mark_dead()
            if was_per_set:
                self.pool.arena_plain_off = False                     # plain decode may use the slot arena again once per-set spec no longer owns the pool
            self._empty_cache()

    KEEP_RECORDS = 1 / 16                                             # of the free memory: verify records a session keeps for its own captured graphs

    def _disarm(self, sid):
        """free a session's per-row verify records (state_iface.disarm_states): a slot that is not in a batched verify decodes one row per call.
        Small ones stay while captured graphs of the session read them: freed, each width is captured again at the next request (50 to 90 ms each)"""
        sess = self.pool.sess.get(sid) or {}
        ex, gs = sess.get("ex"), sess.get("gspec")
        ar = self.pool.__dict__.get("_arena")
        if ar is not None and ex is not None and ar.ready(sid, ex):
            return                                                    # an arena session keeps its records (its state tensors are views of the arena slot)
        if ex is not None and isinstance(ex.state, dict):
            from kyojin_core.spec.state_iface import disarm_states, rec_keys
            if getattr(gs, "ex", None) is ex and any(g.live() for g in getattr(gs, "_g", {}).values()):
                recs = [st[k] for st in ex.state.values() for k in rec_keys(st) if k in st]
                if recs and sum(t.numel() * t.element_size() for t in recs) <= self.KEEP_RECORDS * _caps.alloc_free_bytes(recs[0].device):
                    return
            disarm_states(ex.state)

    def _slot_target(self, sl: _Slot) -> int:
        pos = int(self.pool.sess[sl.sid]["pos"]) if sl.sid in self.pool.sess else len(sl.s.ids)
        ahead = min(max(1, tokens_left(sl.s)), self.reserve_ahead)
        return min(self.ctx, max(pos, len(sl.s.ids)) + ahead)

    def _no_fit(self, sids) -> None:
        """no device memory to draft for this set of sessions: it decodes plain until the set changes. Counted once per set, said once"""
        if self.__dict__.get("_bs_no_fit") != tuple(sids):
            bump_stat(self.stats, "batch_spec_no_fit")
        self._bs_no_fit = tuple(sids)
        self._say_once("no_fit", "[kyojin] batched spec: no device memory to draft for a set of sessions; it decodes plain")

    def _no_drafter(self, why: str):
        """an eligible slot left without a drafter: the batch it joins decodes plain. Counted in /v1/stats, logged once per reason"""
        self.stats["batch_spec_no_drafter"] += 1
        self._say_once(("no_drafter", why), f"[kyojin] batched spec: a slot has no drafter ({why}); batches with it decode plain")

    def _spec_off(self, why: str):
        """a slot that decodes plain because batched spec cannot run at all here (no head bound / backend / flags): not an eligible slot
        (batch_spec_no_drafter stays for those), but a 4u run with drafts=0 must name its cause: /v1/stats batch_spec_off + one log line per reason"""
        self.stats["batch_spec_off"] += 1
        self.batch_spec_off_why = why
        self._say_once(("spec_off", why), f"[kyojin] batched spec off: {why}; batched slots decode plain")

    def _refuse_hit(self, hit, reset_self: bool) -> bool:
        """a prefix hit no drafter can continue from is read again from 0: a clone / popped kept session goes back to the pool; the single session
        itself is reopened empty for a batch slot (a --slots 1 pool has no spare slot; reset_self) or left to the single-session path, which reads
        the prompt from 0 over it. True = the batch slot reuses the single session."""
        bump_stat(self.stats, "pc_hit_no_drafter")
        self.log(f"graph engine: prefix hit of {hit[1]} tokens dropped, no drafter can continue from it: the prompt is read again")
        if hit[0] != self.sid:
            self.pool.close(hit[0])
            return False
        if reset_self:
            self._reset_in_place()                                    # the same session, executor and captured graphs: the prompt reads from row 0
        return reset_self

    def _hit_drafter_ok(self, hit, s, pick) -> bool:
        """False when batched spec would run on this prefix hit but no drafter can draft on it (_init_slot_dr would log 'no drafter to reuse
        or clone' and make the whole batch decode plain): no drafter or clone source holds the cached prefix and the head cannot start cold
        (a lone request also wants _cold_room for a cold start: it reads a short prefix again for better drafts).
        A hit longer than REREAD_ROWS is only given up when the measured rates say the faster decode pays for reading it again: a 64K document
        shared by 8 users was read a second time (18 s at 32K) to draft a 200-token answer."""
        sid, cached = hit
        if cached <= 0 or not self._batch_spec_ready() or not may_draft(pick):
            return True
        gate = self._adapt([types.SimpleNamespace(pick=pick), *self.act.values()])      # the verdict of the batch it joins: greedy or sampled
        if self.act or self._company():
            n = min(self.nslots, len(self.act) + len(self.q) + 1)
            if not gate.pays(n) and (cached > self.REREAD_ROWS or gate.refused(n)):
                return True                                           # its batch decodes plain: the cached rows are worth more than a drafter
            # a width not judged yet and a short hit: read it again with a drafter. Kept plain, lanes sharing a system prompt would never get one,
            # and a width without drafters is never probed
        sess = self.pool.sess.get(sid) or {}
        ids = self._feed(s)
        for dr in (sess.get("dr"), _gspec_dr(sess), _session_drafter(self.pool.sess.get(sess.get("_dr_src"), {}))):
            if dr is not None and dr.slot_head and dr.can_reuse_prefix(ids, cached):
                return True
        own = (sess.get("dr"), _gspec_dr(sess), _gspec_dr(self.pool.sess.get(self.sid) or {}), *(x.dr for x in self.act.values()))
        if any(dr is not None and dr.slot_head and dr.cold_start for dr in own) and (self.act or self._company() or self._cold_room()):
            return True                                               # in a batch a cold head is armed on the hit: reading it again stalls every live lane
        return gate.enabled() and cached > self.REREAD_ROWS and not self._reread_pays(s, cached)

    REREAD_ROWS = 4096                                                # a hit this short is cheap to read again for a warm drafter

    COLD_FREE = 1 / 4                                                 # of the device memory, free, to keep a hit for a cold drafter rather than read it again

    def _cold_room(self) -> bool:
        """_hit_drafter_ok only: a hit no kept context covers is taken (cold drafter) with that much room, else read again from 0 (warm drafter:
        better drafts than a cold one on a short prefix). A lane whose hit is already taken arms cold under _drafter_room, as a fresh read does"""
        if not _rt().accel():
            return True
        total = _rt().mem_info()[1]
        return _vram.dev_free_bytes(self._unified(), self._host_mem_info) >= self.COLD_FREE * total

    def _head_only(self) -> bool:
        """the pack's draft head is one only the session's GraphSpec follows (no batched verify binds it: a graph MTP layer such as Hy4 nextn, or a
        backend that cannot capture the batched graphs): a lone lane feeds that head itself, a batch of lanes decodes plain"""
        return not self._batch_spec_ready()

    def _own_head(self, sl: _Slot, sess: dict, cached: int):
        """a lone lane of a head-only pack: the session GraphSpec's own head follows the lane (lane protocol: prefill_chunk / feed per slice, push per
        token) exactly as GraphSpec.generate sets it up, so engine/lone.resume_session resumes the fused round from it. Company: no drafter, the lane decodes
        plain (a batch of lanes needs the pool-bound head). A prefix hit never drops the head: a head that can continue from the cached prefix
        (reuse_prefix) does; a head that cannot (kept taps / marks do not cover the hit, a shifted frame) restarts on the rows read from `cached`
        in its own frame (GraphSpec._cold_resume: head row 0 = prompt row cached, sl.hb), and a drafter with no head KV (tokens only, n-gram
        copy) re-reads the prompt's tokens"""
        if len(self.act) > 1:
            return False
        gs = sess.get("gspec") or self.pool.decoder(sl.sid)
        dr = gs.dr
        if dr is None or gs.vram_off or not gs.drafts:
            return False
        ids = self._feed(sl.s)
        hb0 = int(gs._hb or 0)
        can_shift = getattr(dr, "cold_resume", None) is not None
        if not bool(gs.taps) or dr.reuse_prefix is None:
            dr.reset(ids)                                             # no head KV (or no prefix reuse declared): the full prompt's tokens
            gs._hb = 0
        elif cached <= 0:
            dr.reset(ids)
            gs._hb = 0
        elif (hb0 and not can_shift) or not dr.reuse_prefix(ids, cached):
            if not gs._cold_said:                  # one line per decoder, as GraphSpec._cold_resume
                gs._cold_said = True
                rf = dr.reuse_refusal
                why = (rf(list(ids), cached) if (rf is not None and (can_shift or not hb0)) else None) or ("head frame shifted" if hb0 else "refused")
                print(f"[kyojin] spec prefix reuse refused at cached={cached}: {why} (head cold-resumed from the hit on the lane)", flush=True)
            gs._hb = int(cached)
            gs.cold_n = int(gs.cold_n) + 1
            if can_shift:
                dr.cold_resume(ids, cached)
            else:
                dr.reset(list(ids)[int(cached):])
        else:
            gs._hb = int(getattr(dr, "hb", 0) or 0)
        gs._used = True
        gs.pend.rows.clear()
        sl.dr = sess["dr"] = dr
        sl.hb = int(gs._hb or 0)
        return True

    def _draft_rows_free(self, capture: bool):
        """verify rows the device memory holds beside what the live lanes still allocate (batch_vram.DraftRoom); None = not accounted (no accelerator)"""
        got = self._draft_terms()
        return None if got is None else got[0].rows(got[1], got[2], capture)

    def _draft_terms(self):
        """(DraftRoom, bytes a round can count on, bytes the live lanes still allocate); None = not accounted (no accelerator)"""
        mem = _vram.device_free()
        if mem is None:
            return None
        room = self.__dict__.setdefault("_draft_room", _vram.DraftRoom())
        growth = sum(_vram.lane_growth_bytes(self.pool.sess[x.sid], self._slot_target(x)) for x in self._lanes() if x.sid in self.pool.sess)
        return room, room.free(*mem), growth

    def _draft_lack(self):
        """bytes one verify row lacks (<= 0: it has them); None without an accelerator"""
        got = self._draft_terms()
        return None if got is None else got[0].lack(got[1], got[2])

    def _reclaim_dead(self) -> None:
        """graphs and records already dropped give their memory back: they sit in reference cycles until a collector pass, which a server that froze its
        startup heap reaches late (Muse NVFP4, RTX 3090: 1.6 GiB after a 2-user wave, and the 4-user wave after it decoded plain)"""
        gc.collect()
        self._empty_cache()
        self._reclaimed_gen = self._dead_gen
        self._reclaimed_cached = _vram.cached_bytes()

    def _admit_flush(self, short: float = 0) -> None:
        """tight-path admission flush: gc.collect() only when dead objects/evictions appeared; empty_cache() when the cache grew by `short` bytes or
        more over what the last one could not give back (at all, when no amount is named): that rest is not asked for again at every pass."""
        if self._reclaimed_gen != self._dead_gen:
            self._reclaim_dead()
            return
        cached = _vram.cached_bytes()
        prev = self.__dict__.get("_reclaimed_cached", -1)
        if cached < prev:
            self._reclaimed_cached = cached
        elif prev < 0 or (cached > prev and cached - prev >= short):
            self._empty_cache()
            self._reclaimed_cached = _vram.cached_bytes()

    def _draft_rows_reclaimed(self, capture: bool, want: int):
        """_draft_rows_free, short of `want` rows read again once what is dead is gone"""
        fit = self._draft_rows_free(capture)
        if fit is None or fit >= want:
            return fit
        self._reclaim_dead()
        return self._draft_rows_free(capture)

    def _drafter_room(self, spare=()) -> bool:
        """may one more lane hold a drafter? Asked when others are live; what is kept only for speed goes before the answer is no: the speculative
        graphs, then the idle single session and the kept ones (ensure_device_room). spare: sessions the lane being armed reads (its own, its
        drafter's clone source)"""
        if not self.act or self._draft_rows_reclaimed(False, 2 * (len(self.act) + 1)) != 0:
            return True
        self._free_spec_graphs()
        self._reclaim_dead()
        if self._draft_rows_free(False) != 0:
            return True
        if self._draft_lack() is None:
            return False
        return self.ensure_device_room(lambda: self._draft_rows_free(False) != 0, "drafter", spare={*spare, *self.act},
                                       worth=lambda got: 0 < self._draft_lack() <= got)

    def _init_slot_dr(self, sl: _Slot, cached: int = 0):
        """Attach & arm a per-slot MTP drafter for stepped BatchSpec when eligible (greedy or rejection-sampled, CUDA graph-safe, VRAM fits)."""
        sess = self.pool.sess.get(sl.sid)
        if sess is None:
            return
        prev = sess.pop("dr", None)                                   # clear stale drafter so _mark never pairs old seq with new taps
        src_sid = sess.pop("_dr_src", None)
        if not may_draft(sl.pick):
            return self._spec_off("sampled request and rejection-sampled spec is off")
        if self._head_only() and self._own_head(sl, sess, cached):
            return
        if self.pool.spec_head is None:
            return self._spec_off("no draft head bound to the batch (pool.spec_head is None: the pack has none this backend binds, or "
                                  "KYOJIN_SPEC_BATCH_MTP=0 disabled batched MTP drafts)")
        if not self.pool._batch_spec_ok():
            why = self.pool._batch_spec_why()
            return self._spec_off(why or "pool._batch_spec_ok() is False")
        ex = sess["ex"]
        from kyojin_core.spec.batch_spec import spec_fits_delta
        from kyojin_core.backends.cuda.graph_decode import reserve
        mk, _ = self.pool.spec_head
        ids, target = self._feed(sl.s), self._slot_target(sl)
        src_dr = None
        src = self.pool.sess.get(src_sid) if src_sid is not None else None
        if cached > 0 and prev is None:
            gs = sess.get("gspec")
            prev = gs.dr if gs is not None else None
        # size: the drafter the memory check counts; make() -> the one that is armed, take(dr) puts it at row `cached` (False: `refused`)
        size = None
        if cached > 0 and prev is not None and prev.slot_head and prev.can_reuse_prefix(ids, cached):
            size, make, take, refused = prev, lambda: prev, lambda dr: dr.reuse_prefix(ids, cached), "reuse_prefix refused the head KV store"
        elif cached > 0 and src is not None:
            src_dr = _session_drafter(src)
            if src_dr is not None and src_dr.can_reuse_prefix is not None and src_dr.can_reuse_prefix(ids, cached):
                size, make, take, refused = _fresh_dr(src_dr), mk, lambda dr: dr.clone_from(src_dr, ids, cached), "clone_from refused the head KV store"
            else:
                src_dr = None
        if size is None:                               # a fresh read, or a hit no kept context covers
            own = _gspec_dr(sess)                      # the session's own head: its captured draft graphs persist across requests (a new one is captured per request)
            size = own if (own is not None and own.slot_head) else mk()
            if cached > 0 and not (size.slot_head and size.cold_start):   # the hit is taken: cold or no drafter (the batch decodes plain)
                if src is not None:
                    return self._no_drafter("the clone source cannot continue from the cached prefix")
                why = ("no kept drafter on the slot's session" if prev is None else
                       "the kept drafter refuses the cached prefix: " + str(prev.reuse_refusal(ids, cached) if prev.reuse_refusal is not None else "?"))
                return self._no_drafter("no drafter to reuse or clone for the cached prefix: " + why)
            if not size.slot_head:
                return self._no_drafter("the head drafter has no batched interface")
            if cached > 0:                             # its context starts at the hit: shifted frame (cold_resume) or position-indexed at cached..
                bump_stat(self.stats, "pc_hit_cold_drafter")
            take_cold = (lambda dr: dr.cold_resume(ids, cached) or True) if (cached > 0 and getattr(size, "cold_resume", None) is not None) else (lambda dr: dr.reset(ids) or True)
            make, take, refused = lambda: size, take_cold, ""
        M = int((src_dr or size).depth) + 1                           # a clone source's size is a stand-in without a depth
        if not spec_fits_delta(self.pool.g, [(ex, target, size)], M - 1, held=self.pool.arena_holds(M)):
            return self._no_drafter("no VRAM for the armed slot (spec_fits_delta)")
        if not self._drafter_room(spare={sl.sid, src_sid}):
            return self._no_drafter("no device memory left to draft beside the live lanes")
        dr = make()
        if not take(dr):
            return self._no_drafter(refused)
        dr.ext = 0                                                    # no arm here: the per-row verify records (KDA S: ~1 GiB per GLM slot) are
        reserve(ex, min(self.ctx, target + M + 1))                    # allocated by the batched verify that needs them (_spec_plan), plain slots never hold them
        dr.reserve_rows(min(self.ctx, target + M + 2))
        if (attach := getattr(dr, "attach_trunk", None)) is not None:    # a drafter that reads its own session's K/V
            attach(ex)
        sl.dr = sess["dr"] = dr
        sl.hb = int(getattr(dr, "hb", 0) or 0)
        gs = sess.get("gspec")
        if gs is not None and dr is gs.dr:
            gs._hb = sl.hb

    def _lane_spill_retry(self, exc) -> bool:
        """the one lane ran out of device memory before its first token (the prefill): on a backend that can move routed experts to host memory the
        request starts over on the same session after the move (3 tries at most), at the head of the queue"""
        sl = next(iter(self.act.values()))
        s = sl.s
        if not (sl.keep and self._spill_retry_ok(s, exc)):
            return False
        traceback.clear_frames(exc.__traceback__)
        self.act.pop(sl.sid, None)
        self._reset_session()
        if not self._spill_more(s):
            self.act[sl.sid] = sl
            return False
        s.out.clear()
        with self.cv:
            self.q.appendleft(s)
            self.cv.notify_all()
        return True

    def _spill_retry_ok(self, s, exc) -> bool:
        """a lone request that ran out of device memory before its first token, on a backend that can still move routed experts to host memory:
        the warm-up cannot reach every transient (prefill attention against a long KV), so the request runs again after the move. 3 tries at most."""
        return is_oom(exc) and not s.n_gen and s.spill_tries < 3 and self.pool.be.can_spill_experts

    def _spill_more(self, s) -> bool:
        s.spill_tries += 1
        try:
            got = self.pool.be.spill_experts(1 << 30)
        except Exception as exc:                                       # noqa: BLE001
            self.log(f"graph engine: expert spill failed: {exc_summary(exc, 200)}")
            return False
        if got > 0:
            bump_stat(self.stats, "oom_spill")
            self.log(f"graph engine: request {s.sid} ({len(s.ids)} prompt tokens) ran out of device memory before its first token: "
                     f"{got / 2 ** 30:.2f} GiB of routed experts moved to host memory, request restarted")
        return got > 0

    def _reread(self, s, cached) -> bool:
        """read the prompt again from 0 on the speculative path instead of a plain decode from the single session's hit:
        only when its decoder drafts, its drafter cannot continue from `cached`, and the measured rates say it pays (PrefixPolicy.reread_pays,
        n = min(max_new, the mean generated length))."""
        gs = self.pool.decoder(self.sid)
        if gs.drafts and not self.pool.can_spec_prefix(self.sid, s.ids, cached):
            rf = gs.dr.reuse_refusal
            if rf is not None and not self._rf_said:
                self._rf_said = True
                print(f"[kyojin] spec prefix reuse refused at cached={cached}: {rf(list(s.ids), cached)} (decode of a prefix hit runs plain)", flush=True)
        if not gs.drafts or self.pool.can_spec_prefix(self.sid, s.ids, cached):
            return False
        if not self._bs_gates["adapt"].enabled():
            return True
        return self._reread_pays(s, cached)

    def _reread_pays(self, s, cached) -> bool:
        n = min(float(s.max_new), self.rates.get("gen") or float(s.max_new))
        return PrefixPolicy.reread_pays(cached, n, *(self.rates.get(k) for k in ("prefill", "spec", "plain")))

    # ------------------------------------------------------------------ batch tick
    def _vision_on(self, sid: int, s, cached: int):
        """the request now on session sid: an image prompt gets its VisionRun (graph.exec.Executor.vision: overlay / DeepStack / mrope ids of
        the prompt rows from `cached`); every request sets executor.rope_delta (the one field: the prompt's final delta, 0 for text) and
        the draft heads' (SessionPool.set_rope_delta)"""
        ex = self.pool.sess[sid]["ex"]
        lane_ops.set_vision(ex, s, cached)
        self.pool.set_rope_delta(sid, ex.vision.delta if ex.vision is not None else 0)

    def _finish(self, s, reason, extra=None):
        self._oom_hold = 0                                             # its memory is free: the queue is asked again
        self._spec_drop_key = self._pass_drop_key = self._solo_refused = None
        self._mark_dead()
        if len(self.act) <= 1 and not self.q:
            self._oom_extra = 0                                        # the wave that did not fit is over
        elif reason not in ("memory", "error"):                        # clean completions under load take the extra margin back
            self._oom_extra = max(0, self._oom_extra - OOM_EXTRA)
        sid = s.admit_sid
        ss = self.pool.sess.get(sid) if sid is not None else None
        if ss is not None and s.vl and ss["ex"].vision is not None:
            ss["ex"].vision = None                                      # its image rows are not pinned by a kept session; the next request sets its own delta
        super()._finish(s, reason, extra)

    # tick adapter (engine.tick.Tick runs the tick; these hooks run the pool forwards and keep the slot marks)
    def _read_again(self, fn, pk=None):                                # a token pick after the pass: run once more on a full card
        return _vram.again(fn, lambda: self._free_for_retry(), (pk,))

    def _mix_budget(self) -> int:
        return mix_budget(self.pool.be)

    def _mix_rows(self, dec: list, budget: int) -> int:
        # Unified chunked-prefill tick budget (HIP + CUDA): pack decode rows + concurrent prefill slices into ONE forward pass
        # so weights are read once and peak activation / GTT memory stays bounded (no 4x8K thrash or FIFO starvation).
        row_budget = self._long_gate.rows(budget, self._pass_budget()) if dec else self._pass_budget()
        rows = MIN_SLICE if self._small_slices else self._vram_rows(super()._mix_rows(dec, row_budget), len(dec))
        if dec:
            self._long_gate.asked = rows                              # a prompt is long by what a pass really reads
        return rows

    def _pass_budget(self) -> int:
        """prefill_budget of a mixed pass: once its bytes per row are measured they bound it, not a guess (8 prompts of 211 rows, 3 GiB free on a 24 GiB card:
        one pass of 1685 rows instead of 1024 + 661). A quarter more when that ends every prompt that waits: the few rows left would pay a pass of their own"""
        full = prefill_budget(self.pool.be, measured=self._row_bytes > 0)
        waiting = [sl for sl in self._lanes() if sl.nxt is None]
        left = sum(prompt_left(sl) for sl in waiting)
        if left > full:
            full = self._wide_pass(full, left, waiting[0])
        return left if full < left <= full + full // 4 else full

    def _wide_pass(self, rows: int, left: int, lane) -> int:
        """rows of a mixed pass when more prompt than `rows` waits: up to the first big rung (graph_spec.PF_BIG_RUNGS) where both the lone prompt's
        memory rule and the measured bytes of a row have room, else `rows`. A pass unpacks the weights once whatever it reads; how long it may hold
        the decoders stays scheduler.LongReadGate's (PASS_GAP_S)"""
        if self._row_bytes <= 0 or os.environ.get("KYOJIN_PREFILL_BUDGET"):     # no pass measured yet, or the rows were set by hand
            return rows
        from kyojin_core.spec.graph_spec import PF_BIG_RUNGS, prefill_big_chunk
        ex = (self.pool.sess.get(lane.sid) or {}).get("ex")
        end = max(len(sl.s.ids) for sl in self._lanes() if sl.nxt is None)  # the longest of the prompts the pass may read
        wide = min(PF_BIG_RUNGS[0], prefill_big_chunk(rows, left, be=self.pool.be, ex=ex, end=end))
        if wide <= rows or _caps.alloc_free_bytes() < _vram.VRAM_ROW_MARGIN_BYTES + self._step_base + wide * self._row_bytes:
            return rows                  # no room now: a larger pass must not make _vram_rows park a kept conversation
        return wide

    def _forward_mixed(self, dec: list, packed: list):
        self._encode_ahead(packed)
        if not packed and not dec:                                     # every lane of the pass ended on its image: nothing to run
            return None
        enc = self._enc is not None and bool(packed) and not dec
        now = getattr(self, "_clock_now", time.perf_counter) if enc else None
        t0 = now() if enc else 0.0
        try:
            res = super()._forward_mixed(dec, packed)
        except Exception as exc:                                       # noqa: BLE001
            # out of memory twice, states back in place: read the prompts in the smallest slices for a while instead of ending every request
            if getattr(exc, "lost", None):
                self._small_slices = SMALL_SLICE_PASSES                # the lost prompt is read again in pieces its ring can take back
            if not getattr(exc, "rewound", False) or getattr(exc, "lost", None) or sum(len(part) for _, part, _ in packed) <= MIN_SLICE:
                raise
            for ln, _, _ in packed:
                self._tap_marks(ln, ln.off, ln.off, [])                # the taps asked of this pass are not read
            self._small_slices = SMALL_SLICE_PASSES
            self._bump("mix_deferred")
            self.log("graph engine: a mixed pass ran out of device memory twice: prompts read in small slices")
            return None
        if res is not None and packed:
            self._enc_cedes = False                                    # a prompt slice ran: the tower gets the next turn
            if enc and self._enc is not None:
                self._encode_wait()
                self._enc_slice_s = max(0.0, now() - t0)
        if self._small_slices and res is not None:
            self._small_slices -= 1
        a0, after, marks = self._mixed_vg
        if after is not None:                                          # the rows' drafter taps go once each lane followed its slice: part of the peak, not growth.
            taps = sum(getattr(self.pool._last_taps.get(ln.sid), "nbytes", 0) for ln in (*dec, *(ln for ln, _, _ in packed)))      # Read as growth no pass was a
            self._mixed_vg = a0, (after[0] - taps, after[1]), marks    # sample (step_peak), and the rows stayed at the guess made before one (prefill_budget)
        return res

    def _forward_prefill(self, ln, part, on_chunk):
        enc = self._enc is not None
        now = getattr(self, "_clock_now", time.perf_counter) if enc else None
        t0 = now() if enc else 0.0
        row = super()._forward_prefill(ln, part, on_chunk)
        if row is not None:
            self._enc_cedes = False                                    # a prompt slice ran: the tower gets the next turn
            if enc and self._enc is not None:
                self._encode_wait()
                self._enc_slice_s = max(0.0, now() - t0)
        return row

    # ------------------------------------------------------------------ images: a vision tower block at a time
    ENCODE_QUANTUM_S = 0.15                                            # wall time per tower turn beside decoders (matches a prompt slice when nobody decodes)
    _enc = None                                                        # (lane, vision.base.Encode): the one encode in flight
    _enc_cedes = False                                                 # the tower took a turn: a waiting prompt gets the next slice
    _enc_asked = frozenset()                                           # queued requests (ids) the tower has already yielded for
    _enc_slice_s = 0.0                                                 # wall time of the last prompt slice while an encode was in flight

    def _encode_ahead(self, packed: list) -> None:
        """the images this pass reads are encoded before it starts (_encode_lane); a lane whose image fails leaves `packed`, so does one whose
        image is not there yet (it stays, and reads its slice later), the others go on"""
        packed[:] = [p for p in packed if self._encode_lane(p[0], len(p[1])) is Encoded.READY]

    def _encode_lane(self, ln, rows: int) -> Encoded:
        """the images the lane's next `rows` prompt rows cover, before its forward writes any state. A lone lane encodes them here; with anyone
        else to serve the tower goes one block now, then one a tick (_step_encode), and the answer is PENDING. Out of device memory is raised:
        the tower's transient costs no state, so the engine can act on it (_lane_preempt). Any other failure is this request's image (decode,
        preprocessing): its lane ends with the error, alone -> FAILED"""
        ctx = getattr(self.pool.sess[ln.sid]["ex"], "vision", None)
        if ctx is None or ctx.done:
            return Encoded.READY
        if self._enc is not None and self._enc[0] is ln:
            return Encoded.PENDING
        a, b = ctx.at, ctx.at + rows
        if self._enc is not None and uncached(ctx.spans, a, b):        # one encode at a time (the same picture twice: the second then hits);
            return Encoded.PENDING                                     # also for one the cache gave up: no second call of the tower meanwhile
        if todo := self._enc is None and uncached(ctx.spans, a, b, ln.encoded):
            if self._encode_owes():
                return Encoded.PENDING
            vision = todo[0].vision
            if _rt().accel():
                want = max(vision.transient_bytes(s.plan) for s in todo) + int(kv_budget.admit_margin(self._unified(), 0, 0))
                self.ensure_device_room(lambda: self._admit_room() >= want, "vision", spare={ln.sid}, graphs=True,
                                        say=lambda: f"vision encode needs {want / 2 ** 20:.0f} MiB, {self._admit_room() / 2 ** 20:.0f} MiB free")
            try:
                self._enc = ln, Encode(vision, [s.plan for s in todo])
            except Exception as exc:                                   # noqa: BLE001
                return self._encode_failed(ln, exc)
            if (got := self._encode_run()) is not Encoded.READY:
                return got
        try:
            prepare_spans(ctx.spans, a, b)                             # every image of the piece, then ONE release of the tower
        except Exception as exc:                                       # noqa: BLE001
            return self._encode_failed(ln, exc)
        ln.encoded.update(s.plan for s in ctx.spans if s.start < b and s.end > a)
        return Encoded.READY

    def _encode_run(self) -> Encoded:
        """step the encode in flight: to its end while its lane is alone, else for up to _encode_quantum() before yielding"""
        ln, job = self._enc
        now = getattr(self, "_clock_now", time.perf_counter)
        self._round_end = None                                         # the next decode round is not priced with the tower's time
        spent = 0.0
        while True:
            t0 = now()
            try:
                done = job.step()
                self._encode_wait()                                    # run, not only queued: else a lone image queues every block before a newcomer is seen
            except Exception as exc:                                   # noqa: BLE001
                job.close()                                            # (a failed step closed it already, a failed wait did not)
                self._enc = None
                self._enc_asked = frozenset()
                self._enc_slice_s = 0.0
                return self._encode_failed(ln, exc)
            dt = max(0.0, now() - t0)
            spent += dt
            if self._decoding():
                self._encode_charge(dt)
            if done:
                self._enc = None
                self._enc_asked = frozenset()
                self._enc_slice_s = 0.0
                ln.encoded.update(job.plans)
                return Encoded.READY
            if self._encode_yields(ln, spent):
                self._enc_cedes = True
                return Encoded.PENDING

    def _encode_failed(self, ln, exc) -> Encoded:
        if is_oom(exc):
            exc.rewound = True
            raise exc
        s = ln.s
        end = self._err(s, exc)
        self.lane_store_for(ln).abandon(ln, s, False)                  # off the active set, its half-read state not kept
        self._finish(s, *end)
        return Encoded.FAILED

    def _encode_quantum(self) -> float:
        """wall time one tower turn may take before yielding: ENCODE_QUANTUM_S beside decoders (bounds their pause), or the last prompt slice
        when nobody decodes (1:1 wall-time share with a long prompt)"""
        q = self.ENCODE_QUANTUM_S
        if q <= 0.0 or self._decoding():
            return q
        return max(q, self._enc_slice_s)

    def _encode_yields(self, ln, spent: float = 0.0) -> bool:
        """asked after every block: cancel, stop, or a queued newcomer yields at once; other active lanes take their turn once the quantum is spent"""
        if self._stop or ln.s.handle.cancelled.is_set():
            return True
        waits = [id(r) for r in list(self.q)] if len(self.act) < self.nslots else []
        if any(r not in self._enc_asked for r in waits):               # once per newcomer: one that admission holds back must not cut every turn
            self._enc_asked = frozenset(waits)
            return True
        return (len(self.act) > 1 or bool(waits)) and spent + 1e-9 >= self._encode_quantum()

    def _decoding(self) -> bool:
        return any(ln.nxt is not None for ln in self._lanes())

    def _encode_wait(self) -> None:
        """the block just queued is done: company is looked for, and the time charged, at the device's pace"""
        if _rt().accel():
            _rt().synchronize()

    def _encode_charge(self, dt: float) -> None:
        """a block's wall time is a prompt slice's: owed to the lanes that decode (scheduler.PrefillShareGate)"""
        for gate in (self._pf_gate, self._long_gate):
            if gate is not None:
                gate.charge(dt)

    def _encode_owes(self) -> bool:
        """the decoders have their share to take before the next block"""
        return self._pf_gate is not None and self._pf_gate.pf_debt > 0.0 and self._decoding()

    def _step_encode(self):
        """the head of a tick: the encode in flight goes one block on (to its end when its lane is alone by now)"""
        if self._enc is None:
            return
        ln = self._enc[0]
        if self._stop or ln.s.handle.cancelled.is_set():
            return                                                     # its lane leaves, the encode with it
        if self._step_in_flight() and self._decoding():
            return                                                     # the launched decode step is read first
        if self._encode_owes():
            return
        if self._enc_cedes and any(x is not ln and x.nxt is None and not self._needs_tower(x) for x in self._lanes()):
            self._enc_cedes = False                                    # it takes turns with the prompts: one slice each
            return
        vision = self._enc[1].vision
        if self._encode_run() is Encoded.READY:
            vision.release()                                           # no forward follows at once: the tower does not wait for one

    def _runnable(self, pres: list) -> list:
        """without the lanes the tower holds up: the one whose images are in it (_step_encode reads it) and those whose next chunk needs it"""
        if self._enc is None:
            return pres
        return [ln for ln in pres if ln is not self._enc[0] and not self._needs_tower(ln)]

    def _needs_tower(self, ln) -> bool:
        ctx = getattr(self.pool.sess[ln.sid]["ex"], "vision", None)
        if ctx is None or ctx.done:
            return False
        rows = self._prefill_end(ln, self._mix_budget()) - ln.off
        return bool(uncached(ctx.spans, ctx.at, ctx.at + rows))

    def _encode_reserved(self) -> int:
        """device bytes the encode in flight may still take: not for admission to hand out between two of its blocks"""
        return 0 if self._enc is None else self._enc[1].reserved

    def _encode_abort(self) -> None:
        """the encode in flight is dropped: its generator, tensors, reservation and tower memory go, nothing half made is cached"""
        if self._enc is not None:
            job, self._enc = self._enc[1], None
            self._enc_asked = frozenset()
            self._enc_slice_s = 0.0
            job.close()

    def _lanes_changed(self, lanes) -> None:
        """every way a lane leaves (done, cancelled, preempted, restarted, server stop) goes through the lane set: its encode goes with it"""
        if self._enc is not None and all(ln is not self._enc[0] for ln in lanes.snapshot()):
            self._encode_abort()

    def _lone_rows(self, budget: int) -> int:
        return prefill_budget(self.pool.be) if budget > 0 else PREFILL_CHUNK   # lone prefiller (or no mixed budget: legacy alternating)

    def _lone_chunk(self, pre, rows: int) -> int:
        # the lone prefiller keeps the solo plan of the single-session path (graph_spec.solo_prefill_chunk): the default chunk of this backend/prompt
        # (served profile chunk, raw GGUF-MoE VRAM-sized 8192/4096 rows, fixed rows, tight-VRAM rule) and then the big-chunk rule (Q27 RTX 32K lone:
        # 4096 -> 8192 rows; Inkling2-Mini GGUF MoE RTX 8K lone: 2048 -> raw_moe_chunk rows)
        try:
            from kyojin_core.spec.graph_spec import solo_prefill_chunk
            sess = self.pool.sess.get(pre.sid) or {}
            n = len(pre.s.ids)
            self._read_room(prompt_left(pre), pre.sid)
            return int(solo_prefill_chunk(self.pool.be, n, prompt_left(pre), ex=sess.get("ex")))
        except Exception:                                               # noqa: BLE001  (the base rows still apply)
            return rows

    def _read_room(self, rows: int, sid) -> None:
        """a lone prompt the plan would split takes the room of kept sessions when they hold what it lacks, as a cut mixed pass does (_vram_rows):
        every split pays a pass's fixed cost again"""
        spare = {sid, self.sid}
        if not (_rt().accel() and (held := self._copy_gain(self._parkable(spare)))):
            return
        if need := self._full_pass(rows, rows, self._admit_room() + held):
            self.ensure_device_room(lambda: self._admit_room() >= need, "read", spare=spare, worth=lambda got: need - self._admit_room() <= self._copy_gain(got))

    def _lane_taps(self, sl):
        return self.pool._last_taps.pop(sl.sid, None)

    def _drafter_lost(self, sl):
        self.pool.sess[sl.sid].pop("dr", None)

    def _mixed_end(self, dec: list, packed: list):
        a0, after, marks = self._mixed_vg
        self._vram_end(a0, sum(len(part) for _, part, _ in packed) + len(dec), after, marks)
        super()._mixed_end(dec, packed)

    def _head_owes(self, ar) -> float:
        """bytes the draft heads still take next to the arena: each planned lane's head KV up to the served context (an arena head too: its
        sessions keep their own stores), and for a head the arena cannot serve its own captured graphs (measured by a drafted round of this
        engine, else DraftRoom's prior)."""
        held = {id(d): d for s in self.pool.sess.values() if getattr(d := _session_drafter(s), "slot_head", False)}
        if not held:
            return 0.0
        drs = list(held.values())
        mtp, why, _ = arena_draft_refusal(drs[:1], self.pool.dev)
        why = why or ar.rows_refusal(int(getattr(drs[0], "depth", None) or 3) + 1)
        if why is None and not mtp:                                    # a drafter that reads the target's K/V, or keeps a window
            return 0.0
        from kyojin_core.spec.heads.mtp_gqa import head_kv_growth
        per_tok = getattr(drs[0], "kv_bytes_per_token", None)
        per_lane = float(per_tok() if per_tok is not None else 0) * ar.max_ctx
        kv = lanes_owe(self.nslots, per_lane, [per_lane - head_kv_growth(d, ar.max_ctx) for d in drs])
        if why is None:
            return kv
        room = self.__dict__.get("_draft_room")
        graph = _vram.DraftRoom.CAPTURE_PRIOR if room is None or room.capture is None else room.capture
        captured = sum(1 for s in self.pool.sess.values() if getattr(s.get("gspec"), "_vg", None))
        return kv + graph * max(0, self.nslots - captured)

    def _arena_early(self, pre, part):
        """slot arena, fit-planned: a session joins the arena as soon as its prompt is fed (not at its first decode round), so the pool is built when the server
        holds the fewest sessions and each session's own full-context KV is freed right away: memory = the pool, not the pool + every waiting session's KV."""
        pool = self.pool
        self._arena_refused()                                          # lifts a refusal whose wait is over
        if pool.__dict__.get("arena_plain_off") or not _arena_enabled() or self.nslots < 2:
            return
        try:
            if pre.off + len(part) < len(self._feed(pre.s)):
                return                                                # more chunks to come: the prefill graphs of the session's own state stay valid until the prompt is in
            if not (self.q or any(sid != pre.sid for sid in self.act)):
                return                                                # alone: nobody to share a graph with (SessionPool.arena_outside)
            ar = pool.arena_get([pre.sid])
            if ar is None:
                return
            pool.arena_seat(ar, pre.sid)
        except Exception as e:                                        # noqa: BLE001  (the round-time adoption is still there)
            print(f"[arena] early adoption skipped ({type(e).__name__}: {e})", flush=True)

    def _warm_wave(self) -> None:
        super()._warm_wave()
        self._arena_hand_back()

    def _arena_hand_back(self) -> None:
        """the warm wave took the solo session into the slot arena, which dropped its decoder's captured graphs: a lone client would capture them again, one
        row count at a time, inside its requests. Its state goes back to it and its decoder is warmed once more (the arena's own graphs stay)."""
        ar = self.pool.__dict__.get("_arena")
        sess = self.pool.sess.get(self.sid) or {}
        gs = sess.get("gspec")
        if ar is None or self.sid not in ar.views or gs is None or not gs.drafts:
            return
        try:
            ar.evict(self.sid, sess["ex"])
            gs.warmup(self.warm_ids, extra=self.reserve_ahead)
            self._warm_reply()
            self._forget_costs()
        except Exception as e:                                        # noqa: BLE001  (a warm-up extra: the first requests capture instead)
            self.log(f"[arena] solo re-warm skipped ({type(e).__name__}: {e})")

    def _drop_batch_graphs(self, sid) -> None:
        """a lone lane leaves the batched path: its records and the batch row-group graphs are freed, but for the small ones of a wide batch (group_graphs)"""
        self._drop_bs()
        self.pool._bg = self.pool.group_graphs([(sid,)])
        self.pool.__dict__.pop("_mg", None)

    def _wait_prompts(self):
        _rt().synchronize()                                            # the prompt pass is not part of the price of the drafted round that follows
        self._bump("spec_beside_prompt")

    def _spec_drop(self):
        if self._bs is not None:
            sids = self._bs["sids"]
            self._drop_bs()
            for sid in sids:
                self._disarm(sid)

    def _spec_plain(self, dec: list):
        """a plain round keeps the batched verify / draft graphs and their records while the next drafted round of these lanes can replay them: the
        same sessions, executors, drafters and arena generation. A buffer a plain round replaces (KV growth, score window) is part of each graph's
        capture key: that graph captures again by itself. No memory query here (milliseconds a tick): they are given back where memory is taken
        (admission: _drop_spec_for_admit; out of memory: _free_for_retry; a drafted round without room: spec_plan)"""
        bs = self._bs
        if bs is None:
            return
        if self._spec_held(dec, bs):
            self._spec_idle = True
            self.pool.arena_plain_off = False                          # the plain round runs where it did without these graphs (the slot arena, when on)
            bump_stat(self.stats, "batch_spec_kept")
        else:
            self._spec_drop()

    def _spec_held(self, dec: list, bs: dict) -> bool:
        sids = tuple(sl.sid for sl in dec)
        owners = [*bs["execs"], *(getattr(dr, "ex", None) for dr in bs["drs"])]
        if any(st is not None and not isinstance(st, dict) for ex in owners for st in getattr(ex, "state", {}).values()):
            return False                                               # its buffers are in no capture key (graph_decode_ops.state_caps)
        if bs["sids"] != sids or bs.get("arena_gen") != getattr(self.pool, "_arena_gen", 0):
            return False
        if any(ex is not self.pool.sess[sid]["ex"] for ex, sid in zip(bs["execs"], sids)):
            return False
        return all(dr is (sl.dr if _slot_can_draft(sl) else None) for dr, sl in zip(bs["drs"], dec))

    def _can_batch_spec(self, dec: list) -> bool:
        if not spec_lane_cap_ok(len(dec), max_lanes=self.pool._batch_spec_maxn()):   # the lone lane drafts too (as the single-session path did)
            return False
        if not self._batch_spec_ready():
            return False
        drs = [sl.dr for sl in dec if may_draft(sl.pick) and sl.dr is not None and sl.dr.slot_head]
        if not drs:
            return False
        M = int(drs[0].depth) + 1
        for sl in dec:                                                 # a lane without a drafter takes one row: it stops nobody
            if sl.dr is not None and self.pool.sess[sl.sid]["pos"] + M > self.pool.max_ctx:
                return False
        from kyojin_core.spec.batch_spec import spec_kmax, spec_rows_cap
        if spec_kmax(len(dec), M - 1, spec_rows_cap(self.pool.be)) < 1:   # N x 2 verify rows already past the backend's fast rows: plain
            bump_stat(self.stats, "batch_spec_rows_cap")
            return False
        return True

    def _past_spec_bound(self, dec: list, rows: int) -> bool:
        """SPEC_MAX_CTX (graph_spec.spec_ctx_bound): a verify round whose rows would pass the verified context runs plain instead."""
        from kyojin_core.spec.graph_spec import spec_ctx_bound
        bound = spec_ctx_bound()
        if not bound:
            return False
        ctx_of = lambda sl: int(self.pool.sess[sl.sid].get("pos", len(sl.s.ids))) + rows
        past = [sl for sl in dec if ctx_of(sl) > bound]
        if not past:
            return False
        said = self.__dict__.setdefault("_spec_off_said", set())        # one line + one count per request
        for sl in past:
            if id(sl.s) not in said:
                said.add(id(sl.s))
                bump_stat(self.stats, "spec_ctx_off")
                print(f"[kyojin] spec off: ctx {ctx_of(sl)} > verified {bound} (SPEC_MAX_CTX; 0 = no bound)", flush=True)
        if len(said) > 4096:
            said.clear()
        return True

    def _drop_arena_graphs(self, keep=None, *, plain: bool = True) -> None:
        """the captured slot-arena graphs of every row bucket but `keep` go (verify, head draft, and plain when `plain=True`): a later round of that bucket captures its own again"""
        held = [k for b, k in self.__dict__.get("_abk", {}).items() if b != keep]
        plain_g = (self.pool.__dict__.get("_ag") or {}) if plain else {}
        gone = [b for b in plain_g if b != keep]
        if not gone and not any(k["vg"] or k["bd"] for k in held):
            return
        for k in held:
            k["vg"].clear()
            k["bd"] = None
        for b in gone:
            del plain_g[b]
        self._mark_dead()
        self._empty_cache()

    def _arena_refused(self) -> bool:
        """is the arena latched off? A transient refusal is lifted when its wait is over or the device got memory back; a structural one stays"""
        if self.__dict__.get("_abad") is None:
            return False
        retry = self.__dict__.get("_abad_retry")
        if retry is None or (time.monotonic() < retry[0] and sum(_vram.device_free() or ()) - retry[1] < _vram.VRAM_ROW_MARGIN_BYTES):
            return True
        self._abad = self._abad_retry = None
        self.pool.arena_plain_off = False
        if getattr(self.__dict__.get("_ha"), "why", None):
            self._ha = None
        ar = self.pool.__dict__.get("_arena")
        if getattr(ar, "off_transient", False):
            ar.off_why, ar.off_transient = None, False
        return False

    def _arena_bs(self, dec, sids, M, depth):
        """KYOJIN_SLOT_ARENA=1: the verify / draft / plain graphs of a speculative round over the slot arena (graph/arena.py, HeadArena): ONE graph per row bucket, any session
        subset, so a join / leave never rebuilds or waits (the per-set path's 0.3-0.5 s set-wait + 0.3 s rebuild at every 4 -> 2 -> 1). Returns the round's `bs` or None (per-set path)."""
        from kyojin_core.graph.arena import spec_enabled as arena_spec
        if not _arena_enabled() or not arena_spec() or self._arena_refused():
            return None
        pool = self.pool
        N = len(dec)
        if N > pool.max_sessions or pool.arena_outside(sids):
            return None
        from kyojin_core.backends.cuda.graph_decode import ArenaGraphDecode
        from kyojin_core.graph.arena import margin_gib
        from kyojin_core.spec.heads.mtp_gqa import BatchMTPDraft, HeadArena

        def bad(why, transient=False, plain=False):                  # plain: the head alone is out, the target's plain steps stay on the arena
            self._abad = why
            if transient:                                             # memory or no free slot: asked again after a wait, or once memory came back
                fails = self.__dict__.get("_abad_fails", 0)
                wait = min(ARENA_RETRY_S * 2 ** min(fails, 16), ARENA_RETRY_MAX_S)
                self._abad_fails = fails + 1
                self._abad_retry = (time.monotonic() + wait, sum(_vram.device_free() or ()))
            if not plain:
                pool.arena_plain_off = True                           # speculation stays on the per-set graphs, and so do the plain steps (no half-arena)
            self.stats["arena_spec_off"] = why
            print(f"[arena] speculative rounds: per-set graphs ({why})", flush=True)
            return None
        live = [sl for sl in dec if may_draft(getattr(sl, "pick", None)) and sl.dr is not None and getattr(sl.dr, "slot_head", True)]
        if not live:
            return None
        cls = batch_draft_for([sl.dr for sl in live])
        d0 = live[0].dr
        ha = self.__dict__.get("_ha")
        mtp, why, plain = arena_draft_refusal([sl.dr for sl in live], pool.dev)
        if why and (not plain or ha is None):                          # no arena draft for this head: decided before any session is adopted for the round
            return bad(why, plain=plain)
        if pool.arena_rows is None and pool.__dict__.get("_arena") is None:
            pool.arena_rows = M                                       # the arena is created by this round: armed for its verify rows
        ar = pool.arena_get(sids)
        if pool.arena_rows != M:                                      # say why: the arena is off, or refused these verify rows (planned with one-row slots)
            held = pool.__dict__.get("_arena")
            why = held and (held.off_why or (refusal(M) if (refusal := getattr(held, "rows_refusal", None)) else None))
            return bad(why or f"arena rows {pool.arena_rows or 1} != verify rows {M}")
        if ar is None:
            held = pool.__dict__.get("_arena")
            if held is not None and held.off_why is None:
                return None                                           # a row past a hook's position bound: this round runs on the per-set graphs
            return bad(held and held.off_why or "slot arena off", getattr(held, "off_transient", False))
        execs = [pool.sess[s]["ex"] for s in sids]
        fresh = [s for s, ex in zip(sids, execs) if not ar.ready(s, ex)]
        if fresh:
            from kyojin_core.spec.batch_spec import spec_fits_delta
            if not spec_fits_delta(pool.g, [(pool.sess[sl.sid]["ex"], self._slot_target(sl), sl.dr) for sl in dec if sl.sid in fresh], depth,
                                   held=ar.fixed):                        # the slots hold their recurrent state and records: only their stores and heads grow
                return self._no_fit(sids)
            self._bs = None                                           # graphs captured on the sessions' old state tensors are stale as soon as one is adopted
            self._clear_batch_graphs()
            pool._gd1 = None
            for s in sids:
                if s in fresh and not pool.arena_seat(ar, s):
                    return bad(ar.off_why or f"session {s} not adoptable (state shape / cap / history depth)",
                                   getattr(ar, "off_transient", False) or not getattr(ar, "free", True))
        if mtp and ha is None:
            m0 = d0.m
            ha = self._ha = HeadArena(ar.S, m0.nkv, m0.hd, pool.dev)
            if ha.why:
                return bad(ha.why, True)
        if mtp:
            ar.beside = ha.stores                                    # a slot given back drops its head store too
        for sl in live:
            sl.dr.ext, sl.dr.depth = 0, depth
            if mtp and not ha.ready(ar.slot[sl.sid], sl.dr.m) and not ha.adopt(ar.slot[sl.sid], sl.dr.m):
                return bad(f"head KV of session {sl.sid} not adoptable (packed / mrope store)")
        B = pool.arena_bucket(N)
        bk = self.__dict__.setdefault("_abk", {}).setdefault(B, {"vg": {}, "bd": None, "bp": None, "lh": {}})
        slots = [ar.slot[s] for s in sids]
        deltas = [int(e.rope_delta) for e in execs]

        class _AView:                                                 # an arena graph as the per-set graph of THIS round's sessions
            def __init__(self, ag, rows):
                self.ag, self.n = ag, len(execs) * rows
                ag.rows_meta = (execs, slots, deltas)

            def run(self, toks, poss, ks=None):
                if ks is None:
                    return self.ag.run(toks, poss)[:self.n]
                self.n = sum(ks) + len(ks)                            # flat rows: every session's own, then the spare ones
                return self.ag.run(toks, poss, ks=ks)[:self.n]

            def outputs(self):
                return {k: v[:self.n] for k, v in self.ag.outputs().items()}

            def __getattr__(self, k):
                return getattr(self.ag, k)                         # duck: proxy of the arena graph (its own attributes, whatever the graph class)

        def graph(rows, total=None):
            ag = bk["vg"].get((rows, total))
            if ag is None:
                from kyojin_core.spec.state_iface import verify_pass
                if not mtp and _caps.alloc_free_bytes() < margin_gib(pool.plan_ctx) * 2 ** 30:      # a card this full holds one bucket's graphs, not every bucket's
                    self._drop_arena_graphs(keep=B)
                ag = bk["vg"][rows, total] = ArenaGraphDecode(execs[0], ar, B, warmups=1, rows=rows, wrap=verify_pass if rows > 1 else None, total=total)
                print(f"[arena] spec bucket {B} rows {total or B * rows} graph (slots in use {len(ar.slot)})", flush=True)
            return _AView(ag, rows)

        abk = self.__dict__["_abk"]

        def head_graph(b):
            k = abk.setdefault(b, {"vg": {}, "bd": None, "bp": None, "lh": {}})
            if k["bd"] is None:
                k["bd"] = BatchMTPDraft([d0], warmups=1, arena=ha, bucket=b)
            return k["bd"]

        class _ADraft:
            SUBSET = True                                             # any sessions of the arena, over the bucket that holds them

            def __init__(self):
                self.gf, self.took = head_graph(B).gf, None

            def run(self, pend, who=None):
                who = range(N) if who is None else who
                ad = head_graph(min(pool.arena_bucket(len(who)), B))
                if ad.gf is not self.gf and self.took is not None:
                    self.took(ad.gf)
                return ad.run(pend, [dec[i].dr for i in who], [slots[i] for i in who])
        lh = bk["lh"].get(N)
        if lh is None:
            dev = str(pool.dev or "cuda")
            lh = bk["lh"][N] = _rt().token_slots(N, dev)
        drs_all = [sl.dr if (may_draft(getattr(sl, "pick", None)) and sl.dr is not None and getattr(sl.dr, "slot_head", True)) else None for sl in dec]
        pool.arena_plain_off = False                                   # the round is on the arena: the plain steps are too (a dropped per-set runner held them off)
        return {"sids": tuple(sids), "execs": execs, "drs": drs_all, "bp": None,
                "bd": _ADraft() if mtp else cls(drs_all, warmups=1), "last": lh[0], "hl": lh[1],
                "mk_view": graph, "lanes": B, "held": bk["vg"], "arena": True}

    # ------------------------------------------------------------------ errors (the record and the failed step are Engine's)
    def _on_oom(self):
        from kyojin_core.spec.graph_spec import _oom_plain        # one OOM is enough: this engine's sessions finish the run in plain rounds
        self.stats.setdefault("spec_vram_off", 0)
        self._drop_arena_graphs()                                   # held across session sets: nothing else gives them back
        for sess in self.pool.sess.values():
            gs = sess.get("gspec") if isinstance(sess, dict) else None
            if gs is not None and not gs.vram_off:
                _oom_plain(gs, "request OOM")
                self.stats["spec_vram_off"] += 1
        self._oom_seen += 1
        self._rearm_wait = 1 << min(self._oom_seen, 6)

    def _rearm_spec(self) -> None:
        """a request ended: sessions an OOM moved to plain rounds draft again once the card has room for the head's graphs. Each further OOM
        doubles the number of finished requests to wait first (64 at most)."""
        if self._rearm_wait > 0:
            self._rearm_wait -= 1
            return
        off = [gs for sid, sess in self.pool.sess.items() if sid not in self.act and (gs := sess.get("gspec")) is not None and getattr(gs, "oom_off", False)]
        if not off:
            return
        from kyojin_core.spec.binder import size_need_gib
        if _rt().mem_info()[0] + _vram.cached_bytes() < size_need_gib() * 2 ** 30:
            return
        for gs in off:
            gs.vram_off = gs.oom_off = False
        self._bump("spec_vram_rearm")

    def vision_reclaim(self):
        """an image encode ran out of device memory: each step gives one more thing kept only for speed back, the encode runs again after it"""
        self._free_retained_cache()
        yield
        if self.headroom is not None and self.headroom.held:
            self.headroom.release()                                    # the next tick holds it again
            self._free_retained_cache()
            yield
        while self._evict_victim():
            self._free_retained_cache()
            self._bump("vision_drop_kept")
            yield
        self._free_spec_graphs()
        self._free_retained_cache()
        yield

    def _free_retained_cache(self) -> None:
        gc.collect()
        self._empty_cache()

    def _retry_failed(self, exc) -> bool:
        self._free_retained()
        if len(self.act) == 1 and not next(iter(self.act.values())).s.n_gen:
            return self._lane_spill_retry(exc) or self._lane_restart(exc)
        return self._lane_preempt(exc)

    def _lane_preempt(self, exc) -> bool:
        """out of memory with nothing kept left to give up. A reply that has begun goes on where its state could be put back: prompts with no token out go back to the head of the
        queue, and no more lanes than the ones left (one less than before) run until one ends. With the states put back (`rewound`:
        batch_vram.retry_on_oom, or an image encode, which writes no state) the sessions that could not come back (`lost`) leave, else the newest
        prompt; with no prompt to send back every lane stays and the step runs again (OOM_AGAIN times in a row, then the error ends them).
        Not rewound: the states may be half written, and only a step where no lane has a token out yet can be saved: all of them start again.
        A reply is still ended by an error: a recurrent state at a decode step with VRAM_ROW_MARGIN_BYTES free or more (not copied ahead), a state nothing
        can copy, a token pick that fails twice, the OOM_AGAIN + 1st step in a row out of memory.
        The card holds fewer long prompts than the slots, and failing them all lost every conversation's state, each then read again from 0."""
        if not is_oom(exc):
            return False
        lanes = list(self.act.values())
        fresh = [sl for sl in lanes if not sl.s.n_gen]
        rewound = getattr(exc, "rewound", False)
        lost = [sl for sl in lanes if any((self.pool.sess.get(sl.sid) or {}).get("ex") is ex for ex in getattr(exc, "lost", None) or ())]
        if any(sl.s.n_gen for sl in lost):
            return False                                               # a reply whose state is gone
        victims = (lost or fresh[-1:]) if rewound else fresh if len(fresh) == len(lanes) else []
        if not lanes or not victims and (not rewound or self._oom_again >= OOM_AGAIN):
            return False
        if self.cur is not None and all(self.cur is not sl.s for sl in lanes):
            return False                                               # the request that failed is no lane: it ends
        e = exc
        while e is not None:                                           # the failed pass's tensors are held by the frames of the error
            traceback.clear_frames(e.__traceback__)
            e = e.__context__
        for sl in lanes:
            self._tap_marks(sl, sl.off, sl.off, [])                    # the taps asked of the failed pass are not read
        self._oom_hold = max(1, len(lanes) - 1)
        self._oom_extra = min(OOM_EXTRA_MAX, self._oom_extra + OOM_EXTRA)   # the estimate that let them in was short by something
        if not victims:
            self._oom_again += 1
            self._on_oom()                                             # drafts and their graphs go: these lanes go on plain
            self._bump("oom_again")
            self.log(f"graph engine: out of device memory with {len(lanes)} replies in flight: the step runs again")
        for sl in reversed(victims):
            self.act.pop(sl.sid)
            if rewound and sl not in lost:                             # clean states: what the session held goes to host RAM, read back at its turn
                sess = self.pool.sess.get(sl.sid) or {}
                self._park_evicted([sl.sid, list(sl.s.ids)[:int(sess.get("pos") or 0)]])
            if sl.sid == self.sid:
                self._reset_session()
            else:
                self.pool.close(sl.sid)
            sl.s.out.clear()
            self._bump("oom_preempt")
            self.log(f"graph engine: out of device memory with {len(lanes)} requests in flight: request {sl.s.sid} ({len(sl.s.ids)} prompt tokens) waits for one to end")
            with self.cv:
                self.q.appendleft(sl.s)
                self.cv.notify_all()
        self._empty_cache()
        return True

    def _lane_restart(self, exc) -> bool:
        """the one lane ran out of device memory before its first token, and what the engine only kept is gone since (_free_retained): the request
        starts over on an empty session, once, at the head of the queue"""
        sl = next(iter(self.act.values()))
        s = sl.s
        if not is_oom(exc) or s.n_gen or s.oom_restarted or self.cur not in (None, s):
            return False
        s.oom_restarted = True
        e = exc
        while e is not None:                                           # the failed pass's tensors are held by the frames of the error
            traceback.clear_frames(e.__traceback__)
            e = e.__context__
        self.act.pop(sl.sid, None)
        if not sl.keep:
            self.pool.close(sl.sid)
        self._reset_session()
        s.out.clear()
        self._bump("oom_restart")
        self.log(f"graph engine: request {s.sid} ({len(s.ids)} prompt tokens) ran out of device memory before its first token: kept state dropped, request restarted")
        with self.cv:
            self.q.appendleft(s)
            self.cv.notify_all()
        return True

    _flying = None                                                     # (lanes, device tokens, their read) of the decode step launched before the last one was read

    def _step_in_flight(self) -> bool:
        return self._flying is not None

    def _release_lane(self, sl):
        self._flying = None                                          # every lane goes: nobody reads it
        self._mark_dead()
        if not sl.keep:                                              # the kept (single) session is reset by _recover
            self.pool.close(sl.sid)

