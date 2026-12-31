# SPDX-License-Identifier: MIT
"""Engine: THE serving engine class (STRUCTURAL-B): one implementation for the torch engine (server/batch_engine.BatchGraphEngine) and the
MLX one (server/mlx_engine.MlxEngine); a backend subclass supplies its tensor work and the held-state hooks.
Request side: A request is checked and becomes a Session in the FIFO queue `q` (guarded by `cv`); the engine
thread pops it. Also here: stop / wake (a cancelled request still queued ends at once), the /slots actions run on the engine thread between
two requests (run_exclusive), the shutdown drain, and the one terminal event of a request (_finish). The engine keeps what is its own:
how it serves the popped requests (its run loop) and where a prompt may be cut for prefix snapshots (_cuts)."""
from __future__ import annotations

import collections
import contextlib
import os
import sys
import threading
import time
import traceback

from kyojin_core.server import gemm_idle
from kyojin_core.server.api import ContextOverflow, Sampling
from kyojin_core.server.engine_hooks import EngineHooks

from kyojin_core import settings
from kyojin_core._env import env_int
from kyojin_core.engine import host_thread
from kyojin_core.engine.handover import Handover
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.lanes import fail_end, is_oom
from kyojin_core.engine.request import Handle, Session, mrope_of
from kyojin_core.engine.scheduler import prompt_rows_read
from kyojin_core.engine.warm_idle import QUIET_S, IdleWarm


FORK_RECENT = 32                                                       # earlier prompts a new one is compared with (fork point learning), at least
FORK_RECENT_PER_SLOT = 4                                               # ... and this many per slot


def _ema(old, new, a=0.3):
    return float(new) if old is None else (1 - a) * float(old) + a * float(new)


def read_memory(mx, free_fn, cache_gb, cache_default, active_fail=None) -> tuple:
    """(active bytes, free bytes or None, buffer-cache limit bytes) read after the allocator cache is cleared: the one memory reading of the
    MLX context plan and of the slot / snapshot plan. No torch import."""
    rt = get_runtime("mlx")
    try:
        rt.empty_cache()                                               # reclaim dead allocator temporaries before measuring room
    except Exception:                                                  # noqa: BLE001
        pass
    try:
        active = int(rt.active_bytes())
    except Exception:                                                  # noqa: BLE001
        active = active_fail
    try:
        free = free_fn(mx)
    except Exception:                                                  # noqa: BLE001
        free = None
    return active, free, int(float(cache_gb) * 2 ** 30) if cache_gb else cache_default()


def batch_min() -> int:
    """requests alive at once before the torch engine batches (plain rows, no draft) whatever the rates say; below it a lone request that
    drafts keeps its path unless two batched lanes are measured as fast or the queued one has waited handover.WAIT_MAX_S (engine/handover.py;
    Engine._company). KYOJIN_BATCH_MIN set: that count alone decides. Default 3"""
    return env_int("KYOJIN_BATCH_MIN", 3, lo=1)


GATHER_S, GATHER_QUIET_S = 0.030, 0.002                                # an idle engine's wait for the requests that arrive with the first one (_gather)
IDLE_BEAT_S, KEEP_WARM_S = 0.5, 600.0                                  # an idle engine calls _idle_beat this often, for this long after its last request
DISK_IDLE_FLUSH_S = 30.0                                               # flush dirty resident leaves to kv-disk after this many seconds of engine idle (KYOJIN_KV_DISK_IDLE_S; 0 = off)
WARMUP_BEAT_S = 30.0                                                   # warm-up heartbeat period (seconds)


def _disk_idle_flush_s() -> float:
    return settings.kv_disk_idle_s(DISK_IDLE_FLUSH_S)


class Engine(EngineHooks):
    ctx: int = 0                                                       # the served context (tokens): set by the engine
    thread_name = "kyojin-engine"
    fork_cuts = True                                                   # learn fork points as cuts (_fork_cut)
    load_error = None                                                  # set when the engine failed to load: submit refuses from then on
    vision_ok, vision_off = False, None                                # __main__: True when the pack's tower is loaded; else the refusal text

    ceiling = None                                                     # (state specs | None: _graph_states, config, declared context): the server without -c
    _plan_ctx = 0                                                      # set when the ceiling was raised past it (_raise_ctx)
    pooled_static = False                                              # True: this runtime's indexer stores pooled keys only (ctx_plan.state_cost)

    @property
    def plan_ctx(self) -> int:
        """the positions every conversation is planned for (ctx_plan.PLAN_CTX): ctx, unless the ceiling was raised past it"""
        return self._plan_ctx or self.ctx

    def _raise_ctx(self, room, per_token, slots: int, head_per_token: float = 0.0) -> None:
        """the default per-conversation ceiling (ctx_plan.ceiling_ctx), on the engine thread once warm: ctx alone grows, everything planned
        at start-up stays at plan_ctx. No second warm-up, no fit search."""
        if self.ceiling is None or getattr(self, "warm_report", None) is not None:   # -c, or a warm-up that found memory short
            return
        from kyojin_core.engine import ctx_plan as CP
        states, cfg, declared = self.ceiling
        states = getattr(self, "_graph_states", None) if states is None else states
        plan, be = self.ctx, "cuda" if self.pooled_static else "mlx"        # the packed row layout (kv_bytes_per_token) of this runtime
        n = CP.ceiling_ctx(states, cfg, room, per_token, plan_ctx=plan, top=declared, slots=slots, head_per_token=head_per_token,
                           pooled_static=self.pooled_static, backend=be)
        why = "the memory left holds no more in the served KV format, or its cost is not measured" if n <= plan else self._grow_to(n)
        if why is not None:
            self.log(f"context: {plan} per conversation (declared {declared}; not raised: {why})")
        else:
            self._plan_ctx = plan
            cost = CP.ceiling_cost(states, cfg, per_token, top=declared, head_per_token=head_per_token, pooled_static=self.pooled_static, backend=be)
            if room is not None and cost is not None and cost[0] > 0:
                avail = CP.ceiling_room(room, cost[0], cost[1], plan, slots)
                sizes = f"{room / CP.GiB:.1f} GiB room ({avail / CP.GiB:.2f} GiB for one long slot at {cost[0] / 1024:.1f} KiB/tok); "
            else:
                sizes = ""
            self.log(f"context: up to {n} per conversation (declared {declared}), {plan} planned for each of {slots}; "
                     f"{sizes}varies with free memory; -c N fixes it")
        if self.ctx_plan is not None:
            self.ctx_plan = {**self.ctx_plan, "ctx": self.ctx, "plan_ctx": self.plan_ctx}

    def _grow_to(self, n: int) -> str | None:
        """let a conversation grow to n positions (None), or say why this engine's states cannot"""
        self.ctx = n
        return None

    company_min = None                                                 # requests alive at once before a lone one batches: None = batch_min(); MlxEngine 2
    ctx_plan = None                                                    # /health 'ctx_plan': the start-up plan's numbers (set by the engine that plans)
    nslots = 1                                                         # requests the engine serves at once (status 'slots')
    idle_warm = None                                                   # engine/warm_idle: the warm-up left for the loop's idle time (None: no loop, it all runs at once)

    def _init_admission(self):
        self.cv = threading.Condition()
        self.q = collections.deque()                                   # queued Sessions, FIFO
        self._recent = collections.deque(maxlen=FORK_RECENT)           # the last prompts submitted (token ids): fork point learning, see _fork_cut
        self._recent_lock = threading.Lock()                           # HTTP threads submit side by side
        self.cur = None                                                # the request the engine thread is serving alone (status)
        self._entering = set()                                         # HTTP threads that hold a request not queued yet (rendered, tokenized): see _gather
        self._met = True                                               # two requests were in the server at once since the last gather (a new server: maybe)
        self._stop = False
        self._closed = None                                            # why the serving thread takes no request any more ("error" / "shutdown"); set under cv
        self._thread = None
        self._ids = iter(range(1, 1 << 62))
        self.stats = collections.Counter()
        self.rates = {}                                                # measured on this engine's requests (_note_rates): prefill / spec / plain tok/s, gen
        self.rate2u = Handover()                                       # lone vs two-lane decode rates (_company)
        self.max_step_gap = 0.0
        self.ready = threading.Event()
        self.disk = None                                               # engine/kv_disk.KvDisk (--kv-disk DIR): checkpoints that survive a restart
        self.ctl = collections.deque()                                 # slot_files.Exclusive items: run on the engine thread between two requests

    def run(self):
        """the engine's thread, the same for every engine: _load (a raise = load_error: the queued requests end with 'error', submit refuses
        from then on), _warm_up (never stops the server: its own failures are logged / reported), ready.set() whatever happened, _serve_loop"""
        asked = host_thread.foreground()
        if sys.platform == "darwin":                                   # a clamped server says so in its log: the call succeeds there too
            self.log(f"{self.thread_name}: foreground()={asked}, thread priority {host_thread.priority()} (37 = user-initiated)")
        self.idle_warm = IdleWarm(self.log)
        try:
            self._load()
        except Exception as exc:                                       # noqa: BLE001  (reported by submit and by the caller of ready)
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.log(f"{self.thread_name}: load failed:\n" + traceback.format_exc())
            self.ready.set()
            with self.cv:
                self._closed = "error"
                for s in self.q:
                    self._finish(s, "error")
                self.q.clear()
                self._run_ctl()
            return
        try:
            self._warm_up()
            self._say_paths()
        finally:
            try:                                                       # the pinned upload staging buffer is only for loading (never import torch/fq on MLX)
                _fq = sys.modules.get("kyojin_core.backends.foreign_quant_kernels")
                if _fq is not None:
                    _fq.release_staging()
            except Exception:                                          # noqa: BLE001
                pass
            self.ready.set()                                           # __main__ waits on it
        self._serve_loop()

    def _load(self) -> None:
        pass                                                           # on the engine thread, before anything is served (MLX: the stepper)

    def warmup(self):
        """on the serving thread: trace / capture the decode, verify and draft programs and touch the chunked prefill, so none lands in the first
        request. A heartbeat line every WARMUP_BEAT_S names where the serving thread is (a silent multi-minute capture / JIT was undiagnosable)."""
        if not self.warm_ids:
            return
        stop, tid, t0 = threading.Event(), threading.get_ident(), time.time()

        def beat():
            while not stop.wait(WARMUP_BEAT_S):
                fr = sys._current_frames().get(tid)
                chain = [f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}" for f in reversed(traceback.extract_stack(fr))][:6] if fr else []
                del fr                                                 # kept until the next beat it would hold the sampled call's arrays (a layer: ~1 GiB)
                self.log(f"{self.thread_name}: warm-up still running {time.time() - t0:.0f}s, in " + " < ".join(chain))
        if WARMUP_BEAT_S > 0:
            threading.Thread(target=beat, name="kyojin-warmup-beat", daemon=True).start()
        try:
            self._warmup_body()
        finally:
            stop.set()

    def _warm_up(self) -> None:
        pass                                                           # after _load: traces, caches, sizing; handles its own failures

    def _say_paths(self) -> None:
        """one line per fast path this pack does not take, with the reason; a report never stops the server"""
        from kyojin_core.graph import path_report
        try:
            for line in path_report.lines(self):
                self.log(line)
        except Exception as e:                                         # noqa: BLE001
            self.log(f"[kyojin] fast path report failed: {type(e).__name__}: {e}")

    def _serve_loop(self):
        """the one serving loop of every engine: wait for work (_wait_work, woken by _busy too), on stop end the queued and live
        requests, run the /slots actions once no request is in flight, else one engine step (_step: torch admits rows + one batch tick;
        MLX serves the next request); an exception out of a step goes to _step_failed and the loop serves on"""
        while True:
            with self.cv:
                self._wait_work(self._busy)
                if self.q and not self._busy():
                    self._gather()
                if self._stop:
                    self._shutdown(self._drop_live())
                    break
                ctl = bool(self.ctl) and not self._busy()              # /slots actions wait for the in-flight requests, new ones wait for them
            if ctl:
                self._run_ctl()
                continue
            self._guarded_step()
        if self.disk is not None:
            try:
                self._flush_dirty_leaves()
            except Exception:                                          # noqa: BLE001
                self.log(f"{self.thread_name}: leaf flush on stop failed:\n" + traceback.format_exc())

    def _guarded_step(self) -> None:
        try:
            self._step()
        except Exception as exc:                                      # noqa: BLE001  (a device error ends the active requests, not the server)
            self._step_failed(exc)

    def _drain(self) -> None:
        """step until no request is in flight (the lanes a caller promotes into run through the serve loop's own steps)"""
        while self._busy():
            self._guarded_step()

    def _may_admit(self) -> bool:
        return True                                                    # the engine admits at this step (a wave that is full or closed to joiners says no)

    def _busy(self) -> bool:
        return False                                                   # requests in flight between two steps (torch: active rows)

    def _drop_live(self) -> list:
        return []                                                      # on stop (under cv): the in-flight requests, detached from the engine

    def _step(self):
        if self._may_admit():                                          # one engine step: admit what fits, then one tick of the admitted requests
            now = getattr(self, "_clock_now", time.perf_counter)
            flying, t0 = getattr(self, "_flying", None), now()
            self._admit()
            end = getattr(self, "_round_end", None)                    # a decode round is priced from the one before: admission is no part of it,
            if end is not None and flying is None:                     # unless a step launched ahead was running beside it on the device
                self._round_end = end[0], end[1] + (now() - t0)
        self._tick()

    def _admit(self):
        """the one admission loop of every engine. Under cv, the engine's _next_request() hands over the next request to admit (taken off
        the queue; None: no free slot, nothing queued or the head is held) and _alone() says whether it runs alone; then outside cv the
        engine's _admit_one(s, alone) gives it its slot (torch: session + prefix / disk reuse; MLX: serves it; truthy: stop this round).
        A raise ends that request only (_admit_failed), never the loop."""
        while True:
            with self.cv:
                s = self._next_request()
                if s is None:
                    return
                h = s.handle
                if h is not None and h.cancelled.is_set():
                    if self.cur is s:
                        self.cur = None
                    cancelled = True
                else:
                    cancelled = False
                    alone = self._alone()
            if cancelled:
                self._finish(s, "cancelled")
                continue
            try:
                if self._admit_one(s, alone):
                    return
            except Exception as exc:                                  # noqa: BLE001
                self._admit_failed(s, exc)
                return

    def _alone(self) -> bool:
        return False                                                   # under cv, after _next_request: the request runs alone (no batch)

    def _admit_failed(self, s, exc) -> None:
        self.log(f"{self.thread_name}: admission failed:\n" + traceback.format_exc())
        self._finish(s, *self._err(s, exc))

    def _tick(self):
        pass                                                           # one step of the admitted requests (G2: engine tick over the lanes)

    def _err(self, s, exc) -> tuple:
        """(reason, extra) of the request `s` that `exc` killed, counted and logged: the one error record of every engine"""
        oom = is_oom(exc)
        self.stats["oom" if oom else "errors"] += 1
        if oom:
            self._on_oom()
        self.log(f"{self.thread_name}: request {s.sid} ({len(s.ids)} prompt tokens) failed: {type(exc).__name__}: {exc}")
        return fail_end(exc)

    def _on_oom(self) -> None:
        pass                                                           # what the engine gives up for good after a device memory failure

    def _step_failed(self, exc) -> None:
        """a raise out of a step never ends the server: _fail_live(exc); when the engine's cleanup there raises too, what is still in
        flight ends the plain way"""
        try:
            self._fail_live(exc)
        except Exception as exc2:                                      # noqa: BLE001
            self.log(f"{self.thread_name}: the cleanup of a failed step failed:\n" + traceback.format_exc())
            self._end_live(self._take_live(), exc2)

    def _fail_live(self, exc) -> None:
        """the requests in flight end 'memory' on an OOM, else 'error', then _recover() puts the engine back to its empty state"""
        self.log(f"{self.thread_name}: a step failed, ending the requests in flight:\n" + traceback.format_exc())
        self._end_live(self._take_live(), exc)

    def _take_live(self) -> list:
        """every request in flight, taken off the engine (the lanes' and `cur`)"""
        with self.cv:
            cur, self.cur = self.cur, None
            live = self._drop_live()
        return live + ([cur] if cur is not None and all(x is not cur for x in live) else [])

    def _end_live(self, live: list, exc) -> None:
        for s in live:
            if not s.done_sent:                                        # an event already sent stays
                with contextlib.suppress(Exception):
                    self._finish(s, *self._err(s, exc))
        try:
            self._recover()
        except Exception:                                              # noqa: BLE001
            self.log(f"{self.thread_name}: recovery after a failed step failed:\n" + traceback.format_exc())

    def _say_once(self, key, text: str) -> None:
        """print `text` the first time `key` is seen (one log line per reason, however many slots hit it)"""
        seen = self.__dict__.setdefault("_said_once", set())
        if key not in seen:
            seen.add(key)
            print(text, flush=True)

    def _recover(self) -> None:
        pass                                                           # back to the empty device state after a failed step (torch: the solo session)

    # ------------------------------------------------------------------ held prefixes (the slot_* contract, over what the engine holds)

    def _held_ids(self) -> list:
        """token lists of the prefixes this engine holds (live state + snapshots / kept sessions)"""
        raise NotImplementedError

    def _drop_held(self) -> None:
        raise NotImplementedError

    def slot_tokens(self) -> int:
        return max((len(ids) for ids in self._held_ids()), default=0)

    def slot_erase(self) -> int:
        """drop the prefixes held in RAM; returns the tokens they held"""
        n = self.slot_tokens()
        self._drop_held()
        return n

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        self._thread = threading.Thread(target=self.run, name=self.thread_name, daemon=True)
        self._thread.start()

    def alive(self) -> bool:
        """False once the serving thread has died: the HTTP layer then ends the requests that wait on it instead of waiting forever"""
        return self._thread is None or self._thread.is_alive()

    def _flush_dirty_leaves(self) -> int:
        """flush dirty resident chain leaves to disk with force_tail=True (called on idle and clean shutdown)"""
        return 0

    def stop(self):
        with self.cv:
            self._stop = True
            gemm_idle.cancel_tune(True)
            self.cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=30)
        elif self.disk is not None:
            try:
                self._flush_dirty_leaves()
            except Exception:                                          # noqa: BLE001
                self.log(f"{self.thread_name}: leaf flush on stop failed:\n" + traceback.format_exc())
        if self.disk is not None:
            self.disk.close()                                          # the pending checkpoint files are written before the process exits

    def wake(self):
        """Handle.cancel lands here: a cancelled request still in the queue ends at once (a running one is stopped by the engine at its next
        token / prefill piece)"""
        with self.cv:
            for s in [s for s in self.q if s.handle.cancelled.is_set()]:
                self.q.remove(s)
                self._finish(s, "cancelled", {})
            self.cv.notify_all()

    def _shutdown(self, live=()):
        """the engine thread is stopping (called under cv): every queued request and the `live` ones end with 'shutdown', then the
        pending /slots actions run"""
        self._closed = "shutdown"
        for s in list(self.q) + list(live):
            self._finish(s, "shutdown", {})
        self.q.clear()
        self._run_ctl()

    # ------------------------------------------------------------------ status
    def status(self) -> dict:
        """/health, /v1/stats, /metrics (any thread, never walks device state): the one request count over the engine's batch lanes
        (_lanes: .nxt None while the lane reads its prompt) plus the request it serves alone (cur, when not already a lane and not ended),
        then the engine's own fields (_status_extra), its counters and the disk tier"""
        lanes = tuple(self._lanes())
        c = self.cur
        alone = c is not None and not c.done_sent and not any(ln.s is c for ln in lanes)
        n = len(lanes) + int(alone)
        pre = sum(1 for ln in lanes if ln.nxt is None) + int(alone and not c.t_first)
        out = {"waiting": len(self.q), "sessions": n, "prefilling": pre, "decoding": n - pre, "slots": int(self.nslots),
               "ctx": self.ctx, "plan_ctx": self.plan_ctx}             # what one conversation may hold, what each one is planned for
        out.update(self._status_extra())
        if hasattr(self, "live_kv_tokens"):
            out.update(live_kv_tokens=self.live_kv_tokens(), max_live_kv_tokens=self.max_live_kv_tokens())
        if self.ctx_plan is not None:                # engine/ctx_plan: the start-up plan's numbers (every backend)
            out["ctx_plan"] = dict(self.ctx_plan)
        from kyojin_core.engine import ctx_plan as CP
        pick = CP.KV_PICK                                              # the fit-driven KV verdict (apply_gate_format), same fields on every backend; the engine's own value wins
        reason = pick.get("kv_reason")
        fmt = pick.get("kv_format") or ("explicit" if reason == CP.REASONS["explicit"] else "engine-default" if reason else None)
        out.setdefault("kv_format", fmt)
        out.setdefault("kv_reason", reason)
        if "ctx_plan" in out:
            out["ctx_plan"].setdefault("kv_format", fmt)
            out["ctx_plan"].setdefault("kv_reason", reason)
        out.update(self.stats)
        if self.idle_warm is not None:
            out["idle_warm"] = self.idle_warm.status()
        if self.disk is not None:
            out.update(self.disk.status())
        return out

    def _lanes(self) -> tuple:
        return ()                                                      # the engine's active batch lanes (each .nxt, .s = its request)

    def _status_extra(self) -> dict:
        return {}                                                      # the engine's own status fields (decoder, memory, prefix cache)

    # ------------------------------------------------------------------ requests
    def submit(self, ids, *, max_new=None, sampling=None, stop_ids=(), cuts=(), vl=None, real_ids=None, stages=None):
        if not ids:
            raise ValueError("empty prompt")
        if vl and not self.vision_ok:
            raise ValueError(self.vision_off or "this server has no vision path")
        if vl and (real_ids is None or len(real_ids) != len(ids)):
            raise ValueError("an image request needs real_ids of the same length as ids")
        if len(ids) >= self.ctx:
            raise ContextOverflow(len(ids), self.ctx)
        if self.load_error is not None:
            raise RuntimeError(f"the engine failed to load: {self.load_error}")
        room = self.ctx - len(ids) - 1
        limit = room if max_new is None else max(0, min(int(max_new), room))
        h = Handle(self, relayed=self._thread is not None)
        s = Session(next(self._ids), list(ids), limit, sampling or Sampling(), frozenset(stop_ids), h)
        from kyojin_core.spec.sampler import seed_context
        seed_context(s.sampling, ids)
        if vl:                                                         # ids (virtual over the images) key the prefix; the model reads rids
            s.vl, s.rids, s.rope = vl, list(real_ids), mrope_of(ids, vl)
        base = self._cuts(ids, cuts)
        forked = self._fork_cut(ids, base)
        s.cuts = self._align_cuts(forked)
        s.forks = self._align_cuts(tuple(c for c in forked if c not in base))     # learned divergence points: a snapshot point beside the deepest turn cut
        h.session = s
        self._prepare(s)
        self._prefetch_disk(s)
        self._warm_rows(s, ids)
        with self.cv:
            if self._closed:                                           # the queue was ended while this request was being prepared
                self._finish(s, self._closed)
                return h
            self._entering.discard(threading.get_ident())
            self._met = self._met or bool(self.q or self._entering or self.cur is not None or self._lanes())
            self.q.append(s)
            gemm_idle.cancel_tune(True)
            self.cv.notify_all()
        return h

    @contextlib.contextmanager
    def request_scope(self, flags=None):
        """one HTTP request, from its body to the end of its reply; until submit queues it the idle engine knows it is on its way (_gather)"""
        me = threading.get_ident()
        self._entering.add(me)
        try:
            yield
        finally:
            self._entering.discard(me)

    def _gather(self) -> None:
        """hold cv, a request is queued and none runs: requests that arrive together start together, so their prompts are read in one pass (the first one
        alone made all the others wait for its own pass). Waits while another request is being prepared, GATHER_S at most, and, when users met since the
        last gather, for GATHER_QUIET_S without a new one. A server with one user waits once."""
        if int(self.nslots) < 2:
            return
        met, self._met = self._met, False
        now = time.perf_counter()
        end, quiet, n = now + GATHER_S, now + GATHER_QUIET_S, len(self.q)
        while not self._stop and not self.ctl and len(self.q) < self.nslots:
            left = (end if self._entering else min(end, quiet) if met else now) - now
            if left <= 0:
                return
            self.cv.wait(left)
            now = time.perf_counter()
            if len(self.q) != n:
                n, quiet = len(self.q), now + GATHER_QUIET_S

    def _wait_work(self, busy=None) -> None:
        """hold cv: block until there is work, a queued request, a stop, a /slots action or the engine's own busy() (torch: active rows;
        MLX: a flag retrace). Idle time tunes queued GEMM keys (server/gemm_idle; nothing is queued without a CUDA extension: plain wait)."""
        def work():
            return bool(self.q or self._stop or self.ctl or (busy is not None and busy()))
        since, iw, flushed_idle = time.perf_counter(), self.idle_warm, False
        idle_s = _disk_idle_flush_s()
        room = True
        while not work():
            if room and time.perf_counter() - since >= QUIET_S:        # (a client that is there at once never meets a copy)
                self.cv.release()                                      # a request queued meanwhile waits for one session's copy at most
                try:
                    room = self._idle_room()
                except Exception:                                      # noqa: BLE001
                    room = False
                    self.log(f"{self.thread_name}: making room while idle failed:\n" + traceback.format_exc())
                finally:
                    self.cv.acquire()
                continue
            if iw is not None and iw.due(time.perf_counter() - since):
                self.cv.release()                                      # a request queued meanwhile waits for this piece at most
                try:
                    iw.step()
                finally:
                    self.cv.acquire()
                continue
            gemm_idle.idle_wait(self.cv, work, IDLE_BEAT_S, self.log, since)
            self._idle_mind()
            if not flushed_idle and idle_s > 0 and self.disk is not None and not work() and time.perf_counter() - since >= idle_s:
                flushed_idle = True
                self.cv.release()                                      # a new request can queue immediately while leaves encode
                try:
                    self._flush_dirty_leaves()
                except Exception:                                      # noqa: BLE001
                    self.log(f"{self.thread_name}: idle leaf flush failed:\n" + traceback.format_exc())
                finally:
                    self.cv.acquire()
            if not work() and time.perf_counter() - since < KEEP_WARM_S:
                self.cv.release()                                      # a request is queued at once meanwhile
                try:
                    self._idle_beat(time.perf_counter() - since)
                finally:
                    self.cv.acquire()
        if iw is not None:
            iw.pause(self.q[0].t_submit if self.q else None)

    def port_open(self) -> None:
        """the server listens: what is left of the warm-up runs between the requests"""
        if self.idle_warm is not None:
            with self.cv:
                self.idle_warm.opened = time.perf_counter()
                self.cv.notify_all()

    def _idle_mind(self) -> None:
        """housekeeping of an idle server, at most once per idle beat"""

    def _idle_room(self) -> bool:
        """one idle session leaves the device when the next prompt will need its room; asked again at once while True"""
        return False

    def _idle_beat(self, idle_s: float) -> None:
        """what keeps this backend's device ready for the next request while none runs (none did for `idle_s`)"""

    def _company(self) -> bool:
        """the one scheduler rule: a lone request batches (torch: is admitted as a batch row or hands its decode over to the batch; MLX: is
        served by mlx_batch or promoted to lane 0) when the queue holds enough requests to join it (company_min - 1). One slot: the queue can
        never join, so there is no company (it would only cost the lone request its drafter).
        Torch below batch_min(), KYOJIN_BATCH_MIN unset, one request queued (two users): a lone lane that does not draft batches at once;
        a drafting one when the measured rates say so (Handover.pays) or once the queued request has waited Handover's bound (overdue)."""
        if self.nslots < 2:
            return False
        if self.company_min is not None:
            return len(self.q) >= self.company_min - 1
        if len(self.q) >= batch_min() - 1:
            return True
        if not self.q or env_int("KYOJIN_BATCH_MIN", 0) > 0:
            return False
        if not self._lone_drafts():
            return True
        try:
            head = self.q[0]                                           # Handle.cancel may empty the queue from its own thread
        except IndexError:
            return False
        return self.rate2u.overdue(head.t_submit) or self.rate2u.pays()

    def _lone_drafts(self) -> bool:
        """does the lone lane (or the decoder a lone request would run on) draft? The engine that knows its decoders says."""
        return False

    def _prefetch_disk(self, s) -> None:
        """a queued request's disk checkpoint is read in the background (KvDisk.prefetch) while other lanes run; the engine gives the decode template"""
        if self.disk is None:
            return
        try:
            tpl = self._disk_template()
            if tpl is not None:
                if room := getattr(self.disk, "prefetch_room", None):
                    room(getattr(self, "batch_slots", 0))
                self.disk.prefetch(s.ids, template=tpl)
        except Exception:                                              # noqa: BLE001  (a prefetch is only a head start)
            pass

    def _warm_rows(self, s, ids) -> None:
        """the rows its prompt needs from the tables on the drive start to come in while other prompts are read (engine/host_rows.warm), from the row where
        it leaves every recent prompt: what it shares with one was read not long ago"""
        ex = getattr(getattr(self, "st", None), "ex", None)            # an engine that keeps a graph session of its own; none, or no such table: nothing
        if getattr(ex, "g", None) is None:
            return
        from kyojin_core.engine.host_rows import host_rows

        def at():
            if s.done_sent or s.handle.cancelled.is_set():
                return None
            ln = next((ln for ln in self._lanes() if ln.s is s), None)
            return start if ln is None else prompt_rows_read(ln) if ln.nxt is None else None
        try:
            from kyojin_core.engine.prefix_cache import common_prefix
            start = max((common_prefix(ids, r) for r in list(self._recent) if r is not ids), default=0)      # _recent: `ids` itself is in it
            host_rows(ex).warm(self._feed(s), start, at, int(getattr(self, "batch_slots", 0) or 1))
        except Exception as exc:                                       # noqa: BLE001  (a head start only)
            self.log(f"{self.thread_name}: table rows not read ahead ({type(exc).__name__}: {exc})")

    def _disk_template(self):
        return ()                                                      # the decode template of this engine's disk files (None: no prefetch; torch files need none: prefetch reads raw pages only)

    def _prepare(self, s) -> None:
        pass                                                           # the engine's own admission of a built request (may refuse it): none by default

    def _cuts(self, ids, cuts) -> tuple:
        """the request's prefix snapshot points: the chat turn cuts inside the prompt, ascending"""
        return tuple(sorted({int(c) for c in (cuts or ()) if 0 < int(c) < len(ids)}))

    def _align_cuts(self, cuts: tuple) -> tuple:
        """StateOps hook: snap cuts to the state's mark grain (identity when marks can sit on any row)"""
        return cuts

    def _fork_cut(self, ids, cuts: tuple) -> tuple:
        """FORK POINT LEARNING (N users on one long prefix): a request that shares its first D tokens with an earlier prompt and then diverges is a fork
        of it. A raw completions prompt carries no turn cut, so the only snapshots are the grid ones and the earlier prompt's end: the fork re-read
        everything past the last grid point under D (up to a whole grid step, 12 s at 130K), and so did every further fork. D becomes a snapshot point
        (cut) of this request: the first fork reads to D once, every later one restores at D and reads only its own tail. Exact: a cut only splits a
        prefill (the turn cut rule, sched.turn_cut). Engines whose cuts mean something else set fork_cuts False."""
        if not self.fork_cuts:
            return cuts
        best = 0
        try:
            from kyojin_core.engine.prefix_cache import common_prefix
            from kyojin_core.engine.sched import pc_keep, pc_min
            if pc_keep() <= 0:
                return cuts
            want = max(FORK_RECENT, FORK_RECENT_PER_SLOT * int(getattr(self, "nslots", 1) or 1))
            lock = getattr(self, "_recent_lock", None)
            if lock is None:
                lock = self._recent_lock = threading.Lock()
            with lock:
                if self._recent.maxlen is not None and self._recent.maxlen < want:  # the slot count is known only after the load
                    self._recent = collections.deque(self._recent, maxlen=want)
                recent = list(self._recent)
                self._recent.append(ids)
            for r in recent:
                d = common_prefix(ids, r)
                if d > best and d < len(r) and d < len(ids):          # d == len(r): the earlier prompt is a prefix of this one, its own end snapshot serves
                    best = d
            if best >= pc_min() and best not in cuts:
                return tuple(sorted({*cuts, best}))
        except Exception:                                              # noqa: BLE001  (a hint never costs the request)
            pass
        return cuts

    def _finish(self, s, reason, extra=None):
        """the request's one terminal event ('done', reason, stats), whatever path ends it"""
        if s.done_sent:
            return
        s.done_sent = True
        s.t_done = time.perf_counter()
        t_first = s.t_first or s.t_done
        if reason in ("stop", "length"):
            self._note_rates(s, extra or {})
        stats = {**(extra or {}), "prompt_tokens": s.n_prompt, "completion_tokens": s.n_gen, "cached_tokens": int(s.cached or 0),
                 "queue_s": (s.t_start or s.t_done) - s.t_submit, "ttft_s": t_first - s.t_submit, "total_s": s.t_done - s.t_submit}
        if s.error:
            stats.setdefault("error", s.error)
        s.handle.send(("done", reason, stats))
        self.stats["finished_" + str(reason)] += 1
        if forget := getattr(getattr(self, "disk", None), "forget", None):
            forget(s.ids)

    def _note_rates(self, s, extra):
        """this request's prefill and decode rates into self.rates (EMA): the decode rate goes under s.decode_path when the engine set it
        ("plain": a lone request decoded without a draft; None: it had company, not a one-request rate), else under "spec" when it drafted;
        requests too short to time are skipped"""
        try:
            t0, t1, t2 = s.t_start, s.t_first, s.t_done
            n_read = int(s.n_prompt) - int(s.cached or 0)
            if t0 and t1 and n_read >= 64 and t1 > t0:
                self.rates["prefill"] = _ema(self.rates.get("prefill"), n_read / (t1 - t0))
            path = s.decode_path
            if path == "auto":
                path = "spec" if extra.get("spec_rounds") else None
            if t1 and t2 and s.n_gen >= 16 and t2 > t1 and path is not None:
                self.rates[path] = _ema(self.rates.get(path), (s.n_gen - 1) / (t2 - t1))
            if s.n_gen:
                self.rates["gen"] = _ema(self.rates.get("gen"), s.n_gen)
        except Exception:                                              # noqa: BLE001  (a missing timestamp only skips the measure)
            pass

    # ------------------------------------------------------------------ /slots actions
    def run_exclusive(self, fn, timeout: float = 600.0):
        """run fn on the engine thread between two requests (the /slots actions): it never sees a state a request is reading or writing"""
        from kyojin_core.server.slot_files import Exclusive
        item = Exclusive(fn)
        if self._thread is None or not self._thread.is_alive():
            item.run()                                                 # no engine thread (tests, before start): the caller is the only user
            return item.wait(0)
        with self.cv:
            self.ctl.append(item)
            gemm_idle.cancel_tune(True)
            if self._closed:                                           # the serving thread runs nothing any more
                self._run_ctl()
            self.cv.notify_all()
        return item.wait(timeout)

    def on_flags_changed(self):
        """after /admin/flags changed a flag: between two requests (run_exclusive), the engine rebuilds what was built under the old value
        (_rebuild_for_flags: torch reopens its sessions and re-warms; MLX re-traces its Stepper and reopens its disk namespace), so the next
        request reads the new value. Returns when that is done."""
        self.run_exclusive(self._rebuild_for_flags)

    def _rebuild_for_flags(self):
        pass                                                           # the engine's own: nothing built from call-time flags by default

    def _run_ctl(self):
        while self.ctl:
            self.ctl.popleft().run()

    def reset_prefix_cache(self, disk: bool = False) -> dict:
        """drop every cached prompt prefix held in RAM (kept sessions / snapshots, as /slots erase); disk=True also empties this model's disk
        tier namespace. Runs on the engine thread with no request in flight (run_exclusive; called directly when already there, e.g. from
        an /admin/knobs change). Returns what was dropped."""
        def drop():
            out = {"ram_tokens": self.slot_erase(), "disk_files": 0}
            if disk and self.disk is not None:
                out["disk_files"] = self.disk.clear()
            self.stats["prefix_cache_resets"] = self.stats.get("prefix_cache_resets", 0) + 1
            return out
        if self._thread is not None and threading.current_thread() is self._thread:
            return drop()
        return self.run_exclusive(drop)
