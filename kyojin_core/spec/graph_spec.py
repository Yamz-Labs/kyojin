"""Greedy speculative decode for ONE graph Executor session, with in-place rewind of a rejected tail (no replay pass where every slot kind can).

    gs = GraphSpec(executor, drafter, tap_names)          # drafter: FixedDepthDrafter (taps = the `tap<i>` graph outputs) or CopyDrafter() with taps=[]
    out = gs.generate(ids, n_new)                         # prefill + decode, text == greedy of the target (up to bf16 near-ties of the batched verify)

Verify = ONE multi-row pass of [last, d1..dk]; accept the longest prefix equal to the target argmax; on a reject every node state goes back to
"state before the pass + the kept rows" through the state kinds (spec/state_iface.py), never a full snapshot or a second pass when the kinds can.

Two modes, same API:
  eager  every pass is an Executor.run (any backend).
  graph  (backend.capture_safe(): CUDA static KV) a round is ONE CUDA graph replay: the T = 1 decode graph when nothing is drafted, else the verify graph of
         M = len(drafts) + 1 rows (captured once per M, graph_decode.GraphDecode(rows=M)); positions are a device tensor, the recurrent slots keep their per-row
         history inside the graph (arm_states), so the rewind is a few device copies; ONE host sync per round (the argmax of the M rows).
  Graph mode when the backend says capture_safe() (the `graph` argument forces it).
Reuse across prompts: generate() resets the states in place (reset_states), so the captured graphs stay valid for the next prompt on the same executor."""
from __future__ import annotations

import functools
import sys
import threading
import time

from kyojin_core.graph.token_guard import token_argmax
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.graph.ops import get_ops
from kyojin_core.backends.caps import alloc_free_bytes
from kyojin_core.engine.chunk import PF_TAIL_ROWS, SOLO_ROWS, solo_chunk
from kyojin_core.engine.graph_decode_ops import fix_state_n
from kyojin_core.engine.lone import SessionRun, copy_run
from kyojin_core.engine.state_iface import DecoderDiskState
from kyojin_core.engine.prompt_read import tap_tail_add
from kyojin_core.engine import warm as WU
from kyojin_core.engine.verify_ahead import launch_tree
from kyojin_core.graph.sessions import SessionRead
from kyojin_core.graph.tree_rows import TREE, TreeRows, rows_for
from kyojin_core._env import spec_env_on
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.spec import policy as _pol
from kyojin_core.spec.arm import TapQueue, controlled, is_copy_only, spec_controller
from kyojin_core.spec.batch_runner import lone_verifier, time_rounds
from kyojin_core.spec.sampler import pick_window
from kyojin_core.spec.stepper_spec import SpecPolicy
from kyojin_core.spec import tree as draft_tree
from kyojin_core.spec.tree import DraftTree
from kyojin_core.spec.policy import CostModel, be_over_policy, frozen_mode, policy_config, policy_enabled  # noqa: F401 (be_over_policy: re-export)
from kyojin_core.spec.state_iface import arm_states, head_last_row, head_pick, reset_states, snapshot_states, verify_pass

PREFILL_CHUNK = 1024
RAW_MOE_CHUNKS = (8192, 4096)
RAW_MOE_ROW_MIB = 0.33
RAW_MOE_MARGIN_GIB = 0.8
BUILD_PASSES = 1       # what a verify graph costs beyond its replays, in passes of the width it saves (gfx1151, 95B MoE: about 65 ms, a pass of 8 rows 57)
PADS_UNPRICED = 16     # rounds a width runs padded before it earns its graph while no pass has a price yet

def _rt():
    return get_runtime("torch")                                        # GraphSpec drives the torch backends (graph pools, caching allocator)


def _cat(xs, dim: int = 0):
    return get_ops("torch").concat(xs, dim)


def _ids_pos(ids, p0: int, dev):
    """(token ids, positions p0..) of one trunk run, on the device"""
    return _rt().int_array(ids, dev), _rt().int_range(p0, p0 + len(ids), dev)


_TOLD = threading.local()                  # .free: the free bytes the plan is asked about (full_pass_free)


def _free():
    """free device bytes + the allocator's cached blocks; None = unknown (engine.chunk.solo_chunk then keeps its base rows)"""
    if (told := getattr(_TOLD, "free", None)) is not None:
        return told
    try:
        return alloc_free_bytes()
    except Exception:                                                  # noqa: BLE001  (no device)
        return None


def _fit(base: int, row_mib: float, margin_gib: float, candidates=SOLO_ROWS) -> int:
    """THE memory rule of every prefill chunk below: engine.chunk.solo_chunk (the MLX start-up's rule too) on the torch memory plan"""
    return solo_chunk(base, _free(), row_mib * 2 ** 20, margin_gib * 2 ** 30, candidates)


def _caps_of(be):
    """(the build profile of the backend: its declared device kind, else its device; is there device memory to plan)"""
    from kyojin_core.backends import caps
    dk = getattr(be, "device_kind", None)
    c = caps.of(dk if dk is not None else getattr(be, "dev", ""))
    return c, c.vram_prefill and (dk is not None or caps.current().accel)


def raw_moe_chunk(be) -> int:
    """Prefill rows per chunk when every MoE node of the trunk runs raw GGUF NVFP4 / Q8_0 experts on CUDA (be._moe_raw_gguf, set by the plan:
    gguf_nvfp4_moe dequantises each active expert once per chunk, so rows per chunk amortise it and feed bigger per-expert GEMMs): the largest of
    RAW_MOE_CHUNKS whose transient fits the free VRAM (free + torch cache) with a margin, rows x 0.33 MiB + 0.8 GiB (was 0.4 + 1 before the MoE prefill stopped allocating the unused fp32 [T*topk, D] buffer: -0.58 GiB at 8192 rows, traced with tools/ink_prof.py MEMHIST=1); 0 (the engine default) when none fits.
    A format / VRAM rule read per call, no model name. Sizing (RTX 3090, Inkling 2 Mini UD-Q4_K_XL, -c 33280, V1 harness, device memory dump): the 32K
    speculative request peaks at 21.12 / 21.88 / 23.25-23.44 GiB allocated with 2048 / 4096 / 8192 rows (0.37-0.39 MiB per extra row) of 23.56;
    8192 OOMs there (passkey lost). Idle headroom: 3.2-3.9 GiB with the spec head -> 4096 (cold 8K 2287 -> 2937, 32K band 2009 -> 2526 tok/s, 0 OOM),
    5.4-5.9 GiB plain -> 8192 (cold 8K 3346, 0 OOM). (KYOJIN_PREFILL_CHUNK still wins over it)."""
    from kyojin_core.backends import caps
    if not getattr(be, "_moe_raw_gguf", False) or not caps.build().vram_prefill:
        return 0
    return _fit(0, RAW_MOE_ROW_MIB, RAW_MOE_MARGIN_GIB, RAW_MOE_CHUNKS)


PROFILE_CHUNK_TIGHT_GIB = 4.0              # free VRAM (after the weights + the static KV) below which a served-default profile's big prefill chunk is capped
PROFILE_CHUNK_TIGHT_ROWS = 1024
PROFILE_CHUNK_ROW_MIB = 0.5                # transient per extra prefill row at a 32K cached context (RTX 3090 EXL3 MoE q35: 1024 -> 4096 rows peak 20.89 -> 22.45 GiB = 0.52 MiB/row; 8K: 0.33)
PROFILE_CHUNK_MARGIN_GIB = 1.0
PROFILE_CHUNK_SLOT_GIB = 0.5               # per extra served slot: the batched decode graphs + mixed-step rows of the other slots live in the same free VRAM (q35 EXL3 RTX 24 GiB, 8 slots at chunk 4096: OOM in graph capture + a 970 MiB prefill buffer; 1 slot: fine)
_SERVED_SLOTS = [1]
TIGHT_FIT_MAX_CTX = 32768                  # longest prompt the per-row transient above was measured at; beyond it the tight-VRAM default stays at PREFILL_CHUNK


def set_served_slots(n: int) -> None:
    """the engine's concurrent slot count (BatchGraphEngine sets it): the tight-VRAM chunk gates keep PROFILE_CHUNK_SLOT_GIB per extra slot"""
    _SERVED_SLOTS[0] = max(1, int(n))


def slot_margin_gib(slots: int | None = None) -> float:
    """VRAM headroom (GiB) a big prefill chunk must leave: the base margin + PROFILE_CHUNK_SLOT_GIB per slot beyond the first"""
    n = _SERVED_SLOTS[0] if slots is None else max(1, int(slots))
    return PROFILE_CHUNK_MARGIN_GIB + PROFILE_CHUNK_SLOT_GIB * (n - 1)


def profile_chunk_cap(v: int) -> int:
    """the prefill rows `v` of a served-default PROFILE (KYOJIN_PREFILL_CHUNK / BUDGET set by graph_engine.apply_profile_env, not by the caller), capped
    to PROFILE_CHUNK_TIGHT_ROWS when the free VRAM after the weights + KV is tight: the profile's chunk was measured with ample headroom (Q27 4096 rows),
    its scratch grows with the cached context (+1.4 GiB at 15K) and overflows a 245K k6v6 KV (1.5 GiB headroom: OOM at 5K..131K prompts; 1024 / 512 rows
    pass a 240K prompt, 1003 tok/s at 128K). A chunk the caller set explicitly is never touched."""
    if v <= PROFILE_CHUNK_TIGHT_ROWS or _flags.value("prefill_chunk_profile") != "1":
        return v
    from kyojin_core.backends import caps
    free = _free() if caps.current().accel else None
    if free is None or free >= PROFILE_CHUNK_TIGHT_GIB * 2 ** 30:
        return v
    return _fit(PROFILE_CHUNK_TIGHT_ROWS, PROFILE_CHUNK_ROW_MIB, slot_margin_gib(), (v,))


PF_BIG_ROW_MIB = 0.35                      # measured transient per extra prefill row on Q27 RTX (4096 -> 8192 rows: +0.9 GiB)
PF_BIG_MOE_ROW_MIB = RAW_MOE_ROW_MIB       # extra MoE expert scratch per extra prefill row (same 0.33 MiB/row as raw_moe_chunk)
PF_BIG_MARGIN_GIB = 1.0
PF_BIG_RUNGS = (4096, 2048)                # tried when the big chunk does not fit: every split re-pays the per-chunk fixed cost (RTX dense NVFP4 8K: 1024 rows 1500 tok/s, 2048 1620, 4096 1750)


def _has_moe(ex) -> bool:
    g = getattr(ex, "g", None)
    if g is None or not hasattr(g, "required_blocks"):
        return False
    return any("moe" in b for b in g.required_blocks())


def prefill_big_chunk(ch: int, rows_left: int, be=None, ex=None, end: int = 0) -> int:
    """rows of THIS prefill chunk: 8192 rows (when caps.vram_prefill is True) when a prompt still has more than one default chunk to go
    and the free VRAM (free + torch cache) covers the extra transient + a margin (counted for the rows left when fewer than 8192), else the
    largest of PF_BIG_RUNGS that does, else `ch`. Dense quantized models amortize full-weight dequant
    across 8192 rows; MoE models use the same memory test with their expert transient counted per extra row. A prompt that overflows the big
    chunk by a short tail (<= PF_TAIL_ROWS) is ONE chunk of `rows_left` rows when the same VRAM rule accepts the few extra rows: a tail chunk
    re-pays the per-chunk fixed cost (weight dequant, per-expert GEMM launches; RTX raw-MoE 320-row chunk = 256 ms of kernels, 14.3k launches)
    on every op class. A user-set KYOJIN_PREFILL_CHUNK (outside served-default profiles) also keeps `ch`. The decode / spec policy keeps the
    default chunk: a prompt that used the big chunk drops the allocator cache afterwards (prefill_big_done), so the big transient does not
    shrink the decode headroom.
    The memory a row takes: what this server measured on its long warm prompt (be.prefill_row_cost = bytes a row, rows of context it was measured to),
    for a read that ends (`end`, default rows_left) within that context; the constants before the measurement and beyond it (scratch can grow with the
    cached context). A measured cost is of a whole pass, so the base rows are counted too, and the margin stays whole."""
    if _flags.value("prefill_chunk") and _flags.value("prefill_chunk_profile") != "1":
        return ch
    big = 8192
    if rows_left <= ch:
        return ch
    tail = big < rows_left <= big + PF_TAIL_ROWS and ch <= big
    if big <= ch and not tail:
        return ch
    build, vram_plan = _caps_of(be)
    if not vram_plan and not (tail and ch == big and getattr(build, "prefill_rows", 0)):   # a fixed-rows build already at the big chunk takes the short tail too
        return ch
    top = (big, rows_left) if tail else (min(big, rows_left),)                       # only the rows left to read take memory
    sizes = top + tuple(r for r in PF_BIG_RUNGS if ch < r < rows_left)
    cost = getattr(be, "prefill_row_cost", None)
    if cost is not None and (end or rows_left) <= cost[1]:
        row_mib = cost[0] / 2 ** 20
        return _fit(ch, row_mib, PF_BIG_MARGIN_GIB + ch * row_mib / 1024, sizes)
    return _fit(ch, PF_BIG_ROW_MIB + (PF_BIG_MOE_ROW_MIB if _has_moe(ex) else 0.0), PF_BIG_MARGIN_GIB, sizes)


def solo_prefill_chunk(be=None, prompt_len: int = 0, rows_left: int = 0, ex=None) -> int:
    """The solo prefill plan of the single-session path, used by a lone prefiller on every backend: graph_spec._default_prefill_chunk
    rows (the served profile / user chunk, the raw GGUF-MoE VRAM-sized chunk, the fixed-rows MemoryPlan, the tight-VRAM rule) and then
    prefill_big_chunk (8192 rows when the prompt has more than one chunk to go and the free VRAM covers the extra transient, or the
    whole remaining rows when the prompt overflows 8192 by a tail <= PF_TAIL_ROWS that fits)."""
    ch = _default_prefill_chunk(be, prompt_len)
    return prefill_big_chunk(ch, rows_left or prompt_len, be=be, ex=ex, end=prompt_len)


def full_pass_free(be, rows: int, most: int, room: float, ex=None) -> int:
    """the free bytes from which solo_prefill_chunk reads a prompt of `rows` rows in passes as large as with `room` free, or of `most` rows when they
    stop there anyway (0: any will do). Asked of the plan itself, so its rules stay written once"""
    def plan(free):
        _TOLD.free = free
        try:
            return min(most, solo_prefill_chunk(be, rows, rows, ex))
        finally:
            _TOLD.free = None
    lo, hi = 0, max(0, int(room))
    full = plan(hi)
    if plan(lo) == full:
        return 0
    while hi - lo > 16 << 20:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if plan(mid) == full else (mid, hi)
    return hi


def prefill_big_done() -> None:
    try:
        _rt().empty_cache()
    except Exception:
        pass


def rocm_solo_rows(rows: int) -> int:
    """rows of a LONE prefill chunk on a fixed-rows (ROCm) build: the shared MemoryPlan rule (engine.chunk.solo_chunk) on the
    torch memory plan: free device bytes + the allocator's cached blocks, PF_BIG_ROW_MIB per extra row, PF_BIG_MARGIN_GIB.
    Only the solo path (no decode rows to share the pass with) uses it; the mixed-step budget (joiner TTFT) keeps `rows`."""
    return _fit(rows, PF_BIG_ROW_MIB, PF_BIG_MARGIN_GIB)


def solo_prefill_rows(be=None) -> int | None:
    """the solo prefill chunk of this backend's build on a fixed-rows profile (caps.prefill_rows: 2048), None when its build has
    no fixed rows (the caller keeps its own default). One ask for SessionPool.chunk, _default_prefill_chunk and
    batch_engine.prefill_budget."""
    rows = getattr(_caps_of(be)[0], "prefill_rows", 0)
    return rocm_solo_rows(rows) if rows else None


def _default_prefill_chunk(be=None, prompt_len: int = 0) -> int:
    """Default prefill chunk size: 2048 on discrete CUDA (amortizes EXL3 reconstruct/dequant when VRAM headroom allows,
    dropping to 1024 on <=28 GiB GPUs for >10K prompts or tight VRAM), PREFILL_CHUNK (1024) on ROCm and elsewhere."""
    env = _flags.value("prefill_chunk")
    if env:
        try:
            v = int(env)
            if v > 0:
                return profile_chunk_cap(v)
        except ValueError:
            pass
    be_ch = getattr(be, "prefill_chunk", None)
    if be_ch and int(be_ch) > 0:
        return int(be_ch)
    rows = solo_prefill_rows(be)
    if rows:
        return rows                     # fixed-rows builds (ROCm 2048): the solo MemoryPlan rule: 8192 / 4096 when memory is free, else the fixed rows
    if not _caps_of(be)[1]:
        return PREFILL_CHUNK
    rm, free = raw_moe_chunk(be), _free()
    if rm:
        return rm
    if free is None or _rt().mem_info()[1] > 28 * 2 ** 30 or (prompt_len <= 10240 and free >= 5.5 * 2 ** 30):
        return 2048
    if prompt_len > TIGHT_FIT_MAX_CTX:
        return PREFILL_CHUNK
    return _fit(PREFILL_CHUNK, PROFILE_CHUNK_ROW_MIB, slot_margin_gib(), (4096, 2048))      # measured range: the largest whose own extra transient fits


spec_enabled = spec_env_on                                             # kill flag of the default-on speculative decode: KYOJIN_SPEC=0 / off


def _graph_mode(ex, graph):
    if graph is not None:
        return bool(graph)
    from kyojin_core.backends import caps
    cs = getattr(ex.be, "capture_safe", None)
    return bool(cs and caps.current().accel and cs())


def _sync():
    from kyojin_core.backends import caps
    if caps.current().accel:
        _rt().synchronize()


def mark_points(mark_at) -> tuple:
    """the prefill split positions of `mark_at`: None, one position or several -> sorted distinct ints"""
    if mark_at is None:
        return ()
    if isinstance(mark_at, int):
        return (int(mark_at),)
    return tuple(sorted({int(m) for m in mark_at}))


def marks_split(dec) -> bool:
    """does the prefill of decoder `dec` stop at its marks (mark_at)? Yes unless every slot holding content rewinds in place to any length
    (state_iface.prefix_rewinds_anywhere: row-counter KV): such a pool reads past a mark in the same forward, the mark is taken from the longer
    state (state_iface.mark_prefix sets the row counters back) and the head sees the split prefill's calls; a 3-5-row prompt tail past a chat
    turn cut is then no extra forward. The same for a pool whose recurrent slots tap their state at the marks inside the forward
    (state_iface.prefix_taps_at: the prefill asks them, tap_rows). The answer is kept on the decoder (dec._rw_any) for the prompts that start on an
    empty state."""
    from kyojin_core.spec.state_iface import prefix_taps_at
    try:
        v = prefix_taps_at(dec.ex.state)
    except Exception:                                                  # noqa: BLE001  (a state the probe cannot read: split, the safe side)
        return True
    if v is None:
        v = getattr(dec, "_rw_any", None)
    else:
        dec._rw_any = v
    return v is not True


class SoloRead(SessionRead):
    """the prompt read of a session decoder: big chunks while the memory allows, cut at the marks (marks_split pools) or tapping them inside the forward"""

    def __init__(self, dec, ids, start, ch, marks, on_mark, should_handoff):
        super().__init__(dec.ex, ids, start, chunk=ch, marks=marks, should_stop=should_handoff)
        self.dec, self.on_mark, self.big = dec, on_mark, False

    def rows(self, left):
        return prefill_big_chunk(self.chunk, left, be=self.be, ex=self.ex, end=self.n)

    def end(self, a):
        """one (big) chunk, cut at the first mark inside it (marks_split pools) or at the first mark off the tap grain, whose in-between marks are
        then tapped inside the forward"""
        from kyojin_core.spec.state_iface import tap_grain, tap_rows
        step, marks = self.rows(self.n - a), self.marks
        end = min(self.n, a + step)
        self.big |= step > self.chunk
        if marks_split(self.dec):
            return next((m for m in marks if a < m < end), end)
        if marks:
            state = self.ex.state
            g = tap_grain(state)
            end = next((m for m in marks if a < m < end and (m - a) % g), end)        # off the tap grain (rows into the forward): stop there
            tap_rows(state, a, end, [m for m in marks if a < m < end])                # the marks this forward reads past: tapped inside it
        return end

    def run(self, part, a):
        with head_last_row():
            return self.dec._prompt_rows(part, a)

    def fed(self, out, a, b, done):
        if done in self.marks and self.on_mark is not None:
            self.on_mark()

    def close(self):
        if self.marks:
            from kyojin_core.spec.state_iface import tap_rows
            tap_rows(self.ex.state, 0, 0)
        super().close()

    def read(self):
        """-> the last forward's outputs; None = handed over (dec._handoff_pos = the rows read)"""
        out, at = super().read()
        if at < self.n:
            self.dec._handoff_pos = at
            return None
        if self.big:
            prefill_big_done()
        return out


class HeadRead(SoloRead):
    """SoloRead that hands every forward's taps to the draft head: marks the trunk read past are fed as the split pieces. defer: the head calls of the
    last forward wait in dec._head_later. tail: the trailing taps of a head without prefill_chunk, up to one chunk even when split at a mark"""

    def __init__(self, dec, ids, start, ch, marks, on_mark, should_handoff, defer):
        super().__init__(dec, ids, start, ch, marks, on_mark, should_handoff)
        hd, self.defer, self.tail, self.last = dec.head_on, defer, None, None
        self.pc, self.mp = dec._head_calls()
        self.keep_tail = hd and self.pc is None
        self.inner = bool(getattr(dec.dr, "inner_marks", True)) if hd else True   # False: the head takes no mark inside a forward, it reads each forward in one call

    def call(self, end, fn, *args):
        if self.defer and end == self.n:                             # the last forward: its head calls wait for the first token
            self.dec._head_later.append((fn, args))
        else:
            fn(*args)

    def run(self, part, a):
        o, names = super().run(part, a), self.dec.taps
        self.fwd_end, self.fwd = a + len(part), _cat([o[k] for k in names], -1) if names else None
        return o

    def fed(self, out, a, b, done):
        end, tp = self.fwd_end, self.fwd
        if not self.inner:
            if done < end:                                           # (a head without inner marks: only on_mark here, the whole forward at its end)
                if self.on_mark is not None:
                    self.on_mark()
                return
            b = a
        if tp is not None and (b, done) != (a, end):
            tp = tp[b - a:done - a]
        if done in self.marks and self.mp is not None and tp is not None:
            self.call(end, self.mp, done, tp[-1:])
        super().fed(out, a, b, done)
        if self.pc is not None and done < self.n:
            self.call(end, self.pc, tp, b - self.dec._hb)
        elif self.keep_tail:
            self.tail = tap_tail_add(self.tail, tp, b, self.chunk)
        self.last = tp


GRAPH_TAIL_PASSES = 4    # GraphSpec: the verify graph passes a prompt tail past the last mark may take (_graph_tail_rows); a pass costs about one
                         # decode round, the eager forward they replace launches every kernel of the model once (~0.4 s, 48-layer hybrid MoE, gfx1151)


class _SoloState(DecoderDiskState):
    """what GraphSpec and PlainDecode (one request, one executor) share: the one lane of their verify rounds (solo_verifier: .st = itself, .n = the rows
    its state holds), the pass over a row block (_pass: the captured graph of that width, _gd, else _rows eagerly) and in_place. _strict (GraphSpec):
    graph mode needs every slot kind to rewind in place."""
    _strict = False
    taps = ()
    n = 0
    fed = None                                                # the run keeps the request's text (engine/lone.SessionRun.hist)
    st = property(lambda self: self)

    def drop_caps(self):
        """the verify graphs keep nothing between passes"""

    def solo_verifier(self, p0, pick=None, step=False, keep=None, exact=False):
        """the verify round of [last, drafts] at row p0 (batch_runner.lone_verifier); exact: at its own width, never padded (a timed pass)"""
        self.n = p0

        def follow(toks, target, taps):                                         # the pass is queued, nobody read it: the next draft goes behind it
            head = getattr(self.dr, "head", None)
            if getattr(head, "_ran", None) is not None:
                head.draft_behind(draft_tree.shape(toks), target, taps, self.n)

        def rows_pass(toks, greedy):
            taps = []

            def behind(o):
                taps.append(self._round_taps(o))
                follow(toks, o["tokens"].reshape(-1), taps[0])
            kw = {} if step or getattr(getattr(self.dr, "head", None), "_ran", None) is None else {"behind": behind}
            am, o = self._pass(toks, self.n, argmax=greedy, **kw)
            return am, None if step else taps[0] if taps else self._round_taps(o)

        def replay(toks):
            self.replays += 1
            return self._round_taps(self._rows(toks, self.n))
        return lone_verifier(self, rows_pass, None if self.in_place else replay, pick=pick, step=step, keep=None if step else keep, follow=follow,
                             width=None if exact else self.verify_width, tree_width=None if exact else self.verify_width, light=self.in_place)

    def _round_taps(self, o):
        return _cat([o[nm] for nm in self.taps], -1) if self.taps else None      # tapless drafters (n-gram) are fed None

    def sync(self):
        _sync()

    def _rows(self, ids, p0, verify=False):
        _ensure_pos(p0 + len(ids))
        t, pos = _ids_pos(ids, p0, self.dev)
        if verify:
            with verify_pass():
                tree = {TREE: TreeRows(pos, *TreeRows.inputs(ids, pos))} if isinstance(ids, DraftTree) else {}
                return self.ex.run(tokens=t, pos=pos, head_rows="all", **tree)
        from kyojin_core.graph import engram_block as engram_stage          # Hy4 prefill: engram rows hashed + read once per pass (same as SessionPool._default_run); no-op for T <= 16 / no engram
        staged = engram_stage.stage(self.ex, ids, self.dev)
        try:
            return self.ex.run(tokens=t, pos=pos, head_rows="all")
        finally:
            engram_stage.release(staged, len(ids))

    def _prompt_rows(self, ids, p0):
        return self._rows(ids, p0)

    def _begin(self, cached: int) -> None:
        """a request starts on this executor: the states reset unless `cached` rows of a prefix hit are in them"""
        self._handoff_pos, self.tree_ahead = None, ()
        if cached <= 0 and self._used:
            reset_states(self.ex.state)
        self._used = True

    @property
    def in_place(self) -> bool:
        """strict (GraphSpec) graph mode: every round keeps >= 1 row and every slot kind must rewind in place (no restore + replay), so the kinds' light
        snapshots (no device clones of recurrent / indexer buffers) are enough; otherwise full snapshots"""
        return bool(self.graph and self._strict)

    def verify_width(self, n: int, most: int | None = None) -> int:
        """the rows a chain of n rows is verified at (most: a draft tree of n rows, in a round that may read `most`). Graph mode captures one graph per
        width and per session, and a width's first use stalls its round
        (an eager pass, then the capture: several rounds' time) while a few pad rows cost a fraction of one. So a width this session has no graph of
        runs padded to the narrowest captured wider one of its kind (none: the widest, which covers every later chain), and is captured once its pad rows
        have cost what the graph does, by the measured prices (never more than twice the best choice). Frozen mode keeps the exact widths (its passes must not depend on what ran before)."""
        if not self.graph or n < 2 or frozen_mode() or not getattr(self.ex.be, "capture_safe_multi", lambda: True)():
            return n
        kind = (lambda w: w) if most is None else (lambda w: (TREE, w))
        most = self.vdepth + 1 if most is None else most
        w = next((w for w in range(n, most + 1) if (g := self._g.get(kind(w))) is not None and g.g is not None), most)
        if w <= n:
            return n
        one, wide, paid = self.cost.verify(1), self.cost.verify(w), self._padded.get(kind(n), 0.0)
        if one is None or wide is None:                                    # no price yet (never warmed): the rounds are counted instead
            one, wide = 1.0, 1.0
            pad = BUILD_PASSES / PADS_UNPRICED
        else:
            pad = (w - n) * (wide - one) / (w - 1)                         # by the mean price of a row: two widths timed once each may read the same
        if paid >= BUILD_PASSES * wide:
            self._padded[kind(n)] = float("inf")                           # earned: rebuilt at once when the KV grows
            return n
        self._padded[kind(n)] = paid + pad
        return w

    # ---- a tree pass launched behind the draft it verifies (engine/verify_ahead.launch_tree)
    tree_ahead = ()

    def arm_ahead(self, rows: int, left: int, pick=None) -> None:
        """the head may launch the next verify pass itself: the tree of `rows` rows (0: no) over its first `left` positions; pick: the sampler that will
        draw its rows (None: greedy), whose noise the head then ranks its candidates with"""
        head = getattr(getattr(self, "dr", None), "head", None)
        if getattr(head, "BEHIND", False):
            rows = rows and self.verify_width(rows, rows_for(draft_tree.width(), self.ex, self.n))
            head.ahead = functools.partial(self._launch_tree, rows, left, pick) if rows and self.in_place else None
        if (rank := getattr(head, "rank_with", None)) is not None:
            rank(pick)                                              # None (greedy, a grammar) too: the head is shared and keeps the last one

    def _launch_tree(self, rows, left, pick, table, k, root, pos) -> None:
        self.drop_tree()
        g = self._g.get((TREE, rows))
        if left < 1 or pos + self._hb != self.n or g is None or g.g is None or rows_for(rows, self.ex, self.n) != rows:
            return
        with head_pick(pick_window([pick])):
            if g.key != g._caps():
                return
            a = launch_tree(self, g, table[:left], k, root, rows, lambda s: snapshot_states(s, light=True), _rt().read_later)
        self.tree_ahead = () if a is None else (a,)

    def drop_tree(self) -> None:
        """the pass has not happened: its rows lie past the sequence, the next pass writes over them"""
        held, self.tree_ahead = self.tree_ahead, ()
        for a in held:
            fix_state_n(a.states, a.n)

    def _pass(self, toks, p0, argmax=True, behind=None):
        """one round pass -> (argmax of every row as host ints, outputs); argmax=False (sampled verify): (logits rows [M, V], outputs), no sync.
        behind(outputs): launches to queue behind a captured greedy pass before its tokens are read"""
        n = len(toks)
        multi_ok = True if n == 1 else getattr(self.ex.be, "capture_safe_multi", lambda: True)()
        with head_pick(argmax):                                            # part of the capture key: _gd compares it too
            g = None
            if self.graph and multi_ok:
                g = self._gd(n, tree=True) if isinstance(toks, DraftTree) else self._gd(n)
            held, self.tree_ahead = self.tree_ahead, ()
            if held and held[0].tree is toks and g is not None:
                o = held[0].out                                            # it runs since the draft was queued
            else:
                o = g.run(toks, p0) if g is not None else self._rows(toks, p0, verify=n > 1)
        if argmax and g is not None and "tokens" in o:
            am = o["tokens"].reshape(-1)
            read = am.tolist if behind is None else _rt().read_later(am)   # its copy goes before what follows
            if behind is not None:
                behind(o)
            return read(), o                                               # the one host sync of the round
        lg = o["logits"]
        lg = lg.reshape(-1, lg.shape[-1])[-n:]
        return (token_argmax(lg).tolist() if argmax else lg), o

    def _capture_pool(self):
        """one memory pool for every verify width (the passes run one at a time); a pool whose graphs are all gone is released by torch, so a new handle then"""
        if getattr(self, "_pool", None) is None or not any(o.live() for o in self._g.values()):
            self._pool = _rt().graph_pool_handle()
        return self._pool

    def _gd(self, rows, tree=False):
        at = (TREE, rows) if tree else rows
        g = self._g.get(at)
        if g is None:
            from kyojin_core.backends.cuda.graph_decode import GraphDecode, argmax_pick
            g = self._g[at] = GraphDecode(self.ex, warmups=1, rows=rows, wrap=verify_pass if rows > 1 else None, pool=self._capture_pool, pick=argmax_pick, tree=tree)
        if g.g is not None and g.key != g._caps():                      # a KV capacity change made every captured width stale: drop them all now
            for other in self._g.values():                              # (a score-window-only change parks them for the swap back: _GraphSlot.retire)
                if other.g is not None and other.key != other._caps():
                    other.retire(other._caps())
        return g

    def _ncap(self):
        """captures and eager runs of this decoder's verify graphs: a round that moves it is not a timing reference"""
        return sum(g.n_capture + getattr(g, "n_eager", 0) for g in self._g.values())


class GraphSpec(_SoloState, SpecPolicy):
    _strict = True
    drafts = True
    cold_resume = True                                        # a refused drafter prefix reuse keeps the trunk's hit (generate -> _cold_resume)
    _hb = 0                                                   # head frame base (class default: decoders built without __init__)
    cold_n = 0

    def disk_drafter(self):
        return self.dr

    def __init__(self, ex, drafter, taps, depth: int | None = None, graph: bool | None = None):
        self.ex, self.dr, self.taps = ex, drafter, list(taps)
        if (attach := getattr(drafter, "attach_trunk", None)) is not None:    # a drafter that reads this session's K/V
            attach(ex)
        self.depth = int(depth or _flags.value("spec_depth") or "4")
        self.graph = _graph_mode(ex, graph)
        self.dev = str(getattr(ex.be, "dev", "cuda"))
        self.acc = self.drafted = 0
        self._padded = {}                                     # chain width, (TREE, tree width) -> ms its pad rows have cost (verify_width)
        self.rounds = self.vrounds = self.replays = 0
        self.ctx_off = 0                                      # requests that went past SPEC_MAX_CTX (one-row steps from there)
        self.vram_off = False                                 # the head does not fit next to the trunk KV at this capacity: plain rounds (binder.vram_ok)
        self.pend = TapQueue(_cat, limit=1 << 30)             # taps of rows absorbed while cooling down: fed in ONE head pass when drafting resumes
        self.min_rate = 1.5 if self.graph else 2.0   # graph mode: a verify graph costs ~ 1.2-1.4 decode steps
        self._g = {}                                          # graph mode: rows -> GraphDecode (kept across generate() calls on the same executor)
        self._used = False
        self._hb = 0                                          # head frame base: the head's row 0 is prompt row _hb (> 0 after a cold head resume, see generate)
        self.cold_n = 0                                       # requests that kept a refused prefix hit with a cold head (stats)
        self.pol_last = None
        self.t_decode = 0.0
        self.reserve_floor = 0                                # rows the static KV is sized for at least (SessionPool sets plan_ctx for a single-session pool)
        self.vdepth, self.pcap, self.pstats = self.depth, 0, {}       # vdepth: deepest draft (verify rows armed / reserved / warmed = vdepth + 1)
        self.cost = CostModel()                                        # spec/policy.py: measured verify / draft ms of this decoder (kept across requests: the hardware's)
        clk = getattr(ex.be, "spec_clock", None)                       # backend timer hook (seconds); wall otherwise (every round ends in a host sync)
        self.clock = clk if callable(clk) else time.perf_counter
        self.conf = callable(getattr(type(drafter), "propose_conf", None))
        if policy_enabled() and getattr(drafter, "verify_rows", None) is None:      # the measured controller (kill KYOJIN_SPEC_POLICY=0 at build = nothing armed past
            # the head depth); a composed drafter that names its verify buckets (lookup_mix) picks its own draft count: the fixed path
            self.pcap = self.depth
            if self.conf or is_copy_only(drafter):     # a confidence head drafts past its own depth (deep tier), a copy up to the policy's deepest draft;
                self.pcap = max(self.depth, _pol.draft_cap(drafter, int(policy_config()["maxd"])))      # the cap is fixed here (arming): a 16-token block drafter arms up to its block
            if self.conf:
                drafter.ext = max(0, self.pcap - int(getattr(drafter, "depth", self.depth)))
            self.vdepth = self.pcap

    # what the shared policy (stepper_spec.SpecPolicy) reads of this decoder
    drafter = property(lambda self: self.dr)
    spec_cost = property(lambda self: self.cost)
    spec_depth = property(lambda self: int(self.vdepth) if self.pcap else 0)      # pcap = vdepth when a controller is armed, 0 = none

    def _ctl_args(self):
        own = getattr(self.dr, "conf_open", None)                  # a chain head says how many drafts its first stage runs; a block head drafts its depth
        hd = int(own() if self.conf and own is not None else getattr(self.dr, "depth", self.depth))
        return dict(conf=self.conf, clock=self.clock, head_depth=hd if self.conf else min(hd, self.depth))

    def _calibration_rounds(self, ids, n_new):
        self._timed_text = ids
        self.generate(list(ids), n_new)
        return () if self.graph and not self.vram_off else None        # an eager pass moves the row counters of the state: the learned table stays

    def _time_spec_widths(self, widths=None, **kw):
        """one kept row per round, at the row the state stands at (positions are the graphs' inputs); the next generate() resets it. The drafts are
        priced by the controller's own rounds. A verify graph that does not fit -> plain rounds, never a crash"""
        p = self.n
        return time_rounds(lambda: self.solo_verifier(p, exact=True), widths or range(1, self.vdepth + 2), self._timed_text, _sync, time.perf_counter, rows_kept=1,
                           on_oom=lambda: _oom_plain(self, "verify graph capture"), **kw)

    def _warm_trees(self):
        """capture the tree pass of every width a greedy round may pick (tree.widths), where this target reads trees and the drafter reports alternatives"""
        most = rows_for(draft_tree.width(), self.ex, self.n)
        if most and self.conf and any(hasattr(x, "tree_sources") for x in (self.dr, getattr(self.dr, "head", None))):
            def warm(rows):
                g = self._gd(rows, tree=True)
                return max(0, g.warm - g.seen)
            self._time_spec_widths(draft_tree.widths(most), warm=warm, reps=1, shape=draft_tree.sample)

    def _keep_taps(self, rowtaps, kept, p0, cooling, off):
        """the taps of the `kept` rows of a round to the head (a plain round: they wait in pend) -> (last row taps, its position) or None"""
        got = None
        if rowtaps is not None and int(rowtaps.shape[0]) > 0:
            got = (rowtaps[-1:].clone(), p0 + kept)
        if cooling:
            if rowtaps is not None and not off:
                self.pend.add(self.dr, rowtaps.clone())                      # graph outputs are static buffers
        else:
            self.dr.feed(rowtaps)
        return got

    def _prefill_chunk(self, prompt_len: int = 0) -> int:
        return _default_prefill_chunk(getattr(self.ex, "be", None), prompt_len=prompt_len)

    def _graph_tail_rows(self) -> int:
        """the longest prompt tail past the last mark the graph passes read (_prefill_graph_tail): GRAPH_TAIL_PASSES verify widths (a chat
        template's generation prompt with its reasoning preamble runs past two widths); 0 = eager tail (no graph mode, or a backend whose
        multi-row captures are not safe)"""
        if not self.graph or not getattr(self.ex.be, "capture_safe_multi", lambda: True)():
            return 0
        return GRAPH_TAIL_PASSES * (int(self.vdepth) + 1)

    @property
    def head_on(self) -> bool:
        """the head reads the trunk's taps (vram_off, a head that does not fit next to the trunk KV: not fed, its KV does not grow)"""
        return bool(self.taps) and not self.vram_off

    def _head_calls(self) -> tuple:
        """(prefill_chunk of a head with its own KV (MTP), which takes the taps of every chunk; mark_prefix) of the head, None where it has none"""
        hd = self.head_on
        can_shift = getattr(self.dr, "cold_resume", None) is not None
        return (getattr(self.dr, "prefill_chunk", None) if hd else None,
                getattr(self.dr, "mark_prefix", None) if (hd and (can_shift or not self._hb)) else None)

    def _prefill_graph_tail(self, ids, marks, should_handoff, on_mark, offset):
        """prefill with the last mark m close to the prompt end (a chat prompt's turn cut: the conversation without its generation prompt, a few
        tokens): ids[:m] in prefill chunks, the mark, then the tail rows through the captured verify graphs (all rows kept, like an accepted round)
        instead of one more eager forward (one launch of every kernel of the model for 3-5 rows: ~0.4 s on a 48-layer hybrid MoE on gfx1151).
        The head sees the calls of the split prefill in the same order: mark_prefix(m), on_mark, prefill_chunk(rows up to m), mark_prefix(prompt end),
        then the tail taps go to generate's feed."""
        m = marks[-1]
        first, taps = self.prefill(ids[:m], should_handoff=should_handoff, mark_at=marks[:-1] or None, on_mark=on_mark, offset=offset)
        if self._handoff_pos is not None:
            return first, taps
        if on_mark is not None:
            on_mark()
        pc, mp = self._head_calls()
        if pc is not None and self.taps and int(taps.shape[0]) > 0:
            pc(taps, m - int(taps.shape[0]) - self._hb)
        arm_states(self.ex.state, self.vdepth + 1)                       # state buffers a first prefill created lazily, before a verify graph reads them
        w_max, a, rows, lg = int(self.vdepth) + 1, m, [], None
        while a < len(ids):
            w = min(w_max, len(ids) - a)
            o = self._gd(w).run(ids[a:a + w], a)
            if self.taps:
                rows.append(_cat([o[nm][-w:] for nm in self.taps], -1).clone())     # graph outputs are static buffers
            out = o["logits"]
            lg = out.reshape(-1, out.shape[-1])[-1].clone()
            a += w
        tail = _cat(rows, 0) if rows else out.reshape(-1, out.shape[-1])[:0]
        if self.head_on and pc is None:                                  # heads without prefill_chunk: the trailing taps up to one chunk, as the split prefill keeps
            tail = _cat(tap_tail_add((0, [taps], int(taps.shape[0])), tail, int(taps.shape[0]), self._prefill_chunk(len(ids)))[1], 0)
        if mp is not None and self.taps and int(tail.shape[0]) > 0:
            mp(len(ids), tail[-1:])
        self.last_logits = lg
        return int(token_argmax(lg.reshape(-1))), tail

    def prefill(self, ids, should_handoff=None, mark_at=None, on_mark=None, offset=0, defer_head=False):
        """defer_head: the head calls of the last trunk forward (its pieces before a mark it read past, the marks, the prompt-end mark) are kept in
        self._head_later, same order, for the caller to run after the first token (head_later); the trunk and on_mark are not deferred"""
        self._handoff_pos = None
        self._head_later = []
        mk = mark_points(mark_at)
        if mk and int(offset) < mk[-1] < len(ids) and len(ids) - mk[-1] <= self._graph_tail_rows() and marks_split(self):
            return self._prefill_graph_tail(ids, mk, should_handoff, on_mark, offset)
        ch = self._prefill_chunk(len(ids))
        rd = HeadRead(self, ids, int(offset), ch, mk, on_mark, should_handoff, defer_head)
        o = rd.read()
        if o is None:
            return None, None
        lg = o["logits"]
        if rd.tail is not None:
            taps = _cat(rd.tail[1], 0)
        else:
            taps = rd.last if self.taps else lg[:0]                      # the rows past the last mark (the split prefill's last chunk)
        if rd.mp is not None and int(taps.shape[0]) > 0:
            rd.call(len(ids), rd.mp, len(ids), taps[-1:])
        self.last_logits = lg.reshape(-1, lg.shape[-1])[-1]                 # a sampled first token (generate(pick=...)) reads it
        return int(token_argmax(self.last_logits.reshape(-1))), taps

    def head_later(self):
        """run the head calls prefill(defer_head=True) kept, in their order"""
        hl, self._head_later = getattr(self, "_head_later", None) or [], []
        for fn, args in hl:
            fn(*args)

    def _cold_resume(self, ids, cached):
        """the drafter cannot continue from the prefix hit (its kept taps / marks do not cover `cached`, pooled-block rows it cannot rewind, another
        conversation's tokens): keep the trunk's hit and restart the head on the rows read from here, in its own frame (head row 0 = prompt row
        `cached`, h_{cached-1} taken as the zero row of a fresh prompt). The head sees the new rows only; RoPE scores are relative, so a shifted
        frame drafts like a fresh read of the suffix. The trunk verifies every draft, so the greedy output is the plain one whatever the head proposes."""
        can_shift = getattr(self.dr, "cold_resume", None) is not None
        if not getattr(self, "_cold_said", False):
            self._cold_said = True
            rf = getattr(self.dr, "reuse_refusal", None)
            why = (rf(list(ids), cached) if (rf is not None and (can_shift or not self._hb)) else None) or ("head frame shifted" if self._hb else "refused")
            print(f"[kyojin] spec prefix reuse refused at cached={cached}: {why} (head cold-resumed from the hit)", flush=True)
        self._hb = int(cached)
        self.cold_n += 1
        if can_shift:
            self.dr.cold_resume(ids, cached)
        else:
            self.dr.reset(list(ids)[self._hb:])

    def _prep_decode(self, n_rows, ahead, pick):
        """arm trunk + reserve KV for generate()/resume() before the decode loop"""
        self._handoff_pos, self._used, self.pend = None, True, TapQueue(_cat, limit=1 << 30)
        if self.conf and self.pcap and hasattr(self.dr, "ext"):
            self.dr.ext = 0 if not controlled(pick, self.dr) else max(0, self.pcap - int(getattr(self.dr, "depth", self.depth)))
        arm_states(self.ex.state, self.vdepth + 1)
        if self.graph:
            self._reserve(n_rows + ahead)
        elif hasattr(self.dr, "reserve"):
            self.dr.reserve(n_rows + ahead + self.vdepth + 2)

    def generate(self, ids, n_new, stop=(), emit=None, pick=None, reserve_ahead=None, should_handoff=None, mark_at=None, on_mark=None, cached=0):
        """emit(new tokens) after the first token and after every round (a server streams them); a truthy return ends the generation (client gone / cancel).
        pick(logits row) -> token: a sampled request; it drafts with exact rejection sampling (spec/sampler.py) when pick carries its Sampling
        (make_pick), else no drafting (the T = 1 graph only).
        reserve_ahead: KV rows sized up front past the prompt (None = the whole n_new); past it the KV grows by live length (kv/live.py, a recapture per new cap).
        should_handoff(): optional zero-arg predicate checked between prefill chunks; if truthy before the last chunk, stops prefill cleanly and sets self._handoff_pos.
        mark_at / on_mark: optional split position(s) (< len(ids); an int or several) where on_mark() is called right after prefilling ids[:m], in increasing
        order (turn-boundary prefix snapshots: the earlier turn cuts, then the prompt end's).
        cached: leading prompt tokens already in self.ex.state (prefix hit); prefill starts at `cached` and reuses drafter KV when supported."""
        ids = list(ids)
        cached = int(cached or 0)
        ahead = n_new if reserve_ahead is None else min(n_new, int(reserve_ahead))
        self._begin(cached)
        if cached <= 0:
            self._hb = 0
            self.dr.reset(ids)
        else:
            rp = getattr(self.dr, "reuse_prefix", None)
            if rp is not None:
                can_shift = getattr(self.dr, "cold_resume", None) is not None
                if (self._hb and not can_shift) or not rp(ids, cached):
                    self._cold_resume(ids, cached)
                else:
                    self._hb = int(getattr(self.dr, "hb", 0) or 0)
            else:
                self._hb = 0
                self.dr.reset(ids)
        self._prep_decode(len(ids), ahead, pick)
        if self.graph and self.vram_off:                                    # the head does not fit next to the trunk KV: the plain decoder's T = 1 graph serves the
            return self._plain_decoder().generate(ids, n_new, stop=stop, emit=emit, pick=pick, reserve_ahead=reserve_ahead,   # request (the spec path's one-row rounds cost ~14 % more)
                                                  should_handoff=should_handoff, mark_at=mark_at, on_mark=on_mark, cached=cached)
        first, taps = self.prefill(ids, should_handoff=should_handoff, mark_at=mark_at, on_mark=on_mark, offset=cached, defer_head=True)
        if self._handoff_pos is not None:
            self.head_later()
            return []
        arm_states(self.ex.state, self.vdepth + 1)                           # also arm any state buffers created lazily during first prefill (kda, kpool, qsa)
        if pick is not None:
            first = int(pick(self.last_logits))
        self._prep_decode(len(ids), ahead, pick)
        return self._rounds(ids, first, taps, n_new, stop, emit, pick)

    def resume(self, hist, n_new, stop=(), emit=None, pick=None, reserve_ahead=None, fed=True, tail=None):
        """continue the decode of a request whose prompt and first tokens were read elsewhere (the batch lane's prefill and rounds): the state holds every
        row of `hist` but its last token, the drafter was fed every row's taps and pushed every token of `hist` (the lane's own protocol, the one
        generate leaves after its prefill). The same rounds as generate (fused spec round, policy, BreakEven) from there; emit gets the tokens after
        hist[-1]. fed=False: the drafter missed rows (lanes that decoded plain); a head with `cold_resume` restarts on the row read next, in a
        shifted frame (head row 0 = row len(hist) - 1); tail() = the kept tap rows that end there (or None), which move the frame back over them
        and refill the head. None = not here (no way to restart the head, or it did not fit next to the trunk: the
        lane's own rounds go on)."""
        hist, rows = list(hist), None
        if not fed:                                                    # the drafter did not follow this request: a token-only one (n-gram / lookup) re-reads the tokens
            if not self.taps or getattr(self.dr, "resumes_cold", False):     # such a head needs no past rows: its first round is plain
                self.dr.reset(hist[:-1])
                self.dr.push([hist[-1]])
            elif getattr(self.dr, "cold_resume", None) is None or self.vram_off:
                return None
            else:
                rows = None if tail is None else tail()
                self._hb = len(hist) - 1 - (0 if rows is None else int(rows.shape[0]))
                self.cold_n += 1
                self.dr.cold_resume(hist, self._hb)
                self._be_prior = None                                  # a gate verdict (off / cooling) of other head rows is not this head's
        ahead = n_new if reserve_ahead is None else min(n_new, int(reserve_ahead))
        if self.graph and self.vram_off:
            return None
        self._prep_decode(len(hist), ahead, pick)
        if rows is not None and not self.vram_off:                     # (_prep_decode may just have refused the head's KV) after the head's KV is reserved: the kept rows, all but a draft's worth committed now
            self.dr.feed(rows)
            absorb = getattr(self.dr, "absorb", None)
            if absorb is not None:
                absorb()
        return self._rounds(hist[:-1], hist[-1], None, n_new, stop, emit, pick)

    # ------------------------------------------------------------------ what engine/lone.session_run asks of this decoder
    def verifier(self, p0, pick, cooling, off, step):
        return self.solo_verifier(p0, pick, step=step, keep=lambda i, taps, n0: self._keep_taps(taps, self.n - n0, n0, cooling, off))

    def last_row(self, taps):
        return taps[-1:].clone()

    def draft_oom(self):
        self.pend.rows.clear()
        _oom_plain(self, "draft")

    def _rounds(self, ids, first, taps, n_new, stop, emit, pick):
        return SessionRun(self, ids, first, taps, n_new, stop, pick, ctx_bound=spec_ctx_bound()).run(emit)

    def stats(self):
        return dict(accepted=self.acc, drafted=self.drafted, rounds=self.rounds, verify_rounds=self.vrounds, replays=self.replays, graph=self.graph, spec_ctx_off=self.ctx_off,
                    captures=sum(g.n_capture for g in self._g.values()), **self.pstats)

    def _plain_decoder(self):
        """the PlainDecode of this session's executor (built on first use, kept: its T = 1 graph persists across requests); it resets the states of a request
        that is not a prefix hit like any decoder reused on an executor, so it starts as a used one"""
        pd = getattr(self, "_pd", None)
        if pd is None:
            pd = self._pd = PlainDecode(self.ex, graph=self.graph)
            pd._used = True
        return pd

    _head_cap = 0                                             # positions the head was last admitted for (_reserve)

    def _reserve(self, n):
        """graph mode: the trunk's static KV for n positions (at least reserve_floor, max_ctx in a single-session pool) AND the drafter's own KV
        for the same positions. The warm-up holds both, so the start-up ctx fit (server/fit.py: warm-up OOM -> fit search) counts the head KV
        per slot exactly like the trunk KV; before, the head grew per request after the warm-up (a 245K request could OOM mid-prefill)."""
        from kyojin_core.backends.cuda.graph_decode import reserve
        cap = max(int(n), self.reserve_floor)
        reserve(self.ex, cap + self.vdepth + 1, int(n) + self.vdepth + 1)     # the floor is not for the stores that grow with the rows
        if hasattr(self.dr, "reserve"):
            from kyojin_core.spec.binder import vram_ok
            need = cap + self.vdepth + 2
            kvb = getattr(self.dr, "kv_bytes_per_token", None)     # undeclared (a head on fixed rings): nothing that grows with the context
            # the margin pays the graph pools once: at a capacity already reserved they are resident, so the free memory no longer holds them
            if need <= self._head_cap or vram_ok(getattr(self.ex, "dev", getattr(self, "dev", None)), head_kv_bytes=int(kvb()) * need if callable(kvb) else 0):
                self.dr.reserve(need)                              # an OOM here stays an OOM: the start-up ctx fit (server/fit.py) sizes the head KV per slot
                self._head_cap = max(self._head_cap, need)
            else:
                self.vram_off = True                          # trunk KV is resident at this capacity: the head's weights + KV + verify graphs do not fit next to it

    def warmup(self, ids, extra=64):
        """graph mode: capture the decode graph and every verify graph (rows 2 .. depth + 1) on a throwaway prompt, so no capture lands inside a timed
        generation; the next generate() resets the states. Returns {rows: seconds per replay}."""
        if not self.graph:
            return {}
        from kyojin_core.backends.cuda.graph_decode import reserve
        self._begin(0)
        self._hb = 0
        arm_states(self.ex.state, self.vdepth + 1)
        self.dr.reset(list(ids))
        _, _wtaps = self.prefill(list(ids))
        if hasattr(self.dr, "hdtype") and _rt().owns_array(_wtaps):
            self.dr.hdtype = _wtaps.dtype
        arm_states(self.ex.state, self.vdepth + 1)                           # also arm states created lazily during prefill (kda, kpool, qsa)
        self._reserve(len(ids) + extra)                               # at the capacity requests will use: no recapture later
        p, cost = len(ids), {}
        rows_env = _flags.value("warmup_rows").strip().lower()
        if rows_env in ("0", "none"):                                 # opt-in lazy capture (e.g. prefill-only bench): skip decode/verify/draft capture at startup
            return cost
        if rows_env:
            rows_iter = tuple(sorted({int(x) for x in rows_env.split(",") if x.strip().isdigit() and int(x) >= 1}))
            if not rows_iter:
                return cost
        else:
            rows_iter = (1,) if self.vram_off else tuple(sorted(set(getattr(self.dr, "verify_rows", None) or ()) | set(range(1, self.vdepth + 2))))   # every row count a round can verify: an uncaptured R runs eager (+47 ms on HIP)
        def warm(rows):                                            # eager warm-ups + the capture at the current KV capacity, then the timed replays
            g = self._gd(rows)
            return max(0, g.warm - g.seen) + 1
        self.n, self._timed_text = p, list(ids)                       # a composed drafter names its few verify buckets (off: the plain 1-row graph only)
        cost = {rows: v for rows, (v, _) in self._time_spec_widths(rows_iter, warm=warm).items()}
        self.cost.seed(cost)                                          # the controller's verify table starts from these
        if not rows_env and not self.vram_off:
            self._warm_trees()
        skip_dw = bool(rows_env) and max(rows_iter) <= 1
        dw = None if (self.vram_off or skip_dw) else getattr(self.dr, "warmup", None)      # a graphed head drafter captures its draft graphs too: {"draft<R>": seconds}
        if dw is not None:
            try:
                cost.update({f"draft{r}": c for r, c in (dw(p + extra) or {}).items()})
            except Exception as e:                                    # the head's draft graphs do not fit either
                if "out of memory" not in str(e).lower():
                    raise
                _oom_plain(self, "draft graph capture")
        return cost


TAIL_ROWS_MAX = 32    # PlainDecode: the longest prompt tail past the last mark that may read through T = 1 graph replays (_graph_tail_ok)


class PlainRead(SoloRead):
    """SoloRead of a plain decoder: a short prompt tail past the last mark goes through T = 1 graph replays when they were measured cheaper"""
    ahead_rows = 0

    def forward(self, a, end):
        dec = self.dec
        if not (self.marks and a == self.marks[-1] and end == self.n and dec.graph and end - a <= TAIL_ROWS_MAX):
            return super().forward(a, end)
        if dec._graph_tail_ok(end - a):
            return {"logits": dec._graph_tail(self.ids, a, self.ahead_rows)}
        _sync()                                                    # an eager prompt tail past the last mark: its cost, against T = 1 graph replays (_graph_tail_ok)
        t_tail = time.perf_counter()
        o = super().forward(a, end)
        _sync()
        dt = time.perf_counter() - t_tail
        dec._tail_eager_s = min(dt, getattr(dec, "_tail_eager_s", None) or dt)
        return o


class PlainDecode(_SoloState):
    """greedy plain decode with the GraphSpec surface (generate, reuse across prompts on one executor): the T = 1 CUDA graph when capture-safe.
    copy: the copy-only drafter (spec/drafters.CopyDrafter(copy_only=True)) of a pack without a draft head. A request (greedy, or sampled where arm.controlled allows) then verifies, in one
    multi-row pass, a long match of earlier text when the measured controller (spec/arm.spec_controller) says the copy beats the plain step;
    every other token is this decoder's own plain step on its own KV (the spec-off path: same graph, same KV capacity, same tokens)."""

    def __init__(self, ex, graph: bool | None = None, copy=None):
        self.ex, self.graph = ex, _graph_mode(ex, graph)
        self.dev = str(getattr(ex.be, "dev", "cuda"))
        self._g, self._used, self.t_decode = {}, False, 0.0            # _g: rows -> GraphDecode (1 = the decode step, the copy rounds' widths)
        self.copy = copy if (copy is not None and policy_enabled()) else None
        self.acc = self.drafted = self.rounds = self.vrounds = self.replays = 0
        self.cost = CostModel()                                        # measured plain step / copy verify ms of this decoder (kept across requests)
        self.pol_last = None
        self.clock = getattr(ex.be, "spec_clock", None) or time.perf_counter     # the backend's timer hook, as GraphSpec

    def _prompt_rows(self, ids, p0):
        t, pos = _ids_pos(ids, p0, self.dev)
        return self.ex.run(tokens=t, pos=pos, head_rows="last")

    def verify_width(self, n, most=None):
        """the verify row counts a copy round uses: 4 and the deepest copy + 1. Every graph of the executor is keyed on the KV capacity, which grows
        with the session (kv/live.py); a growth recaptures each width in use on its next round (RTX qwen3-30b-a3b: ~3.5 s inside one request
        with every width 2..8 in use), so two widths bound that to two captures per growth"""
        w = int(policy_config()["maxd"]) + 1
        return 4 if n <= 4 < w else w

    def copy_verifier(self, p, pick=None):
        return self.solo_verifier(p, pick)

    def plain_step(self, tok: int, p: int, pick) -> int:
        """one T = 1 step at position p -> the next token (pick None = the argmax; a sampler stays eager, the layers still graphed)"""
        if self.graph:
            if pick is None:
                return int(self._g[1].step_tokens(tok, p).reshape(-1)[0])           # argmax captured in the graph: one host read
            lg = self._g[1].step(tok, p)
        else:
            _ensure_pos(p + 1)                                         # a T = 1 rope never grows its table itself (no host sync)
            lg = self._prompt_rows([tok], p)["logits"]
        row = lg.reshape(-1, lg.shape[-1])[-1]
        return int(token_argmax(row.reshape(-1))) if pick is None else int(pick(row))

    def generate(self, ids, n_new, stop=(), emit=None, pick=None, reserve_ahead=None, should_handoff=None, mark_at=None, on_mark=None, cached=0):
        """same extras as GraphSpec.generate: emit (stream / cancel), pick (sampled token), reserve_ahead (KV sized up front), should_handoff (between prefill chunks), mark_at/on_mark (turn-boundary snapshot), cached (prefix hit tokens already in state)."""
        ids, stop = list(ids), set(stop)
        cached = int(cached or 0)
        ahead = n_new if reserve_ahead is None else min(n_new, int(reserve_ahead))
        self._begin(cached)
        if self.copy is not None:                                      # verify rows rewind in place: armed before any capture (arming may reallocate)
            arm_states(self.ex.state, int(policy_config()["maxd"]) + 1)
        rd = PlainRead(self, ids, cached, _default_prefill_chunk(getattr(self.ex, "be", None), prompt_len=len(ids)), mark_points(mark_at), on_mark, should_handoff)
        rd.ahead_rows = ahead
        o = rd.read()
        if o is None:
            return []
        lg = o["logits"]
        row = lg.reshape(-1, lg.shape[-1])[-1]
        out = [int(token_argmax(row.reshape(-1))) if pick is None else int(pick(row))]
        if self.graph:
            self._decode_graph(len(ids) + ahead)
        _sync()
        t0 = time.time()
        n0 = len(out)
        ctl = None
        if self.copy is not None:                                      # the stepper engine's copy-only rule (None: arm.controlled refuses the request)
            maxd = int(policy_config()["maxd"])
            ctl = spec_controller(self.copy, maxd, self.cost, (type(self.copy).__name__, maxd), pick, clock=self.clock)
        if ctl is not None:
            ctl.reset(ids + out)
        self.pol_last = ctl
        copy_run(self, out, len(ids), n_new, stop, emit, pick, ctl)
        _sync()
        dt = time.time() - t0
        self.t_decode += dt
        if self.graph and len(out) - n0 >= 4:
            self._step_s = dt / (len(out) - n0)                         # one graph step of this decoder (host emit / pick included: the conservative side)
        return out

    def _decode_graph(self, rows):
        """the T = 1 decode graph, KV sized for `rows` prompt + generated rows (and the verify / copy rows past them): no recapture in the decode loop"""
        from kyojin_core.backends.cuda.graph_decode import reserve
        reserve(self.ex, rows + 1)
        self._gd(1)

    def _graph_tail_ok(self, rows: int) -> bool:
        """read a prompt tail of `rows` rows past the last mark (a pool whose prefill stops there: marks_split) as T = 1 replays of the captured
        decode graph instead of one more eager forward (one launch of every kernel of the model: ~0.4 s for 3-5 rows on a 48-layer hybrid MoE on
        gfx1151), when both costs were measured on this decoder (an eager tail: _tail_eager_s, a decode step: _step_s) and the replays cost less"""
        st, et = getattr(self, "_step_s", None), getattr(self, "_tail_eager_s", None)
        return bool(st and et and rows * st < et)

    def _graph_tail(self, ids, a, ahead):
        """the prompt rows ids[a:] through the T = 1 decode graph (sized as the decode loop sizes it: no recapture there) -> the last row's logits"""
        self._decode_graph(len(ids) + ahead)
        lg = None
        for p in range(a, len(ids)):
            lg = self._g[1].step(ids[p], p)
        return lg


SPEC_MAX_CTX = 0       # no bound: spec ON proven right on Q27 RTX at 245K once the rope tables stopped going stale in captured graphs (8505beca)


def _ensure_pos(n):
    """the rope position tables cover positions < n before an eager step (graph_decode.ensure_positions; a no-op without triton)"""
    from kyojin_core.backends.cuda.graph_decode import ensure_positions
    ensure_positions(n)


def _oom_plain(gs, where) -> None:
    """a device OOM on the speculative path of `gs`: give the cached blocks back, drop to plain rounds for the rest of the session, one line"""
    try:
        _rt().empty_cache()                                  # a no-op without a device; the cached blocks go back to the driver
    except Exception:
        pass
    gs.vram_off = gs.oom_off = True                          # oom_off: an engine may try again once memory came back (a head that never fitted stays off)
    print("[kyojin] spec auto-off: low free VRAM (OOM in %s); plain decode" % where, file=sys.stderr, flush=True)


def spec_ctx_bound() -> int:
    """SPEC_MAX_CTX: no draft round once the context (prompt + generated + verify rows) would pass it; the request goes on with
    one-row steps (the plain path). 0 (default) = no bound."""
    return SPEC_MAX_CTX


def greedy_decoder(ex, drafter=None, depth=None):
    """the shared greedy decoder of one session (keep it for the session: its CUDA graphs persist across prompts).
    With a model head drafter (given, or the Qwen MTP head found by heads.mtp_gqa.auto_drafter): speculative by default (kill flag KYOJIN_SPEC=0). Without one: the
    copy-only drafter (spec/drafters.CopyDrafter(copy_only=True)) under the measured controller: a round copies a long earlier match only when its measured value beats the
    plain step, else it is the plain step (the every-round 3/2-gram lookup stays opt-in, KYOJIN_SPEC=lookup: x1.01 on normal prompts, Qwen3.8 27B RTX 3090).
    Otherwise plain decode (the T = 1 CUDA graph on capture-safe backends, eager steps elsewhere)."""
    v = _flags.value("spec").strip().lower()
    if drafter is None and spec_enabled() and v not in ("lookup", "ngram"):
        from kyojin_core.spec.binder import bind_drafter             # the ONE by-config binder (the pack's own MTP head, ...); n-gram below stays opt-in
        drafter = bind_drafter(None, None, getattr(ex, "be", None), getattr(ex, "dev", None), ex=ex, depth=depth, kinds=("mtp", "dspark", "eagle"))
        if drafter is not None:
            depth = depth or drafter.depth
    if spec_enabled():
        from kyojin_core.spec.lookup_mix import LookupMixDrafter, make_drafter, mix_asked
        if mix_asked() and not isinstance(drafter, LookupMixDrafter):               # KYOJIN_SPEC_LOOKUP=1 set by hand: the head (or none) + prompt lookup, the shared path of every backend
            drafter = make_drafter(drafter)
            depth = max(depth or 0, drafter.depth)
    if drafter is not None and spec_enabled():
        return GraphSpec(ex, drafter, getattr(drafter, "tap_names", []) or [], depth=depth)
    if drafter is None and spec_enabled():
        from kyojin_core.spec.binder import bind_drafter
        drafter = bind_drafter(None, None, getattr(ex, "be", None), getattr(ex, "dev", None), ex=ex, depth=depth, kinds=("ngram",))
        if drafter is not None:
            return PlainDecode(ex, copy=drafter) if is_copy_only(drafter) else GraphSpec(ex, drafter, [], depth=depth)
    return PlainDecode(ex)
