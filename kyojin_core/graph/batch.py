"""Batched decode step over N sessions of one graph: one graph pass with N rows (one row per session, each at its own position).
Row-wise blocks (linear, norms, hc_*, rope, MoE with N*top_k expert rows, head) run ONCE on the stacked [N, ...] tensors, so the weights are read once per step.
Blocks that own per-session state (attention: HCA ring+pool, MLA latent) run per row against that session's own cache and the rows are stacked back.
Backend-generic: only uses the block calls of the backend, no device code. THE batched node walker of every backend: a lazy-array round driver
(graph/round_pass) passes its pass context as `round_pass`."""
from __future__ import annotations

import functools
from collections.abc import MutableMapping
from typing import Any

from .. import arrays
from ..engine.batch_decode_ops import split_rows
from ..engine.decode_plan import compute_seg_offsets, gather_rows, is_array_like, per_session, row_kind, take_rows
from ..ext.mlx import flags as _flags
from . import poshint, side_queue
from .exec import _STREAM16_BLOCKS, Lanes, _to16
from .flat_rows import row_names
from .mrope import FRAMEWORKS, KEY_ROPED, fill_from_delta as mrope_fill, key_ins, prepare as mrope_prepare
from .ops import ops_of as _hooks_for
from .spec import GraphError, node_kwargs
from .tail_rows import MIN_ROWS, is_rows, tail

_UNSET = object()


def _call_batch_pos(be, bf, ins, kw, states, rows, pos_batch, query=None):
    """a `<block>_batch` hook over every session's state; be._batch_pos = the run's device positions (one per row, else None) while it runs. A hook
    returning None hands the node back to the per-session loop. be._query_pos = graph/flat_rows.query_positions of the rows, when some do not exist."""
    prev, prev_q = getattr(be, "_batch_pos", None), getattr(be, "_query_pos", None)
    be._batch_pos, be._query_pos = pos_batch, query
    try:
        return bf(*ins, **kw, states=states, rows=rows)
    finally:
        be._batch_pos, be._query_pos = prev, prev_q


def _cat_rows(parts: list):
    """per-session outputs of a stateful block -> ONE row-stacked tensor when they stack (tensors with the same trailing shape), else the list
    (one entry per session, read back as x[r] by the next stateful block). A per-session width (a k-pool indexer's allow mask [T_i, n_i] over
    that session's own context) cannot be row-stacked across sessions at different positions."""
    if parts:
        h = _hooks_for(parts[0])
        if h is not None:
            return h.cat_rows(parts)
    return list(parts)


class _Named(MutableMapping):
    """the walker's slot list seen by name (Executor.hook reads and may replace values)"""
    def __init__(self, vals: list, idx: dict):
        self.v, self.i = vals, idx

    def __getitem__(self, k):
        if (x := self.v[self.i[k]]) is None:
            raise KeyError(k)
        return x

    def __setitem__(self, k, x):
        self.v[self.i[k]] = x

    def __delitem__(self, k):
        self.v[self.i[k]] = None

    def __iter__(self):
        return (k for k, j in self.i.items() if self.v[j] is not None)

    def __len__(self):
        return sum(1 for _ in self)


def _take_pos(x, kind: int, r: int, lo: int, hi: int):
    """take_rows; the slice of the pass's positions is one the host copy answers (graph/poshint.part)"""
    return poshint.part(x, lo, hi) if kind == 0 and not isinstance(x, list) else take_rows(x, kind, r, lo, hi)


def split_node(be, block: str, ins, kw: dict, ranges: list, NR: int, pos=None, states: list | None = None, host=_UNSET) -> list:
    """one block call per session over its own rows ranges[r] (own be._cur_pos slice of `pos`; own be._host_tokens slice of `host`), both restored after"""
    op, prev = getattr(be, block), getattr(be, "_cur_pos", None)
    bind_host = host is not _UNSET

    def enter(r, lo, hi):
        if pos is not None:
            be._cur_pos = poshint.part(pos, lo, hi)
        if bind_host:
            be._host_tokens = None if host is None else host[lo:hi]

    call = (lambda r, a: op(*a, **kw)) if states is None else (lambda r, a: op(*a, **kw, state=states[r]))
    try:
        return per_session(call, ins, NR, ranges, enter if (pos is not None or bind_host) else None, take=_take_pos)
    finally:
        be._cur_pos = prev
        if bind_host:
            be._host_tokens = host


ROW_LANES = frozenset({"attn_gqa", "attn_gqa_bias_sink", "short_conv", "gated_short_conv"})      # `<block>_batch` hooks that also take the one-row lanes of a pass with prompt slices


def one_row_run(ranges: list):
    """(first, end) of the longest run of neighbouring one-row lanes of a ragged pass, None below two"""
    best = i = 0
    at = None
    while i < len(ranges):
        j = i
        while j < len(ranges) and ranges[j][1] - ranges[j][0] == 1:
            j += 1
        if j - i > max(best, 1):
            best, at = j - i, (i, j)
        i = max(j, i + 1)
    return at


def split_lanes(be, block: str, hook, ins, kw: dict, ranges: list, NR: int, pos, states: list, run: tuple):
    """split_node of a ragged pass with its one-row lanes `run` in one call of the block's N-session hook; None = the hook (or an input that is not
    row-wise) sends every lane back to the loop, no state touched"""
    i, j = run
    kinds = [row_kind(x, NR, len(ranges)) for x in ins]
    if any(isinstance(x, list) or k == 1 for x, k in zip(ins, kinds)):      # rows (a factored table cuts its own) or whole
        return None
    a, b = ranges[i][0], ranges[j - 1][1]
    y = _call_batch_pos(be, hook, [take_rows(x, k, i, a, b) for x, k in zip(ins, kinds)], kw, states[i:j], 1, pos[a:b])
    if y is None:
        return None
    rest = lambda lo, hi: split_node(be, block, ins, kw, ranges[lo:hi], NR, pos, states[lo:hi]) if hi > lo else []
    return [*rest(0, i), y, *rest(j, len(ranges))]


class StepPlan:
    """Precompiled per-(graph, weights, program) execution plan for run_batch."""
    __slots__ = (
        "val_idx", "n_vals", "out_slots", "pos_idx", "rope_pos_idx", "head_rows_idx",
        "wants_rope", "has_row_select", "logits_node", "blocks", "state_blocks", "steps", "sides", "tail", "tail_in",
        "row_names",
    )

    def __init__(self, g, w, prog, bind: bool = True, extra_keep: tuple = (), side_ok=None):
        """bind False: node weights are resolved at every pass (lazy backends load / re-plan them), not held by the plan; side_ok: graph/side_queue.plan's `ok`,
        the steps then come in the order of a pass over two queues"""
        from .program import Span, fallback_drops
        raw_steps = prog.steps if prog is not None else g.nodes
        self.sides = None if side_ok is None else side_queue.plan(raw_steps, side_ok)
        if self.sides is not None:
            raw_steps = self.sides.steps
        val_idx: dict[str, int] = {}
        _slot = lambda name: val_idx.setdefault(name, len(val_idx))
        for v in (*(getattr(g, "inputs", ()) or ()), "pos", "rope_pos", "head_rows", *g.outputs):
            _slot(v)
        for s in raw_steps:
            for n in (s.nodes if isinstance(s, Span) else (s,)):
                for v in (*n.ins, *n.outs):
                    _slot(v)
            for v in (*s.ins, *s.outs):
                _slot(v)

        blocks, bmap, state_blocks, sbmap = [], {}, [], {}
        rp_idx = val_idx["rope_pos"]

        def _compile_node(n):
            b = n.block
            if (op_i := bmap.get(b)) is None:
                op_i = bmap[b] = len(blocks); blocks.append(b)
            bop_i = -1
            if n.state and (bop_i := sbmap.get(b)) is None:
                bop_i = sbmap[b] = len(state_blocks); state_blocks.append(b)
            in_idxs = tuple(val_idx[v] for v in n.ins)
            rope_in = tuple(rp_idx if v == "pos" else val_idx[v] for v in n.ins) if (b == "rope_heads" and "pos" in n.ins) else None
            out_idxs = tuple(val_idx[v] for v in n.outs)
            return (n, op_i, bop_i, in_idxs, rope_in, node_kwargs(n, w) if bind else None, n.state, out_idxs, out_idxs[0] if len(out_idxs) == 1 else -1,
                    b == "row_select")

        last = {v: i for i, s in enumerate(raw_steps) for v in s.ins} if self.sides is None else self.sides.last_readers()
        dead = {}
        for v, i in last.items():
            dead.setdefault(i, []).append(v)
        keep = set(g.outputs) | set(extra_keep)
        steps = []
        for i, s in enumerate(raw_steps):
            drops = tuple(val_idx[v] for v in dead.get(i, ()) if v not in keep)
            if isinstance(s, Span):
                s_ins = set(s.ins)
                req_in = tuple((v, val_idx[v]) for v in dict.fromkeys(s.ins))
                amb_in = tuple((v, val_idx[v]) for v in ("pos", "rope_pos", "head_rows", "tokens") if v not in s_ins and v in val_idx)
                inner = [tuple(val_idx[v] for v in dead if v not in keep) for dead in fallback_drops(s)]      # freed when the span runs node by node
                steps.append((True, s, tuple(zip(map(_compile_node, s.nodes), inner)), req_in, amb_in,
                              any(n.state for n in s.nodes), any(n.block == "row_select" for n in s.nodes), drops))
            else:
                steps.append((False, _compile_node(s), drops))

        self.tail, names = tail(raw_steps, keep)
        self.tail_in = tuple(val_idx[v] for v in names)
        self.val_idx, self.n_vals = val_idx, len(val_idx)
        self.pos_idx, self.rope_pos_idx, self.head_rows_idx = val_idx["pos"], rp_idx, val_idx["head_rows"]
        self.out_slots = tuple((o, val_idx[o]) for o in g.outputs)
        self.wants_rope = "rope_pos" in tuple(getattr(g, "inputs", ()) or ())
        self.has_row_select = any(n.block == "row_select" for n in g.nodes)
        self.logits_node = next((n for n in g.nodes if "logits" in n.outs), None)
        self.blocks, self.state_blocks, self.steps = tuple(blocks), tuple(state_blocks), tuple(steps)
        self.row_names = None                     # flat_rows.row_names of g, filled by the first pass that reads flat rows


def _get_step_plan(g, w, prog, bind: bool = True, extra_keep: tuple = (), side_ok=None) -> StepPlan:
    gd = getattr(g, "__dict__", None)
    if gd is None:
        return StepPlan(g, w, prog, bind, extra_keep, side_ok)
    slot, key = ("_batch_plan" if side_ok is None else "_batch_plan_side", w) if bind else ("_batch_plan_lazy", (len(g.nodes), extra_keep))
    cached = gd.get(slot)
    if cached is not None and (cached[0] is key if bind else cached[0] == key) and cached[1] is prog:
        return cached[2]
    plan = StepPlan(g, w, prog, bind, extra_keep, side_ok)
    gd[slot] = (key, prog, plan)
    return plan


def _with_positions(run):
    """the run's positions are copied to the host once, for every session and node (graph/poshint). be._cur_half: is this pass under the 16-bit rule of
    `reads` (set once its embedding ran); None outside run_batch"""
    @functools.wraps(run)
    def published(execs, *a, **kw):
        be = execs[0].be
        prev, be._cur_half = poshint.enter(be, kw.get("pos")), False
        try:
            return run(execs, *a, **kw)
        finally:
            be._cur_half = None
            poshint.leave(be, prev)
    return published


@_with_positions
def run_batch(execs: list, _times: dict = None, seg_lens: list = None, head_idx=None, rows: int = 1, keep_rows: bool = False, arena=None, slots=None, round_pass=None,
              flat=None, reads: bool = False, **inputs) -> dict:
    """execs: one graph.Executor per session (they hold the per-session state). inputs: tokens [N], pos [N] (row i = session i). Returns graph outputs with N rows.
    MIXED step (seg_lens, head_idx): session i owns seg_lens[i] consecutive rows of tokens / pos (1 = a decode row, T > 1 = a prefill slice of that session, rows in
    position order); the row-wise blocks run ONCE on all S = sum(seg_lens) rows (weights read once for decode and prefill), the stateful blocks run per session on its own
    rows. head_idx = the rows the head is needed on (decode rows, the last row of a prefill slice that ends the prompt); the head then returns len(head_idx) rows.
    Without seg_lens: `rows` rows per session (1 = the pure decode batch; M > 1 = a batched speculative verify of [last, d1 .. d(M-1)] per session), head on every row.
    A stateful block whose backend has `<block>_batch` (equal segments) runs as ONE call over all sessions (states list + rows per session),
    e.g. gdn_batch: projections once over all rows, recurrence per session (2.00x 4-user RTX 53.5 -> 106.7 tok/s, 30.66 tok/s Strix, passkey OK).
    keep_rows (a drafter reads taps on every row): a row_select node keeps all rows and only the head node sees head_idx rows, so taps placed after
    row_select (GLM "hn", Qwen4Exp "xr") cover the whole prefill slice instead of its head rows.
    round_pass (graph/round_pass.RoundPass): a lazy-array round. Weights are read per pass, positional stateless blocks run per session, batch hooks
    only on uniform rows (compile_safe ones while traced), it receives the taps and the per-lane cuts, and the return value is the round_pass.out value.
    flat (graph/flat_rows.FlatRows): a verify with another number of drafts per session. Inputs and outputs hold its flat rows, stateful blocks see
    flat.M rows a session.
    reads: prompt rows in the pass. On a backend whose embedding hands out 16 bits, what a block computes stays 16 bits (its products read and write nothing
    else) and only the residual sums are fp32: the decode rows beside the prompt keep the residual of a decode step, without a cast
    and an fp32 copy around every product."""
    rp_ = round_pass
    e0, n_sess = execs[0], len(execs)
    uniform = seg_lens is None
    if seg_lens is None:
        r0 = int(rows)
        seg_lens, ranges, N, eq_segs = [r0] * n_sess, [(r.start, r.stop) for r in split_rows(range(r0 * n_sess), n_sess, r0)], r0 * n_sess, True
    else:
        seg_lens = [int(x) for x in seg_lens]
        assert len(seg_lens) == n_sess
        r0 = seg_lens[0]
        offs, N = compute_seg_offsets(seg_lens)
        ranges, eq_segs = list(zip(offs[:-1], offs[1:])), all(sl == r0 for sl in seg_lens)
    if getattr(e0, "_wplan", None) is not None:
        e0._plan_weights()
    g, be = e0.g, e0.be
    pos_all = inputs.get("pos") if flat is None else flat.pos
    run_hooks = _hooks_for(inputs.get("tokens")) or _hooks_for(pos_all)
    slice_pos = rp_ is None and run_hooks is not None and run_hooks.POS_CONTIGUOUS   # a plain pass on a pos[0]-offset rope
    prog = getattr(e0, "_prog", None)
    patches = getattr(e0, "patch", None) or {}                     # a patched node runs on its own: no fused spans
    bind = rp_ is None
    extra_keep = () if bind or rp_.out in g.outputs else (rp_.out,)
    queue = side_queue.open_queue(be) if bind and _times is None else None      # a captured step: the routed experts beside the rest of their layer
    plan = _get_step_plan(g, e0.w, prog if _times is None and not patches and not slice_pos else None, bind, extra_keep, None if queue is None else be.side_ok(e0.w))
    vals, val_idx = [None] * plan.n_vals, plan.val_idx
    for k, v in inputs.items():
        if (idx := val_idx.get(k)) is not None:
            vals[idx] = v
    if flat is not None:
        if plan.row_names is None:                             # a walk of every node: once a plan, not once a pass
            plan.row_names = row_names(g.nodes)
        flat.open(plan.row_names, (*g.outputs, *extra_keep))
        flat.held[plan.pos_idx] = flat.pos
        if plan.wants_rope and vals[plan.rope_pos_idx] is None:   # one delta a session: laid out over the grid, then its rows
            grid = {"pos": flat.pos}
            mrope_fill(grid, g, [getattr(ex, "rope_delta", 0) for ex in execs], seg_lens)
            if grid.get("rope_pos") is not None:
                mrope_prepare(grid, getattr(g, "config", None) or {}, be)
                gp = grid["rope_pos"]
                ax = gp.ndim - 1 if (gp.ndim == 2 and gp.shape[0] == 3 and gp.shape[1] == flat.pos.shape[0]) else 0
                flat.held[plan.rope_pos_idx], vals[plan.rope_pos_idx] = gp, run_hooks.gather(gp, flat.fi, ax)
    if plan.wants_rope or "rope_pos" in inputs:
        mvals = {"pos": vals[plan.pos_idx]}
        if vals[plan.rope_pos_idx] is not None:
            mvals["rope_pos"] = vals[plan.rope_pos_idx]
        mrope_fill(mvals, g, [getattr(ex, "rope_delta", 0) for ex in execs], seg_lens)
        if mvals.get("rope_pos") is not None:
            mrope_prepare(mvals, getattr(g, "config", None) or {}, be)
            vals[plan.rope_pos_idx] = mvals["rope_pos"]
    rp = vals[plan.rope_pos_idx]
    use_rope_pos = rp is not None and type(rp).__module__.split(".", 1)[0] in FRAMEWORKS
    vals[plan.head_rows_idx] = "all" if rp_ is None else rp_.head  # one logits row per session (mixed: head_idx rows, picked below)
    sel_head_node = None                                          # graphs without a row_select node (Qwen3.5): the head node itself must see only the needed rows
    if head_idx is not None:
        if run_hooks is not None:
            head_idx = run_hooks.as_index_tensor(head_idx, inputs["tokens"])   # a static device index under a capture (MixGraphDecode)
        if keep_rows or not plan.has_row_select:
            sel_head_node = plan.logits_node

    ops = [getattr(be, b) for b in plan.blocks]
    batch_ops = [getattr(be, b + "_batch", None) for b in plan.state_blocks] if plan.state_blocks else ()
    node_aware = bool(getattr(e0, "_node_aware", False)) or (rp_ is not None and getattr(be, "_batch_pool", None) is not None)
    batch_ok = eq_segs and (rp_ is None or uniform)                # lazy rounds: a ragged pass may still cut lanes, no batch hook
    # prompt slices of several lengths, the row-wise part of the recurrent layers once over all rows, as equal slices have it. auto: where the hook says so (`packs`;
    # 8 prompts of 200..202 rows, 24 layers, RTX 3090: whole pass 103 -> 49 ms; a 35B MoE, 8 x 211 rows 358 -> 293, 8 x 92 rows 251 -> 173, KL to each prompt read
    # alone 1.3e-2 at most, session by session 2.4e-2; gfx1151: 16 prompts of 138..169 rows 1970 -> 1484 ms, 3 decode rows beside a prompt slice of 509 rows
    # 472 -> 442, of 2045 rows 1184 -> 1153: the weights are read once, not once for the decode rows and once for the slice)
    ragged = _flags.value("ragged_rec") if rp_ is None and not eq_segs else "0"
    traced = rp_ is not None and rp_.traced
    lane_run = one_row_run(ranges) if rp_ is None and not eq_segs else None
    capture = e0.capture if rp_ is not None and rp_.caps is not None else None
    hook = getattr(e0, "hook", None)
    h_pos = _hooks_for(pos_all)
    pos_row = h_pos is not None and h_pos.is_row_tensor(pos_all, N)
    pos_batch = pos_all if pos_row else None
    ex_states = [ex.state for ex in execs] if plan.state_blocks else ()
    timed = _times is not None
    if timed:
        import time as _time

    def _run_per_session(block, ins, kw, states, out_idxs, out0):
        if rp_ is None:
            res = split_node(be, block, ins, kw, ranges, N, pos_all if pos_row else None, states)
        else:
            lane_cut = bool(getattr(be, "_ced_ragged", False))    # the caller re-slices its ragged stream after a per-lane cut (CED): lanes may cut their own segment
            be._multi_lane = n_sess > 1 and not lane_cut          # lanes share one row block the caller cannot re-slice: a block that cuts rows (CED) must run exact
            try:
                res = split_node(be, block, ins, kw, ranges, N, pos_all, states, rp_.host if flat is None else flat.host)
            finally:
                be._multi_lane = False
            if lane_cut and not uniform and block == "attn_mla_dsa":
                new = [int((o[0] if isinstance(o, tuple) else o).shape[0]) for o in res]
                if new != [hi - lo for lo, hi in ranges]:
                    be._cut_seg = new                             # cut every other row-wise value of the stream to these segments
        return gather_rows(res, len(out_idxs), out0 < 0, _cat_rows)

    def _apply_cut(new_seg):
        """a block cut some lanes' segments to `new_seg` rows (their LAST rows): every row-wise value, the positions, offsets and head rows follow"""
        nonlocal ranges, N, pos_all
        keep = [r for (_, hi), ns in zip(ranges, new_seg) for r in range(hi - ns, hi)]
        kx = rp_.int32(keep)
        for j, a in enumerate(vals):
            if j != plan.head_rows_idx and is_array_like(a) and a.ndim > 0 and a.shape[0] == N:
                vals[j] = a[kx]
        pos_all = pos_all[kx]
        offs, N = compute_seg_offsets(new_seg)
        ranges = list(zip(offs[:-1], offs[1:]))
        vals[plan.head_rows_idx] = rp_.recut(keep, new_seg, offs, pos_all)

    def _take(names):
        for o in names:
            if o in capture and (x := vals[val_idx[o]]) is not None:
                rp_.caps[o] = x

    def _run_one_node(np):
        n, op_i, bop_i, in_idxs, rope_in, kw, state_key, out_idxs, out0, is_rs = np
        if timed:
            if run_hooks is not None:
                run_hooks.sync_device()
            _t0 = _time.time()
        if kw is None:
            kw = node_kwargs(n, e0.w)
        idxs = rope_in if (use_rope_pos and rope_in is not None) else in_idxs
        n_in = len(idxs)
        ins = (vals[idxs[0]],) if n_in == 1 else ((vals[idxs[0]], vals[idxs[1]]) if n_in == 2 else [vals[j] for j in idxs])
        if use_rope_pos and n.block in KEY_ROPED:                 # on the rows' layout, before a grid: kv, pos and rope_pos line up
            ins = key_ins(n, ins, vals[plan.rope_pos_idx])
        grid = flat is not None and (bool(state_key) or ((rp_ is not None or slice_pos) and ("pos" in n.ins or "rope_pos" in n.ins)))
        if grid:                                                  # every session's own block of flat.M rows
            ins = tuple(flat.grid(run_hooks, v, j, x) for v, j, x in zip(n.ins, idxs, ins))
            if rp_ is not None:
                be._host_tokens = flat.host
        half = be._cur_half and n.block in _STREAM16_BLOCKS
        if half and n.block == "add":
            ins = (_hooks_for(ins[0]).cast(ins[0], "float32"), *ins[1:])
        elif half and n.block == "rmsnorm" and e0._rms_out16():
            kw = {**kw, "out16": True}
        head = vals[plan.head_rows_idx] if not cut else None
        if n.block == "lm_head" and not plan.has_row_select:
            if isinstance(head, str):
                if head == "last":
                    ins = (ins[0][-1:],) + tuple(ins[1:])         # a graph without row_select (Executor.run_step rule)
            elif head is not None:
                ins = (ins[0][head],) + tuple(ins[1:])
        if node_aware:                                            # as ProgramExecutor._run_node: node-aware backends (residual add + norm fusion) see the node
            be._cur = n
            be._cur_plain, be._cur_multi = False, n_sess > 1 or arena is not None
        if sel_head_node is n:                                    # the lm_head over a whole prefill slice would be S x vocab logits: keep only the rows asked for
            ins = [x[head_idx] if ((hx := _hooks_for(x)) is not None and hx.is_row_tensor(x, N)) else x for x in ins]
        if is_rs and head_idx is not None and not keep_rows and not cut:
            out = ins[0][head_idx]                                # the head runs on the needed rows only (never on a whole prefill slice)
        elif state_key and arena is not None:                     # slot arena (graph/arena.py): every state read through the device slot table, one call over all rows
            bf = getattr(arena, n.block + "_batch", None) or batch_ops[bop_i]      # an arena may bring the block over its own store (a draft head's)
            if bf is None:
                raise AttributeError(f"{type(be).__name__} has no {n.block}_batch")
            out = _call_batch_pos(be, bf, ins, kw, arena.states_for(state_key, slots), r0, pos_batch, flat.query if grid else None)
            if out is None:
                raise GraphError(f"{n.id}: no arena path")
        elif state_key and n_sess > 1 and (bf := batch_ops[bop_i]) is not None and batch_ok and (not traced or getattr(bf, "compile_safe", False)) \
                and (out := _call_batch_pos(be, bf, ins, kw, [st[state_key] for st in ex_states], r0, pos_batch,
                                            flat.query if grid else None)) is not None:
            pass
        elif state_key and ragged != "0" and getattr(bf := batch_ops[bop_i], "ragged", False) \
                and (ragged == "1" or (packs := getattr(bf, "packs", None)) is not None and packs(be)) \
                and (out := bf(*ins, **kw, states=[st[state_key] for st in ex_states], rows=[hi - lo for lo, hi in ranges])) is not None:
            pass
        elif state_key and lane_run and pos_row and out0 >= 0 and n.block in ROW_LANES and (bf := batch_ops[bop_i]) is not None \
                and (res := split_lanes(be, n.block, bf, ins, kw, ranges, N, pos_all, [st[state_key] for st in ex_states], lane_run)) is not None:
            out = _cat_rows(res)
        elif state_key:
            out = _run_per_session(n.block, ins, kw, [st[state_key] for st in ex_states], out_idxs, out0)
        elif (rp_ is not None or slice_pos) and n_sess > 1 and "pos" in n.ins:
            # a positional block without state (rope_heads: one offset pos[0], rows at pos[0] + i) is only right for ONE session's contiguous rows
            if uniform and (sf := getattr(be, n.block + "_sessions", None)) is not None and (not traced or getattr(sf, "compile_safe", False)) \
                    and (out := sf(*ins, **kw, sessions=n_sess, rows=r0)) is not None:
                pass                                              # hook: the positional block for all sessions at once (per-session offsets)
            else:
                out = _run_per_session(n.block, ins, kw, None, out_idxs, out0)
        else:
            out = ops[op_i](*ins, **kw)
        if half and n.block != "add":
            out = _to16(out)
        elif reads and n.block == "embed":
            be._cur_half = arrays.of(out).is_fp16(out)
        if node_aware:
            be._cur, be._cur_multi = None, False
        if patches and n.id in patches:
            out = patches[n.id](out)
        if out0 < 0 and len(out) != len(out_idxs):
            raise GraphError(f"{n.id}: block {n.block} returned {len(out)} values for {len(out_idxs)} outputs")
        if grid:
            back = [flat.flat(run_hooks, v, j, x) for v, j, x in zip(n.outs, out_idxs, (out,) if out0 >= 0 else out)]
            out = back[0] if out0 >= 0 else back
            if rp_ is not None:
                be._host_tokens = rp_.host
        if rp_ is not None and getattr(be, "_cut_seg", None) is not None:
            ns, be._cut_seg = be._cut_seg, None
            _apply_cut(ns)
        if out0 >= 0:
            vals[out0] = out
        else:
            for j, o in zip(out_idxs, out):
                vals[j] = o
        if capture:
            _take(n.outs)
        if hook:
            hook(n, _Named(vals, val_idx))
        if timed:
            if run_hooks is not None:
                run_hooks.sync_device()
            _times[n.block] = _times.get(n.block, 0.0) + _time.time() - _t0

    def _lanes_call(n, ins, kw, fold=None):
        """a stateful node of a fused span over all sessions: its hook (arena or a list of states), else (nothing to fold) the per-session loop"""
        bf = (getattr(arena, n.block + "_batch", None) if arena is not None else None) or getattr(be, n.block + "_batch", None)
        out = None if bf is None else _call_batch_pos(be, bf, ins, {**kw, **(fold or {})},
                                                      arena.states_for(n.state, slots) if arena is not None else [st[n.state] for st in ex_states], r0, pos_batch)
        if out is not None or fold:
            return out
        if arena is not None:
            raise GraphError(f"{n.id}: no arena path")
        return _cat_rows(split_node(be, n.block, ins, kw, ranges, N, pos_all if pos_row else None, [st[n.state] for st in ex_states]))

    def _run_front(head, s, req_in, amb_in, node_plans) -> int:
        """the stateless first nodes of a stateful span in their own launch, every row at its own position -> how many nodes that was. Rows of unequal lanes in
        their grid form, as the nodes with a position take them"""
        svals = {k: vals[j] for k, j in (*req_in, *amb_in) if vals[j] is not None}
        if flat is not None:
            svals = {k: flat.grid(run_hooks, k, val_idx[k], x) for k, x in svals.items()}
        r = head(be, s, svals, e0.w)
        if r is None:
            return 0
        outs, rest = r
        made = [o for n in s.nodes[:len(s.nodes) - len(rest)] for o in n.outs]
        if capture and any(o in capture for o in made):
            return 0
        for k, x in outs.items():
            vals[val_idx[k]] = x if flat is None else flat.flat(run_hooks, k, val_idx[k], x)
        done = len(s.nodes) - len(rest)
        gone = {j for _, dead in node_plans[:done] for j in dead} - {val_idx[k] for k in outs}
        for j in gone:
            vals[j] = None
            if flat is not None:
                flat.held.pop(j, None)
        return done

    span_lanes = Lanes(_lanes_call) if (arena is not None or n_sess > 1) and batch_ok and pos_batch is not None and r0 == 1 else None
    fast_stateless = rp_ is None and not reads and not node_aware and not timed and sel_head_node is None and not patches and not hook and not slice_pos
    watch = None if rp_ is None else rp_.watch                     # the round driver's per-step hook: (step, value of a name) before / after
    # (never in a pass over two queues: the gather of the head's rows would run on one of them while the other reads the value it makes, or the one it frees)
    cut, cut_at = False, plan.tail if reads and N > MIN_ROWS and head_idx is not None and rp_ is None and plan.sides is None and not patches and not hook else len(plan.steps)
    whole = {}
    for i, step in side_queue.walk(plan.steps, plan.sides, queue):
        if i == cut_at and all(is_rows(vals[j], N) for j in plan.tail_in):      # what is left only feeds the head: on the head's rows (graph/tail_rows)
            cut, sel_head_node = True, None
            whole = {j: vals[j] for _, j in plan.out_slots if j in plan.tail_in}      # a drafter's tap that the tail reads too: handed out with every row
            for j in plan.tail_in:
                vals[j] = vals[j][head_idx]
        if watch is not None:
            watch.before(step[1] if step[0] else step[1][0])
        if step[0]:
            _, s, node_plans, req_in, amb_in, has_state, has_rs, drops = step
            no_sel = not has_rs and (sel_head_node is None or not any(sel_head_node is n for n in s.nodes))
            stateless = s.fn is not None and not has_state and no_sel
            if rp_ is not None and stateless:                      # a captured value internal to the span (drafter tap fused with the final norm) only exists node by node
                stateless = not (n_sess > 1 and any("pos" in n.ins for n in s.nodes)) and \
                    not (capture and any(o in capture and o not in s.outs for n in s.nodes for o in n.outs))
            many = rp_ is None and not stateless and span_lanes is not None and no_sel and getattr(s.fn, "lanes", False)
            solo = rp_ is None and not stateless and s.fn is not None and n_sess == 1 and arena is None and no_sel and flat is None
            if stateless or solo or many:
                svals = {k: vals[j] for k, j in req_in}
                for k, j in amb_in:
                    if (v := vals[j]) is not None:
                        svals[k] = v
                if stateless:
                    r = s.fn(be, s, svals, e0.w, e0.state)
                else:                                             # the N-session hooks (many), or one session: its state IS e0.state -> the fused span runs as in Executor.run
                    prev_pos = getattr(be, "_cur_pos", None)
                    if pos_row:
                        be._cur_pos = pos_all
                    try:
                        r = s.fn(be, s, svals, e0.w, span_lanes if many else e0.state)
                    finally:
                        be._cur_pos = prev_pos
            else:
                r = None
            if r is not None:
                for k, v in r.items():
                    vals[val_idx[k]] = v
                if capture:
                    _take(s.outs)
            else:
                head = getattr(s.fn, "front", None) if rp_ is not None and has_state and no_sel and not timed and not patches and not hook else None
                done = _run_front(head, s, req_in, amb_in, node_plans) if head is not None else 0
                for np, dead in node_plans[done:]:
                    _run_one_node(np)
                    for j in dead:
                        vals[j] = None
                        if flat is not None:
                            flat.held.pop(j, None)
        else:
            _, np, drops = step
            if fast_stateless and not np[6] and not np[9]:
                _, op_i, _, in_idxs, rope_in, kw, _, out_idxs, out0, _ = np
                idxs = rope_in if (use_rope_pos and rope_in is not None) else in_idxs
                n_in = len(idxs)
                if n_in == 1:
                    out = ops[op_i](vals[idxs[0]], **kw)
                elif n_in == 2:
                    out = ops[op_i](vals[idxs[0]], vals[idxs[1]], **kw)
                else:
                    out = ops[op_i](*[vals[j] for j in idxs], **kw)
                if out0 >= 0:
                    vals[out0] = out
                else:
                    for j, o in zip(out_idxs, out):
                        vals[j] = o
            else:
                _run_one_node(np)
        if watch is not None:
            watch.after(step[1] if step[0] else step[1][0], lambda name: vals[val_idx[name]])
        for j in drops:
            vals[j] = None
            if flat is not None:
                flat.held.pop(j, None)
    if flat is not None:
        flat.held.clear()                                          # its owner outlives the pass: a grid form left here would stay in a capture's shared pool
    return {o: whole.get(j, vals[j]) for o, j in plan.out_slots} if rp_ is None else vals[val_idx[rp_.out]]
