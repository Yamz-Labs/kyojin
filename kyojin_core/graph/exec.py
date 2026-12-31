"""Run a Graph on a Backend, block by block. The executor knows nothing about models: per node it resolves the weights
by name, calls `backend.<block>(*inputs, **params, **weights, state=...)` and stores the outputs."""
from __future__ import annotations

import time
from typing import Any, Callable

from kyojin_core import arrays
from .mrope import fill_from_delta as mrope_fill, node_ins, prepare as mrope_prepare, ropes_keys
from .tree_rows import TREE, reads_tree
from .tail_rows import MIN_ROWS, is_rows, tail
from .spec import CATALOG, Graph, GraphError, node_kwargs  # noqa: F401  (CATALOG re-exported: tools/determinism_probe)


from kyojin_core.backend import Backend, BlockUnsupported  # noqa: F401  (one exception for every backend)
from kyojin_core.graph import launch_order, poshint, side_queue


def _implements(backend, block: str) -> bool:
    if isinstance(backend, Backend):
        return block in backend.implemented() or block in backend.blocks()
    return callable(getattr(backend, block, None))


def _pattern_claims(graph: Graph, backend) -> frozenset:
    """ids of the nodes a backend fused_patterns span already covers (a later IR pass must leave them alone)."""
    fp = getattr(backend, "fused_patterns", None)
    pats = fp() if callable(fp) else None
    if not pats:
        return frozenset()
    from .program import Span, compile_program
    return frozenset(n.id for s in compile_program(graph, pats).steps if isinstance(s, Span) for n in s.nodes)


def missing_blocks(graph: Graph, backend) -> set:
    if isinstance(backend, Backend):                       # spec v2 subclasses inherit a stub per block: count only the overridden ones
        return graph.required_blocks() - backend.implemented() - set(backend.blocks())
    return {b for b in graph.required_blocks() if not callable(getattr(backend, b, None))}


_STREAM16_BLOCKS = frozenset(("rmsnorm", "dense_mlp", "moe_experts", "add", "kda", "gdn", "attn_mla", "attn"))


def _to16(out):
    return arrays.of(out).to_fp16_stream(out)


class _Seg:
    """A run of stateless graph items [i0, i1] executed as one compiled function (Executor._seg_plan)."""
    __slots__ = ("i0", "i1", "items", "ins", "outs", "fn", "bad", "produced")

    def __init__(self, i0, i1, items, ins, outs):
        self.i0, self.i1, self.items, self.ins, self.outs = i0, i1, items, ins, outs
        self.fn = None
        self.produced = None
        self.bad = None                                      # why tracing failed: the segment then runs eagerly for good


def ir_passes(graph: Graph, backend) -> Graph:
    """the graph an Executor on `backend` runs: the fused forms it implements in place of the nodes they cover (those ids are gone from it)"""
    from .fuse_mhc import fuse_mhc                                # IR pass: mHC sites -> fused blocks, only if this backend implements them
    fg, built = fuse_mhc(graph), graph if graph.source is None else graph.source
    if not missing_blocks(fg, backend):
        graph = fg
    if "moe_route" in graph.required_blocks() and _implements(backend, "moe_decode"):   # IR pass: MoE decode sites -> moe_decode
        from .fuse_moe import fuse_moe
        graph = fuse_moe(graph, skip=_pattern_claims(graph, backend))
    if "stream_write" in graph.required_blocks() and _implements(backend, "stream_write_read"):   # IR pass: a stream write + the reads after it
        from .fuse_stream import fuse_stream
        graph = fuse_stream(graph, skip=_pattern_claims(graph, backend))
    if _implements(backend, "linear_pe") and {"linear", "rmsnorm"} & graph.required_blocks():   # IR pass: GEMV prologue / epilogue
        from .fuse_gemv import fuse_gemv
        graph = fuse_gemv(graph, skip=_pattern_claims(graph, backend))
    if graph is not built and graph.source is None:
        graph.source = built                              # its plan speaks for the graph the loader planned (backends/plan_verdict)
    return graph


def state_prefix(nodes):
    """the nodes up to the last stateful one, all of them when none is: what a state-only run of a layer needs"""
    idx = [i for i, n in enumerate(nodes) if n.state]
    return nodes[:idx[-1] + 1] if idx else nodes


class Executor:
    """weights: callable name -> tensor (or None when absent) ; new_state: callable (slot, spec) -> state object"""
    rope_delta = 0                                        # M-RoPE delta of the session (set by SessionPool.set_rope_delta); 0 = none

    def __init__(self, graph: Graph, backend, weights: Callable[[str], Any], new_state: Callable[[str, dict], Any] = None, hook: Callable = None):
        tm = [time.perf_counter()]                            # t_init: wall ms per construction phase (the server's admission trace reads it)
        graph = ir_passes(graph, backend)
        tm.append(time.perf_counter())
        graph.validate()
        miss = missing_blocks(graph, backend)
        if miss:
            raise BlockUnsupported(f"backend {getattr(backend, 'name', backend)} lacks blocks: {sorted(miss)}")
        self.g, self.be, self.w, self.hook = graph, backend, weights, hook
        self.capture, self.captured = set(), {}               # names of node outputs copied to .captured on every run (kept alive although the executor frees dead values)
        self.patch = {}                                      # {node id: fn(out) -> out}: runtime edits of a node output (ablit decensor, activation capture)
        self._rope_in = "rope_pos" in tuple(getattr(graph, "inputs", ()) or ())
        self._rope_keys = ropes_keys(graph)                  # delta 0 text runs of such a graph are fed no rope_pos
        self.new_state = new_state                            # kept so a caller can reset a slot (tools/mac_verify_bisect)
        tm.append(time.perf_counter())
        self.state = {s: (new_state(s, spec) if new_state else None) for s, spec in graph.states.items()}
        tm.append(time.perf_counter())
        plan = getattr(backend, "plan_graph", None)                  # optional backend hook: sees the graph once (cross-node fusions keyed by node id)
        self._node_aware = bool(plan) and plan(graph) is not False
        tm.append(time.perf_counter())
        self._wplan = getattr(backend, "plan_weights", None)        # optional backend hook: sees the graph + the weight resolver once, at the first run
        self._prog = None
        self._last_nodes = None
        self._last_prog = None
        fp = getattr(backend, "fused_patterns", None)
        pats = fp() if callable(fp) else None
        if pats:
            from .program import Span, compile_program
            prog = compile_program(graph, pats)
            if any(isinstance(s, Span) for s in prog.steps):
                self._prog = prog
        tm.append(time.perf_counter())
        self.t_init = {k: round((tm[i + 1] - tm[i]) * 1e3, 1) for i, k in enumerate(("fuse", "validate", "state", "plan_graph", "compile"))}
        self.t_plan_weights = None
        if self._wplan is not None and getattr(backend, "plan_weights_early", False):   # a backend whose capture verdict reads the weights (CudaGlmQwen MoE graph) plans them now, before the decoder asks capture_safe()
            self._plan_weights()

    def sibling(self, new_state: Callable[[str, dict], Any]) -> "Executor":
        """another session of the same graph on the same backend: this executor's passes, plans and program (they read the graph and the backend, nothing of a
        session), states, captures and patches of its own"""
        t0, ex = time.perf_counter(), Executor.__new__(type(self))
        for k in ("g", "be", "w", "hook", "_rope_in", "_rope_keys", "_node_aware", "_wplan", "_prog", "t_plan_weights"):
            setattr(ex, k, getattr(self, k))
        ex.capture, ex.captured, ex.patch, ex._last_nodes, ex._last_prog = set(), {}, {}, None, None
        ex.new_state = new_state
        ex.state = {s: (new_state(s, spec) if new_state else None) for s, spec in self.g.states.items()}
        ex.t_init = {"fuse": 0.0, "validate": 0.0, "state": round((time.perf_counter() - t0) * 1e3, 1), "plan_graph": 0.0, "compile": 0.0}
        return ex

    def ssd_row_reads(self) -> bool:
        """True when a prefill chunk reads SSD row tables (PLE / engram hashed n-gram nodes whose table reads rows on demand): a caller feeding a
        prompt in slices then passes the next slice as SessionPool.prefill(ahead=), so its first chunk's rows are read during this slice."""
        v = self.__dict__.get("_ssd_rr")
        if v is None:
            v = False
            for n in self.g.nodes:
                spec = CATALOG.get(n.block)
                if spec is not None and spec.stateful in ("ple", "ngram") and "table" in n.weights:
                    try:
                        v = hasattr(self.w(n.weights["table"]), "prefetch")
                    except Exception:      # noqa: BLE001
                        v = False
                    if v:
                        break
            self._ssd_rr = v
        return v

    def _plan_weights(self):
        f, self._wplan = self._wplan, None
        t0 = time.perf_counter()
        try:
            f(self.g, self.w)
        except Exception as e:                               # a planning hook is an optimisation: the per-node path stays correct without it
            self.plan_error = repr(e)
        self.t_plan_weights = round((time.perf_counter() - t0) * 1e3, 1)

    def _head_last_ok(self) -> bool:
        ok = getattr(self, "_hl_ok", None)
        if ok is None:
            ok = self._hl_ok = not any(n.block == "row_select" for n in self.g.nodes)
        return ok

    def default_head_rows(self) -> str:
        """head_rows of a run() whose caller passed none. A graph with a row_select node: serving default = last row (parity passes "all"). A graph WITHOUT one (drafter heads,
        observe / verify callers) has no row selection to honour: a caller that did not ask for the last row (Stepper prefill does, explicitly) gets every row's logits"""
        return "all" if self._head_last_ok() else "last"

    def _rms_out16(self):
        """the backend's rmsnorm can store the 16-bit stream dtype itself (keyword out16), checked once per executor"""
        v = self.__dict__.get("_rms16")
        if v is None:
            import inspect
            try:
                v = "out16" in inspect.signature(self.be.rmsnorm).parameters
            except (TypeError, ValueError, AttributeError):
                v = False
            self._rms16 = v
        return v

    def _run_node(self, n, vals):
        kw = node_kwargs(n, self.w)
        if n.state:
            kw["state"] = self.state[n.state]
        if self._node_aware:                                  # the node being run (node-aware backends; None after it). _cur_plain: this node's output must keep
            self.be._cur = n                                  # its plain layout (a debug hook sees every value, a patch / capture this node's output)
            self.be._cur_plain = bool(self.hook) or bool(self.patch and n.id in self.patch) or bool(self.capture and any(o in self.capture for o in n.outs))
        ins = node_ins(n, vals)
        if self._order is not None:
            ins = self._order.before(n.id, ins)
        if (n.block == "rmsnorm" and ins and arrays.of(ins[0]).is_fp16(ins[0]) and self._rms_out16()
                and not (self.patch and n.id in self.patch)):      # the 16-bit stream cast below, done by the norm's own store (no fp32 temp + copy)
            kw["out16"] = True
        if n.block == "lm_head" and self._head_last_ok():
            hr = vals.get("head_rows")
            if hr == "last":
                ins = (ins[0][-1:],) + tuple(ins[1:])             # a graph without row_select: the head sees the last row only
            elif isinstance(hr, int) and not isinstance(hr, bool) and 0 < hr < ins[0].shape[0]:
                ins = (ins[0][:hr],) + tuple(ins[1:])             # a draft head without row_select: project only the drafted prefix rows
        call, wrap = getattr(self.be, n.block), self.around.get(n.id)
        if vals.get(TREE) is not None:                        # a draft tree's rows: text positions for a rope, the ancestor mask for an attention
            call, ins, kw = vals[TREE].node_call(self.be, n, call, ins, kw)
        out = call(*ins, **kw) if wrap is None else wrap(call, ins, kw)
        if self._node_aware:
            self.be._cur = None
        if self.patch and n.id in self.patch:
            out = self.patch[n.id](out)
        if n.block in _STREAM16_BLOCKS and ins and arrays.of(ins[0]).is_fp16(ins[0]):   # KYOJIN_TORCH_STREAM=fp16: a stream-shaped block fed 16 bits hands 16 bits on (fp32 inside only)
            out = _to16(out)
        if self._order is not None:
            self._order.after(n.id, out)
        if len(n.outs) == 1:
            out = (out,)
        if len(out) != len(n.outs):
            raise GraphError(f"{n.id}: block {n.block} returned {len(out)} values, graph expects {len(n.outs)}")
        vals.update(zip(n.outs, out))
        if self.capture:
            for o in n.outs:
                if o in self.capture:
                    self.captured[o] = vals[o]
        if self.hook:
            self.hook(n, vals)

    def _submitter(self, every: int = 4):
        """every `every` nodes (<= 0: off), submit the outputs built so far to
        the device (async_eval) so the GPU runs the first layers while the host is still building the rest of an eager
        pass. Only devices exposing async_eval (MLX) are affected. Every input of a node is final when the node is built (host rows are read
        by the block that needs them, during the build), so a submit point never runs a value ahead of data it reads.
        `every` is the caller's cadence: 4 for a one-session pass, 2 when it has one row (its nodes are short: at 4 the device waits for the host;
        a 16-layer eager decode step 10.83 -> 10.57 ms, 12 of 14 pairs, 3 loses)."""
        if every <= 0:
            return None
        try:
            dev = getattr(self.be, "device", None)
        except RuntimeError:                               # no core device installed (e.g. the MLX server path): no submit points
            return None
        sub = getattr(dev, "async_eval", None)
        if sub is None:
            return None
        cnt = [0]

        def tick(outs, vals):
            cnt[0] += 1
            if cnt[0] % every:
                return
            arrs = [vals[o] for o in outs if o in vals and hasattr(vals[o], "shape")]
            if arrs:
                try:
                    sub(*arrs)
                except (TypeError, ValueError):            # a host value among the outputs: skip this submit point
                    pass
        return tick

    around: dict = {}                                        # {node id: fn(call, ins, kw) -> out}: replaces one block call for one run (with `patch`)
    vision = None                                            # vision.graph_hook.VisionRun of the request this executor serves (engine sets / clears it)
    _order = None                                            # launch_order.LaunchOrder of the running pass
    _rope_in = False                                         # the graph declares the mrope input "rope_pos"
    _rope_keys = False                                       # graph/mrope.ropes_keys
    seg_compile = False                                      # engine opt-in (eager graphs only): compile runs of stateless nodes, see _seg_plan

    def _seg_ok(self, vals) -> bool:
        """Segment compile applies to this pass: opted in, the backend can compile, no per-node edits, and a few rows only
        (decode / verify: one trace per row count; a prefill chunk would trace every new length)."""
        if not self.seg_compile or self.patch or self.hook or vals.get(TREE) is not None:     # `capture` is fine: segment outputs are copied to .captured after the call (_run_seg)
            return False
        if getattr(self.be, "seg_compile_blocks", None) is None or not callable(getattr(self.be, "seg_compile", None)):
            return False
        pos = vals.get("pos")
        rows = getattr(pos, "size", None)
        return isinstance(rows, int) and 0 < rows <= 16

    def _seg_plan(self, items, last, keep):
        """[item index | _Seg]: every maximal run (>= 2 items) of nodes without state whose block the backend lists in seg_compile_blocks
        (pure array functions of their inputs and weights: no host reads, no positions read on the host) becomes one compiled segment.
        Segment inputs = values read but not produced inside; outputs = values produced inside and read later (or graph outputs)."""
        okb = self.be.seg_compile_blocks

        def nodes_of(it):
            return getattr(it, "nodes", None) or (it,)

        def elig(it):
            return all(n.block in okb and not n.state for n in nodes_of(it))

        plan, i = [], 0
        while i < len(items):
            j = i
            while j < len(items) and elig(items[j]):
                j += 1
            if j - i >= 2:
                produced, ins, order = set(), [], []
                for it in items[i:j]:
                    for v in it.ins:
                        if v not in produced and v not in ins:
                            ins.append(v)
                    for o in it.outs:
                        produced.add(o)
                        order.append(o)
                outs = [o for o in order if last.get(o, -1) >= j or o in keep or o in self.capture]
                plan.append(_Seg(i, j - 1, items[i:j], tuple(ins), tuple(outs)))
                i = j
            else:
                plan.append(i)
                i += 1
        return plan

    def _run_seg(self, seg, vals, run_item):
        args = [vals.get(v) for v in seg.ins]
        if self.capture:                                         # a captured value produced inside this segment but not one of its outputs (plan built while capture was off): eager
            pr = seg.produced
            if pr is None:
                pr = seg.produced = {o for it in seg.items for o in it.outs}
            if any(o in pr and o not in seg.outs for o in self.capture):
                for it in seg.items:
                    run_item(it, vals)
                return
        if seg.bad is None and all(self.be.seg_is_array(a) for a in args):
            if seg.fn is None:
                def fn(*a, _seg=seg):
                    loc = dict(zip(_seg.ins, a))
                    cap, self.capture = self.capture, set()            # no tracer may reach .captured: the real arrays are copied after the call
                    try:
                        for it in _seg.items:
                            run_item(it, loc)
                    finally:
                        self.capture = cap
                    return [loc[o] for o in _seg.outs]
                seg.fn = self.be.seg_compile(fn)
            try:
                res = seg.fn(*args)
                vals.update(zip(seg.outs, res))
                if self.capture:
                    for o in seg.outs:
                        if o in self.capture:
                            self.captured[o] = vals[o]
                return
            except Exception as e:                       # noqa: BLE001  (a block that reads the host while traced: this segment stays eager)
                seg.bad = f"{type(e).__name__}: {e}"[:300]
        for it in seg.items:
            run_item(it, vals)

    def _run_items(self, items, vals, run_item, tick, keep, cache_key):
        """Run `items` (graph nodes or program steps) in order, freeing each value after its last reader; with segment compile on,
        runs of stateless nodes go through one compiled function each."""
        queue = side_queue.open_queue(getattr(self, "be", None))      # a captured step: the routed experts beside the rest of their layer
        if queue is not None:
            sk = "_sides_" + cache_key
            cached = self.__dict__.get(sk)
            if cached is None or cached[0] is not items:
                cached = self.__dict__[sk] = (items, side_queue.plan(items, self.be.side_ok(self.w)))
            if cached[1] is not None:
                return side_queue.run(cached[1], queue, vals, run_item, keep)
        lk = "_last_" + cache_key
        last = self.__dict__.get(lk)
        if last is None:
            last = {}
            for i, it in enumerate(items):                    # free a value after its last reader (the 2K prefill kept every node output: ~15 GB on the unified-memory box)
                for v in it.ins:
                    last[v] = i
            self.__dict__[lk] = last
        plan = None
        if self._seg_ok(vals):
            pk = "_segplan_" + cache_key
            cached = self.__dict__.get(pk)
            if cached is None or cached[0] is not last:          # a caller that resets _last_<key> (new program) also drops the segment plan
                cached = self.__dict__[pk] = (last, self._seg_plan(items, last, keep))
            plan = cached[1]
        for p in (plan if plan is not None else range(len(items))):
            if isinstance(p, _Seg):
                self._run_seg(p, vals, run_item)
                if tick is not None:
                    tick(p.outs, vals)
                lo, hi, ins = p.i0, p.i1, p.ins
            else:
                it = items[p]
                run_item(it, vals)
                if tick is not None:
                    tick(it.outs, vals)
                lo = hi = p
                ins = it.ins
            for v in set(ins):
                if lo <= last.get(v, -1) <= hi and v not in keep and v in vals:
                    del vals[v]

    def run(self, **inputs) -> dict:
        if self.vision is not None or (self._rope_in and "rope_pos" not in inputs and (self.rope_delta or not self._rope_keys)):   # image rows / mrope ids (vision/graph_hook.py); text: untouched
            from kyojin_core.vision.graph_hook import run_with_context
            return run_with_context(self, self._run_plain, inputs)
        return self._run_plain(**inputs)

    def _run_kept(self, steps, vals, run_item, tick, keep, key):
        """`steps` to the outputs; a prompt pass whose head reads its last row alone runs what only feeds the head on that row (graph/tail_rows)"""
        from kyojin_core.spec.state_iface import in_head_last
        t = vals.get("tokens")
        rows = int(t.shape[0]) if getattr(t, "ndim", 0) == 1 else 0
        if rows <= MIN_ROWS or not (in_head_last() or isinstance(vals.get("head_rows"), str) and vals["head_rows"] == "last") or self.patch or self.hook or vals.get(TREE) is not None:
            return self._run_items(steps, vals, run_item, tick, keep, key)
        kept = frozenset(keep) | frozenset(self.capture or ())
        cut = self.__dict__.get("_tail_" + key)
        if cut is None or cut[0] is not steps or cut[1] != kept:
            i, names = tail(steps, kept)
            cut = self.__dict__["_tail_" + key] = (steps, kept, steps[:i], steps[i:], names)
            for k in ("_last_", "_segplan_"):
                self.__dict__.pop(f"{k}{key}_body", None), self.__dict__.pop(f"{k}{key}_tail", None)
        _, _, body, rest, names = cut
        if not rest:
            return self._run_items(steps, vals, run_item, tick, keep, key)
        self._run_items(body, vals, run_item, tick, keep | set(names), key + "_body")
        whole = {}
        if all(is_rows(vals[v], rows) for v in names):
            whole = {v: vals[v] for v in names if v in keep}         # a drafter's tap that the tail reads too: handed out with every row
            vals.update({v: vals[v][-1:] for v in names})
        self._run_items(rest, vals, run_item, tick, keep, key + "_tail")
        vals.update(whole)

    def _fill_nodes(self):
        """the node prefix up to the last STATEFUL node (kv / pool / ngram writes): what a state-only fill has to run; everything after it only feeds the outputs"""
        fn = self.__dict__.get("_fill_n")
        if fn is None:
            fn = self._fill_n = state_prefix(self.g.nodes)
        return fn

    def _kind(self, n):
        """what decides the kernels of a node, whatever its layer: the block, its parameters, the stored form and the shape of each weight"""
        ws = [(role, self.w(name)) for role, name in sorted(n.weights.items()) if isinstance(name, str)]
        return n.block, repr(sorted(n.params.items())), tuple((role, type(w).__name__, str(getattr(w, "fmt", "")), tuple(getattr(w, "shape", None) or ())) for role, w in ws)

    def _opening(self, steps) -> int:
        """how many of the leading `steps` hold one step of every kind there is up to the last stateful one (what follows only feeds the outputs)"""
        end = seen = 0
        kinds = set()
        for i, s in enumerate(steps):
            nodes = getattr(s, "nodes", None) or (s,)
            k = tuple(self._kind(n) for n in nodes)
            if k not in kinds:
                kinds.add(k)
                seen = i + 1
            if any(n.state for n in nodes):
                end = seen
        return end

    def _run_opening(self, steps, vals, run_item, after) -> dict:
        """the _opening of `steps` and nothing else, after(arrays) behind each one until it returns False: every program a piece of this many rows needs is
        built for the price of a few layers. The states are left half written: the caller resets them."""
        class Enough(Exception):
            pass

        def tick(outs, vals):
            if after([vals[o] for o in outs if hasattr(vals.get(o), "shape")]) is False:
                raise Enough
        try:
            self._run_items(steps[:self._opening(steps)], vals, run_item, tick, set(), "opening")
        except Enough:
            pass
        return {}

    def _run_plain(self, **inputs) -> dict:
        fill = bool(inputs.pop("_fill", False))
        opening = inputs.pop("_opening", None)
        if self._wplan is not None:
            self._plan_weights()
        vals = dict(inputs)
        mrope_fill(vals, self.g, getattr(self, "rope_delta", 0))    # mrope graphs: rope_pos = pos + this session's delta (graph/mrope.py)
        mrope_prepare(vals, self.g.config, self.be)
        vals.setdefault("head_rows", self.default_head_rows())
        prev_pos = getattr(self.be, "_cur_pos", None)
        self.be._cur_pos = inputs.get("pos")
        prev_hint = poshint.enter(self.be, inputs.get("pos"))
        self._order = launch_order.begin(self, inputs.get("pos"))
        try:
            tick = self._submitter(2 if getattr(inputs.get("pos"), "size", None) == 1 else 4)
            if fill:                                         # state-only run (MTP draft-cache prompt fill): outputs are dropped, so nothing after the last state write runs
                self._run_items(self._fill_nodes(), vals, self._run_node, tick, set(), "fill")
                return {}
            keep = set(self.g.outputs)
            use_prog = (
                self._prog is not None
                and not self.patch
                and not self.hook
            )
            if use_prog:
                from .program import Span, run_fallback

                def run_step(s, vals):
                    if isinstance(s, Span):
                        cap_in = bool(self.capture) and any(o in self.capture for n in s.nodes for o in n.outs if o not in s.outs)
                        by_node = cap_in or (vals.get(TREE) is not None and reads_tree(s.nodes))
                        r = s.fn(self.be, s, vals, self.w, self.state) if (s.fn and not by_node) else None
                        if r is not None:
                            vals.update(r)
                            if self.capture:
                                for o in s.outs:
                                    if o in self.capture and o in vals:
                                        self.captured[o] = vals[o]
                        else:
                            run_fallback(s, vals, self._run_node, self.capture or ())
                    else:
                        self._run_node(s, vals)
                if opening is not None:
                    return self._run_opening(self._prog.steps, vals, run_step, opening)
                self._run_kept(self._prog.steps, vals, run_step, tick, keep, "prog")
                return {o: vals[o] for o in self.g.outputs}
            if opening is not None:
                return self._run_opening(self.g.nodes, vals, self._run_node, opening)
            self._run_kept(self.g.nodes, vals, self._run_node, tick, keep, "nodes")
            return {o: vals[o] for o in self.g.outputs}
        finally:
            self.be._cur_pos = prev_pos
            poshint.leave(self.be, prev_hint)
            self._order = None
            if getattr(self, "_node_aware", False):
                self.be._cur = None


class Lanes:
    """The state of a fused span in a step of N sessions: a stateful node goes through its block's N-session hook. A span function that takes it says so
    (`fn.lanes`). call(node, ins, kw, fold) -> the node's output; fold = what the launch may absorb of the nodes after it, None = not by this hook, nothing written"""
    def __init__(self, call):
        self.call = call


def run_node(be, n, loc, weight, state, *, strict_weights: bool = True, set_cur: bool = True):
    """Execute one graph node through its backend block method (shared helper for CUDA / ROCm / MLX fused patterns)."""
    kw = node_kwargs(n, weight, strict_weights)
    lanes = n.state and isinstance(state, Lanes)
    if n.state and not lanes:
        kw["state"] = state[n.state]
    if set_cur and getattr(be, "node_aware", False):
        be._cur = n
    out = state.call(n, node_ins(n, loc), kw) if lanes else getattr(be, n.block)(*node_ins(n, loc), **kw)
    out = (out,) if len(n.outs) == 1 else out
    loc.update(zip(n.outs, out))


def run_nodes(be, span, vals, weight, state, *, strict_weights: bool = True, set_cur: bool = True):
    """Run every node of a fused span per-block in order -> {span.outs}."""
    loc = dict(vals)
    for n in span.nodes:
        run_node(be, n, loc, weight, state, strict_weights=strict_weights, set_cur=set_cur)
    return {o: loc[o] for o in span.outs}
