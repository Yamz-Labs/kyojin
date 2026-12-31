"""Step compiler (generic, no device code; approved core mechanism). Fused functions live in each backend.

compile_program(graph, patterns) -> Program: the node list cut into STEPS. A step is either one node (per-block fallback = what graph.Executor does) or a SPAN of
consecutive nodes matching a backend-registered block PATTERN, executed by one fused implementation. HIP graphs do not hide launch cost on gfx1151, so on ROCm
the speed comes from fewer, fatter kernels (the served glue: mix+control, conv+clip, attnproj, router+experts), not from capture.

Pattern = (name, tuple of block names). A name ending in '+' matches one or more consecutive nodes of that block ('*' zero or more). A span is accepted only when
its internal values are not read outside it (liveness), so a fused fn only has to produce `span.outs` (values read later or graph outputs).
A pattern made of ONE block 'name+^' also HOISTS: a later node of that block whose inputs are all among the run's inputs and that has no state joins the
run (moved up, before every reader of its outputs; a stateless node reading only values that already exist computes the same thing earlier).
Its fn must then accept any node of that block it cannot fuse (run it per block): the hoist is decided on block names only.
Fused fn contract: fn(backend, span, vals, weight, state) -> dict {out value name: value}, or None = not applicable now (per-node fallback); `weight(name)` as in Executor; `state[slot]`; it may call
backend.<block> for anything it does not fuse (partial fusion is fine), and must give the same outputs as running the nodes one by one.
Backends list their patterns in `backend.fused_patterns() -> [(name, blocks, fn)]`; missing -> every node runs per block."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

from .mrope import fill_from_delta as mrope_fill, node_ins, prepare as mrope_prepare
from .spec import Graph, node_kwargs, readers
from kyojin_core.graph import poshint


@dataclass
class Span:
    pattern: str
    nodes: list
    outs: Tuple[str, ...]                 # values produced inside and read outside (or graph outputs)
    ins: Tuple[str, ...]                  # values read inside, produced outside
    fn: Callable = None
    hoisted: Tuple[str, ...] = ()         # ids of the span nodes moved up by a hoisting pattern (name+^)


def fallback_drops(s: Span):
    """per span node: the values made inside the span whose last reader is that node and that the span does not export (cached on the span)"""
    drop = s.__dict__.get("_fb_drop")
    if drop is None:
        made, last = set(), {}
        for i, n in enumerate(s.nodes):
            for v in n.ins:
                last[v] = i
            made.update(n.outs)
        keep = set(s.outs)
        drop = s.__dict__["_fb_drop"] = [tuple(v for v in dict.fromkeys(n.ins) if v in made and v not in keep and last[v] == i)
                                         for i, n in enumerate(s.nodes)]
    return drop


def run_fallback(s: Span, vals: dict, run_node, keep=()):
    """a span refused by its kernel, node by node into vals: a value made inside the span is dropped after its last reader there (the step plans
    free only the span's ins, so a refused whole-MoE-block span at prefill rows kept the routed, shared and gated outputs of every layer of the
    chunk alive: +671 MiB peak on a 40-layer MoE at 2K-row chunks). keep: values the caller still wants (captures)"""
    for n, dead in zip(s.nodes, fallback_drops(s)):
        run_node(n, vals)
        for v in dead:
            if v not in keep:
                vals.pop(v, None)


@dataclass
class Program:
    graph: Graph
    steps: List[object]                   # Node | Span
    def stats(self) -> dict:
        spans = [s for s in self.steps if isinstance(s, Span)]
        fused = sum(len(s.nodes) for s in spans)
        by = {}
        for s in spans:
            by[s.pattern] = by.get(s.pattern, 0) + 1
        return {"nodes": len(self.graph.nodes), "steps": len(self.steps), "fused_nodes": fused, "spans": by}


def _match(blocks: Sequence[str], nodes: list, i: int):
    """greedy match of the pattern `blocks` at nodes[i:]; -> end index or None"""
    j = i
    for b in blocks:
        if b[-1] in "+*":
            name, mn = b[:-1], 1 if b[-1] == "+" else 0
            k = j
            while k < len(nodes) and nodes[k].block == name:
                k += 1
            if k - j < mn:
                return None
            j = k
        else:
            if j >= len(nodes) or nodes[j].block != b:
                return None
            j += 1
    return j if j > i else None


def _hoist(nodes: list, block: str, moved_ids: set) -> list:
    """node order with every later stateless `block` node whose inputs are all read by an earlier run of `block` nodes moved to the end of that run"""
    nodes = list(nodes)
    i = 0
    while i < len(nodes):
        if nodes[i].block != block:
            i += 1
            continue
        j = i
        while j < len(nodes) and nodes[j].block == block:
            j += 1
        ins = {v for n in nodes[i:j] for v in n.ins}
        last = max((k for k in range(j, len(nodes)) if ins & set(nodes[k].ins)), default=j - 1)   # past the last reader of the run's inputs nothing can join
        moved = [k for k in range(j, last + 1) if nodes[k].block == block and not nodes[k].state and nodes[k].ins and set(nodes[k].ins) <= ins]
        if moved:
            ms = set(moved)
            moved_ids.update(nodes[k].id for k in moved)
            nodes = nodes[:j] + [nodes[k] for k in moved] + [n for k, n in enumerate(nodes[j:], j) if k not in ms]
            j += len(moved)
        i = j
    return nodes


def _read_after(v: str, j: int, reads: dict, defs: dict) -> bool:
    """value v as it stands at index j is read at or after j (a later node producing the same name again ends this value's life)"""
    nxt = min((d for d in defs.get(v, ()) if d >= j), default=None)
    return any(r >= j and (nxt is None or r <= nxt) for r in reads.get(v, ()))


def _last_def(v: str, j: int, defs: dict) -> bool:
    """no node at or after j produces v again (a graph output is the last value of its name)"""
    return not any(d >= j for d in defs.get(v, ()))


def compile_program(graph: Graph, patterns: Sequence[Tuple[str, Sequence[str], Callable]]) -> Program:
    graph.validate()
    nodes = graph.nodes
    hoisted: set = set()
    for _, blocks, _ in patterns:
        if len(blocks) == 1 and blocks[0].endswith("+^"):
            nodes = _hoist(nodes, blocks[0][:-2], hoisted)
    patterns = [(nm, tuple(b[:-1] if b.endswith("+^") else b for b in blocks), fn) for nm, blocks, fn in patterns]
    reads = readers(nodes)
    defs: Dict[str, List[int]] = {}
    for idx, n in enumerate(nodes):
        for v in n.outs:
            defs.setdefault(v, []).append(idx)
    outputs = set(graph.outputs)
    pats = sorted(patterns, key=lambda p: -len(p[1]))
    steps, i = [], 0
    while i < len(nodes):
        hit = None
        for name, blocks, fn in pats:
            j = _match(blocks, nodes, i)
            if j is None:
                continue
            span = nodes[i:j]
            produced = {o for n in span for o in n.outs}
            outs = tuple(o for o in (o for n in span for o in n.outs) if _read_after(o, j, reads, defs) or (o in outputs and _last_def(o, j, defs)))
            inner_ok = all(all(i <= r < j or r >= j for r in reads.get(o, ())) for o in produced)   # always true: reads before i cannot exist (topological)
            ins = tuple(dict.fromkeys(v for n in span for v in n.ins if v not in produced))
            if inner_ok:
                hit = (Span(name, span, outs, ins, fn, tuple(n.id for n in span if n.id in hoisted)), j)
                break
        if hit:
            steps.append(hit[0]); i = hit[1]
        else:
            steps.append(nodes[i]); i += 1
    return Program(graph, steps)


class ProgramExecutor:
    """Same call contract as graph.Executor, over a Program."""
    def __init__(self, program: Program, backend, weights, new_state=None, hook=None):
        self.p, self.be, self.w, self.hook = program, backend, weights, hook
        g = program.graph
        self.state = {s: (new_state(s, spec) if new_state else None) for s, spec in g.states.items()}

    def _run_node(self, n, vals):
        kw = node_kwargs(n, self.w)
        if n.state:
            kw["state"] = self.state[n.state]
        out = getattr(self.be, n.block)(*node_ins(n, vals), **kw)
        out = (out,) if len(n.outs) == 1 else out
        vals.update(zip(n.outs, out))
        if self.hook:
            self.hook(n, vals)

    def _last_use(self):
        if getattr(self, "_last", None) is None:
            last = {}
            for i, s in enumerate(self.p.steps):
                for v in (s.ins if isinstance(s, Span) else s.ins):
                    last[v] = i
            self._last = last
        return self._last

    def run(self, **inputs) -> dict:
        f = getattr(self.be, "plan_weights", None)
        if f is not None and not getattr(self, "_planned", False):                # same once-per-executor hook as graph.Executor
            self._planned = True
            try:
                f(self.p.graph, self.w)
            except Exception as e:
                self.plan_error = repr(e)
        vals = dict(inputs)
        mrope_fill(vals, self.p.graph, getattr(self, "rope_delta", 0))
        mrope_prepare(vals, self.p.graph.config, self.be)
        last, keep = self._last_use(), set(self.p.graph.outputs)
        prev_pos = getattr(self.be, "_cur_pos", None)
        self.be._cur_pos = inputs.get("pos")
        prev_hint = poshint.enter(self.be, inputs.get("pos"))
        try:
            for i, s in enumerate(self.p.steps):
                if isinstance(s, Span):
                    r = s.fn(self.be, s, vals, self.w, self.state) if s.fn else None
                    vals.update(r if r is not None else self._fallback(s, vals))     # fn returns None = outside its kernel contract: per-node path
                else:
                    self._run_node(s, vals)
                for v in set(s.ins):                                                  # free a value after its last reader (node outputs never outlive the request)
                    if last.get(v) == i and v not in keep and v in vals:
                        del vals[v]
        finally:
            self.be._cur_pos = prev_pos
            poshint.leave(self.be, prev_hint)
        return {o: vals[o] for o in self.p.graph.outputs}

    def _fallback(self, s, vals):
        loc = dict(vals)
        run_fallback(s, loc, self._run_node)
        return {o: loc[o] for o in s.outs}
