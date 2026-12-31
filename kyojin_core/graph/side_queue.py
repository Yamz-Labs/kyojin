# SPDX-License-Identifier: MIT
"""Routed experts on a second device queue, beside the launches of the pass that do not read them (the mixer of their layer, the shared expert).

A launch behind another waits for its last block and starts on an idle memory: at a few rows a layer is a chain of short launches that never fill it. Two chains that
do not read each other fill it for one another. `plan` finds them once per step list, whatever the model: the routed experts with the steps that only feed them, moved up to
where their inputs exist, up to the first reader of their output. `walk` runs the steps, the chain on the queue the backend gives. The values are the ones of the serial order.
Only inside a device-graph capture: there every buffer of a queue is reused by that queue alone, in its own order; what one queue made and the other reads is held to the join."""
from __future__ import annotations

from dataclasses import dataclass

from .fuse_moe import EXPERT_BLOCKS
from .launch_order import heavy

EXPERTS = (*EXPERT_BLOCKS, "moe_decode")


def nodes_of(step):
    return getattr(step, "nodes", None) or (step,)


def _fills(step) -> bool:
    return any(heavy(n.block) or n.block == "dense_mlp" for n in nodes_of(step))


@dataclass
class Sides:
    steps: list                 # the steps, every chain moved up
    chains: tuple               # (first step, first step behind the chain, first step behind the join) of each

    def last_readers(self) -> dict:
        """value -> index of the step behind which it may go: a value a chain reads stays to the join"""
        last = {v: i for i, s in enumerate(self.steps) for v in s.ins}
        for a, b, j in self.chains:
            for s in self.steps[a:b]:
                for v in s.ins:
                    last[v] = max(last[v], j - 1)
        return last


def plan(steps, ok=lambda step: True):
    """-> Sides, None = nothing to run beside. ok(step): its launches share no buffer with those of another queue"""
    steps = list(steps)
    readers, makers = {}, {}                        # value -> the steps that read / make it, ascending: every search below follows these, not the whole list
    for i, s in enumerate(steps):
        for v in s.ins:
            readers.setdefault(v, []).append(i)
        for v in s.outs:
            makers.setdefault(v, []).append(i)
    out, chains, i = [], [], 0
    while i < len(steps):
        hit = _chain(steps, i, ok, readers, makers)
        if hit is None:
            out += steps[i:]
            break
        ready, join, chain = hit
        out += steps[i:ready]
        a = len(out)
        out += [steps[k] for k in chain]
        b = len(out)
        out += [steps[k] for k in range(ready, join) if k not in chain]
        chains.append((a, b, len(out)))
        i = join
    return Sides(out, tuple(chains)) if chains else None


def _chain(steps, start: int, ok, readers: dict, makers: dict):
    """the first chain at or behind `start` -> (index where it may begin, index of the first reader of its output, its steps' indices)"""
    for r in range(start, len(steps)):
        if not any(n.block in EXPERTS for n in nodes_of(steps[r])) or any(n.state for n in nodes_of(steps[r])):
            continue
        chain, inside = [r], {r}
        for k in range(r - 1, start - 1, -1):                             # the steps that feed nothing else
            s = steps[k]
            if any(n.state for n in nodes_of(s)) or not s.outs or _fills(s):
                continue
            behind = [i for v in s.outs for i in readers.get(v, ()) if i > k]
            if behind and inside.issuperset(behind):
                chain.append(k)
                inside.add(k)
        chain.reverse()
        made = {v for k in chain for v in steps[k].outs}
        needs = {v for k in chain for v in steps[k].ins} - made
        ready = max((k + 1 for v in needs for k in makers.get(v, ()) if start <= k < r), default=start)
        join = min((k for v in made for k in readers.get(v, ()) if k > r), default=len(steps))
        beside = [k for k in range(ready, join) if k not in inside]
        if any(_fills(steps[k]) for k in beside) and all(ok(steps[k]) for k in (*beside, *chain)):
            return ready, join, chain
    return None


def walk(steps, sides: Sides | None, queue):
    """(index, step) of `steps`, each run on its queue; queue: enter() = what follows runs on the side queue, behind all that was launched; leave(); join()"""
    if sides is None or queue is None:
        yield from enumerate(steps)
        return
    first, behind, join = ({c[k] for c in sides.chains} for k in range(3))
    for i, s in enumerate(steps):
        if i in behind:
            queue.leave()
        if i in join:
            queue.join()
        if i in first:
            queue.enter()
        yield i, s
    if len(steps) in join:
        queue.join()


def open_queue(be):
    """the side queue of the pass that starts now (Backend.side_queue), None = every step in line"""
    fn = getattr(be, "side_queue", None)
    return None if fn is None else fn()


def run(sides: Sides, queue, vals, run_step, keep):
    """`sides.steps` over the values `vals`, each value freed behind its last reader"""
    dead = {}
    for v, i in sides.last_readers().items():
        dead.setdefault(i, []).append(v)
    for i, s in walk(sides.steps, sides, queue):
        run_step(s, vals)
        for v in dead.get(i, ()):
            if v not in keep:
                vals.pop(v, None)
