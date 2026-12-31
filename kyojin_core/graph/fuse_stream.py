"""Graph pass: a wide-residual write and the reads of the streams it wrote become one node, for any graph built from the catalog (no model name).

  stream_write(S, u) -> S' ; stream_read(S') -> a [; stream_read(S') -> b]     ==>  stream_write_read(S, u) -> S', a [, b]
  add(r, s) -> u, read by that write alone                                     ==>  stream_write_read(S, r, s) -> S', a [, b]

The reads of a node share `eps`; a third read stays a node of its own. The fused node takes the place of the write and every value keeps its name, so the consumers
are untouched. Applied by the Executor when the backend implements `stream_write_read`."""
from __future__ import annotations

from .spec import Graph, Node, readers, rewrite

MAX_READS = 2


def fuse_stream(g: Graph, skip=frozenset()) -> Graph:
    """returns a new Graph (the input is not modified). `skip`: node ids left untouched"""
    nodes = list(g.nodes)
    rd = readers(nodes)
    prod = {o: i for i, n in enumerate(nodes) for o in n.outs}
    outs = set(g.outputs)
    drop, repl = set(), {}
    for i, n in enumerate(nodes):
        if n.block != "stream_write" or n.id in skip:
            continue
        reads = [k for k in rd.get(n.outs[0], []) if nodes[k].block == "stream_read" and nodes[k].id not in skip]
        reads = [k for k in reads if nodes[k].params == nodes[reads[0]].params][:MAX_READS]
        if not reads:
            continue
        u, ids = n.ins[1], (n.id,)
        ins = (n.ins[0], u)
        a = prod.get(u)
        if (a is not None and nodes[a].block == "add" and len(nodes[a].ins) == 2 and not nodes[a].params and nodes[a].id not in skip and rd.get(u) == [i]
                and u not in outs):
            ins, ids = (n.ins[0], *nodes[a].ins), (nodes[a].id, n.id)
            drop.add(a)
        weights = dict(n.weights)
        for tag, k in zip(("", "2"), reads):
            weights.update({role + tag: name for role, name in nodes[k].weights.items()})
        repl[i] = Node(n.id, "stream_write_read", ins, (n.outs[0], *(nodes[k].outs[0] for k in reads)), {**n.params, **nodes[reads[0]].params}, weights, "",
                       dict(n.tags, fused=ids + tuple(nodes[k].id for k in reads)))
        drop.update(reads)
    return rewrite(g, drop, repl) if repl else g
