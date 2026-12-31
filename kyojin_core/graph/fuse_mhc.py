"""Graph pass: fuse the mHC (hyper-connection) site pattern into one node, for any graph built from the catalog (ERNIE-5.5, DS4.1 / DeepSeek-V4 class, any hc model).

  hc_gates(x) -> pre, post, comb ; hc_collapse(x, pre) -> c ; rmsnorm(c) -> n            ==>  hc_pre_norm(x) -> n, post, comb
  hc_residual(xp, post0, out0, comb0) -> x ; <the site above on x>                       ==>  hc_residual_pre_norm(xp, post0, out0, comb0) -> x, n, post, comb

A site is fused only when `pre` is read by the collapse alone and the collapse output by the norm alone (nothing else sees the intermediate values). The fused node takes
the place of the first node of the pattern; every value it produces keeps its name, so the consumers are untouched. Pure IR rewrite: no backend, no model name.
At run time the Executor applies it when the backend implements the fused blocks (backends/mlx_mhc_fused.MlxMhcFused)."""
from __future__ import annotations

from .spec import Graph, Node, readers, rewrite


def fuse_mhc(g: Graph, residual: bool = True) -> Graph:
    """returns a new Graph (the input is not modified); stats in .tags of the fused nodes.
    Matches both same-site mHC (`hc_collapse(x, pre)` using the site's own `pre` -> ERNIE)
    and staggered mHC (`hc_collapse(x, pre_in)` using a previously computed `pre_in` -> DS4.1)."""
    nodes = list(g.nodes)
    rd = readers(nodes)
    outs = set(g.outputs)
    prod = {o: i for i, n in enumerate(nodes) for o in n.outs}
    drop, repl = set(), {}
    for i, n in enumerate(nodes):
        if n.block != "hc_gates" or len(n.ins) != 1 or len(n.outs) != 3:
            continue
        x = n.ins[0]
        pre, post, comb = n.outs
        # Pattern A: same-site mHC (`hc_collapse(x, pre)`)
        rp = rd.get(pre, [])
        c_idx = None
        pre_in = None
        if len(rp) == 1 and pre not in outs:
            cand = nodes[rp[0]]
            if cand.block == "hc_collapse" and tuple(cand.ins) == (x, pre) and len(cand.outs) == 1:
                c_idx = rp[0]
        # Pattern B: staggered mHC (`hc_collapse(x, pre_in)` where `pre_in` was produced before `i`)
        if c_idx is None:
            for k_idx in rd.get(x, []):
                if k_idx <= i or k_idx in drop or k_idx in repl:
                    continue
                cand = nodes[k_idx]
                if (cand.block == "hc_collapse" and len(cand.ins) == 2 and cand.ins[0] == x
                        and cand.ins[1] != pre and len(cand.outs) == 1
                        and prod.get(cand.ins[1], i) < i):
                    c_idx = k_idx
                    pre_in = cand.ins[1]
                    break
        if c_idx is None:
            continue
        c = nodes[c_idx]
        rc = rd.get(c.outs[0], [])
        if len(rc) != 1 or c.outs[0] in outs:
            continue
        nn_ = nodes[rc[0]]
        if nn_.block != "rmsnorm" or nn_.params.get("split") is not None or nn_.params.get("weight_offset") or len(nn_.ins) != 1:
            continue
        params = dict(n.params)
        params["norm_eps"] = nn_.params["eps"]
        params.pop("hc_out", None)
        weights = dict(n.weights)
        if "weight" in nn_.weights:
            weights["norm"] = nn_.weights["weight"]
        tags = dict(n.tags, fused=(n.id, c.id, nn_.id))
        j = prod.get(x)
        r = nodes[j] if j is not None else None
        can_res = (residual and r is not None and j not in drop and j not in repl
                   and r.block == "hc_residual" and len(r.ins) == 4 and len(r.outs) == 1 and j < i
                   and (pre_in is None or prod.get(pre_in, j) < j))
        if pre_in is None:
            if can_res:
                fused = Node(r.id, "hc_residual_pre_norm", tuple(r.ins), (x, nn_.outs[0], post, comb), params, weights, "", dict(tags, fused=(r.id,) + tags["fused"]))
                repl[j] = fused
            else:
                fused = Node(n.id, "hc_pre_norm", (x,), (nn_.outs[0], post, comb), params, weights, "", tags)
                repl[i] = fused
        else:
            if can_res:
                fused = Node(r.id, "hc_residual_pre_norm_ext", tuple(r.ins) + (pre_in,), (x, nn_.outs[0], pre, post, comb), params, weights, "", dict(tags, fused=(r.id,) + tags["fused"]))
                repl[j] = fused
            else:
                fused = Node(n.id, "hc_pre_norm_ext", (x, pre_in), (nn_.outs[0], pre, post, comb), params, weights, "", tags)
                repl[i] = fused
        drop.update(k for k in (i, c_idx, rc[0]) if k not in repl)
    return rewrite(g, drop, repl)


def count(g: Graph) -> dict:
    from collections import Counter
    return dict(Counter(n.block for n in g.nodes))
