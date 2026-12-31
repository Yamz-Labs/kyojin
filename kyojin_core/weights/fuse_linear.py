"""Same-input linear fusion at bind time, one mechanism for every family (V1 load_foreign fused the linears its model classes held concatenated).

fusion_groups(graph): the weights the graph applies to the SAME input value: `linear` nodes on one value (q / k / v, a shared expert's gate scalar) and the
roles of a block that all read the block's first input (SAME_INPUT_ROLES: dense_mlp gate / up, gdn qkv / z / a / b), merged per value.
The provider (weights/pack_bind.MlxPackWeights.plan_fusion) binds every member as usual, then serves the members V1 can run as one product through the V1
same-input machinery (ext/mlx/foreign_linear: group_ok, DevPack.grouped, GroupMember; V1 found its groups by tracing the mlx-lm model, V2 reads them from the
graph): the first member called on an input runs the group, the others take their columns of that output; each member's output equals its own linear.
"""
SAME_INPUT_ROLES = {          # block -> roles applied to the block's first input (others: their own inputs, or not linears)
    "dense_mlp": ("gate", "up"),
    "gdn": ("qkv", "z", "a", "b"),
}


def fusion_groups(graph) -> list:
    """[[weight name, ...], ...] in graph order, each group >= 2 names read from one value; a name used anywhere else (another input, a non-linear role) is
    left out (a shared table must stay whole)."""
    by_val, uses = {}, {}
    for n in graph.nodes:
        for role, w in n.weights.items():
            uses.setdefault(w, set()).add((n.id, role))
        if n.block == "linear" and "weight" in n.weights and n.ins and "bias" not in n.weights:
            by_val.setdefault(n.ins[0], []).append(n.weights["weight"])
        elif n.block in SAME_INPUT_ROLES and n.ins:
            by_val.setdefault(n.ins[0], []).extend(n.weights[r] for r in SAME_INPUT_ROLES[n.block] if r in n.weights)
    out = []
    for names in by_val.values():
        g = [w for i, w in enumerate(names) if w not in names[:i] and len(uses.get(w, ())) == 1]
        if len(g) >= 2:
            out.append(g)
    return out
