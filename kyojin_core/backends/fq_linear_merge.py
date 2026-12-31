"""Sibling foreign-quant dense linears on ONE input row (decode, M == 1) as ONE fq_gemv launch: the packed rows of the siblings (q / k / v / gate / ... of one
layer: same format, same K) are stacked into one slab (the members keep row views of it: no second copy), the first member called launches the stack,
the others take their column slice of the parked output (the EXL3 hand-off of graph/linear_merge_run.StackGroup, same sibling sets).
Every output row is its own dot, so a row of the stack equals the row of the single call. Q8_0 at one row runs one block per output row
(fq_gemv_q8_q8_vq_kernel: the reduction depends on K only), so a Q8_0 member of any width joins (Inkling 2 Mini: the 24-row sink and 32-row conv
projections); for the other formats a member under MIN_N rows is left alone.
Applications: the same weights can be applied to several inputs per step (a looped / reused block: Inkling 2 Mini runs every layer twice, q/k/v on one x
in the first pass, on three x in the second). The members are ordered so that every application of the set is a prefix of the stack, and the round opened
by the first member launches only that prefix (its rows are a view of the stack): no launch computes rows that nobody takes. The rounds follow the graph's
node order; a call the plan did not predict only costs speed (a member outside the launched prefix runs alone on its own rows), never correctness.
Default ON (RTX 3090 gate, Inkling 2 Mini: +3.6 % decode, logits bit-identical).
Saves launches (Inkling 2 Mini Q8_0: 289 fq_gemv_q8 per token at ~10 us each) and, for the K-quant formats, the repeated q8_1 quantization of the same x."""
from __future__ import annotations

from kyojin_core.backends import foreign_quant_kernels as FQ
from kyojin_core.graph import linear_merge_run as _run
from kyojin_core.graph.ops import get_ops

STATS = {"launches": 0, "saved": 0, "miss": 0}


class FqGroup(_run.StackGroup):
    stats = STATS

    @staticmethod
    def sig_of(x):
        return get_ops("torch").input_sig(x)


class _Stacks(_run.RowStacks):
    def __init__(self, owner, dev):
        super().__init__(owner.__dict__.setdefault("_fq_merge", {}), FQ._state(owner)["dense"])
        self.owner, self.dev, self.make = owner, dev, FqGroup

    def key(self, w):
        return id(w), self.dev.index

    def usable(self, w):
        return getattr(w, "in_perm", None) is None and FQ._is_fq_tensor(w) and FQ._shape_ok(w.fmt, int(w.shape[0]), int(w.shape[1]))

    def upload(self, w):
        return FQ._upload_dense(self.owner, w, self.dev)


def plan(owner, graph, weights, dev):
    """merge groups for the sibling sets of `graph`: [FqGroup]; the owner's merge table (owner._fq_merge: {(id(w), dev.index): FqGroup}) maps each member to its group"""
    return _run.bind(graph, weights, _Stacks(owner, dev))
