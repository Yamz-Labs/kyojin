# SPDX-License-Identifier: MIT
"""Same-input linears of one forward: which of them may run as one product over their concatenated rows. No array library."""
from __future__ import annotations

from kyojin_core.graph.stored_route import NBR
from kyojin_core.weights.formats import DENSE_FMT, K_FORMATS

_KERNEL_PER_FORMAT = (DENSE_FMT,) + tuple(K_FORMATS)      # dense matrices and the K / IQ block formats keep their own kernels

def group_ok(lins) -> bool:
    """The group's output rows must be what each member computes alone: one non-dense format, one k and out dtype, and every member takes the same kernel
    family at every row count (gemv_ok is a property of k and n % 16: all members agree with the total)."""
    l0 = lins[0]
    if any(not type(l).__dict__.get("groupable") or l.dev.fmt in _KERNEL_PER_FORMAT or l.dev.E is not None for l in lins):
        return False
    if any((l.fmt, l.in_features, l.out_dtype) != (l0.fmt, l0.in_features, l0.out_dtype) for l in lins):
        return False
    ok = {l.dev.gemv_ok() for l in lins}
    return len(ok) == 1 and ok == {(l0.in_features % 512 == 0) and (sum(l.out_features for l in lins) % (8 * NBR) == 0)}
