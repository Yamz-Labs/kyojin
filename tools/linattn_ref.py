"""the chunk kernels' reference: graph/block_math.delta_rule over fp64 rows in the kernels' [1, T, H, K] layout"""
import torch

from kyojin_core.graph.block_math import delta_rule
from kyojin_core.graph.ops import get_ops


def ref_delta(v, qn, kn, g, beta, scale, initial_state=None):
    """-> (o [1, T, HV, V], final state [1, HV, K, V]), fp64 (the decay exp is fp32)"""
    HV, d = v.shape[2], lambda t: t[0].double()
    q, k = (d(t).repeat_interleave(HV // qn.shape[2], 1) for t in (qn, kn))
    S = torch.zeros(HV, kn.shape[-1], v.shape[-1], device=v.device, dtype=torch.float64) if initial_state is None else d(initial_state)
    o, S = delta_rule(get_ops("torch"), q, k[:, :, None], d(v)[:, :, None], g[0], d(beta)[:, :, None], S)
    return scale * o[None], S[None]
