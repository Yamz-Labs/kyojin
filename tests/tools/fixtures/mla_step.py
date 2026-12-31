"""One attn_mla prompt chunk as graph/mla_forward sees it on the torch static store, without the block around it."""


def static_step(q, ck, k_b, v_b, n, R, P):
    """(table, step) of rows n .. n + T - 1: q [T, H, nope + P], ck [>= n + T, R + P]"""
    from kyojin_core.backends import attn_kernels as AK
    from kyojin_core.graph.mla_forward import MlaStep
    from kyojin_core.graph.mla_state import StaticMlaKV
    o = AK._MlaKernels(None, ck, None, R, P, 1e4, None, None, None, False)
    nope = q.shape[-1] - P
    s = MlaStep(o, q[..., :nope].permute(1, 0, 2)[None], q[..., nope:].permute(1, 0, 2)[None], k_b, v_b, q.shape[-1] ** -0.5)
    s.q = q
    StaticMlaKV({}).fill(o, s, ck[:n + q.shape[0]], n, R)
    return o, s


def masked_rows(q, ck, k_b, v_b, mask, sinks, n, R, P):
    """select_prefill behind its own gate, None = not covered"""
    from kyojin_core.graph import mla_forward as F
    o, s = static_step(q, ck, k_b, v_b, n, R, P)
    return F.select_prefill(o, s, mask, sinks) if o.select_ok("mask", s, sinks, 0) else None
