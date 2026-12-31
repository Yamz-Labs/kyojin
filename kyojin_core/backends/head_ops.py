"""LM-head epilogue shared by every backend: output multiplier, then softcap; and the last-row trim of a head-last prefill.
One definition so a head on mlx / cuda / rocm / reference applies the same maths in the same order."""
import torch

from kyojin_core.backends import caps
from kyojin_core.graph.block_math import glu_act
from kyojin_core.graph.moe_block import split_act
from kyojin_core.graph.ops import get_ops


def wide_glu(g, u, act, dtype, fused_ok, beta=0.0, linear_beta=0.0, limit=0.0):
    """the gated activation in fp32 with one rounding to `dtype`; silu(g) * u, plain or clamped (`limit` > 0), is one launch where `fused_ok(g)`"""
    act, limit = split_act(act, limit)                 # the limit of `swiglu_clamp@L` too
    if act not in ("geglu", "situ") and not beta and fused_ok(g):
        from kyojin_core.ext import portable_glue
        return portable_glue.swiglu(g, u, out_dtype=dtype, limit=limit)
    gated = act if act == "geglu" or (act == "situ" and beta) else "swiglu"
    return glu_act(get_ops("torch"), g.float(), u.float(), gated, beta, linear_beta, limit).to(dtype)


def gated_hidden(act, g, u, limit=0.0):
    """the fp16 hidden act(g) * u of a gated MLP / expert: g <= limit and |u| <= limit when limit (fp16 SwiGLU on the GPU without a limit: one launch)"""
    if act not in ("silu", "situ", "swiglu", "geglu"):
        raise NotImplementedError(act)
    return wide_glu(g, u, act if act == "geglu" else "silu", torch.float16,
                    lambda g: caps.on_accel(g) and g.dtype == torch.float16 and u.dtype == torch.float16, limit=limit)
