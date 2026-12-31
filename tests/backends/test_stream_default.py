"""KYOJIN_MLX_STREAM unset: fp16 residual stream for every graph (V1 numerics; routers fp32 inside moe_route) (never a model name)."""
import types

import pytest

from kyojin_core.graph.block_math import default_stream_for


def _g(*blocks):
    return types.SimpleNamespace(nodes=[types.SimpleNamespace(block=b) for b in blocks])


def test_dense_graph_fp16():
    assert default_stream_for(_g("embed", "dense_mlp", "gdn", "lm_head")) == "fp16"


@pytest.mark.parametrize("router", ["moe_route", "moe_experts", "moe_latent"])
def test_graph_with_router_fp16(router):
    assert default_stream_for(_g("embed", "dense_mlp", router, "lm_head")) == "fp16"
