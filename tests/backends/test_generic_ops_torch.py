"""Pins the shared torch implementations of two op classes (one code path each):
- indexer_score: kyojin_core.backends.tokidx_scores.tokidx_scores_torch is the fp32 score chain callers share;
- gated_delta projections: kyojin_core.graph.gdn_block.proj_multi is the ONE projection helper (fused linear_multi else linear per weight).
"""
import pytest

torch = pytest.importorskip("torch")
tokidx_scores_torch = pytest.importorskip("kyojin_core.backends.tokidx_scores").tokidx_scores_torch
proj_multi = pytest.importorskip("kyojin_core.graph.gdn_block").proj_multi


def _inline_scores(q, ik, w, pos, ipos):
    sc = (torch.relu(torch.einsum("thd,nd->thn", q, ik)) * w[:, :, None]).sum(1)
    return sc.masked_fill(~(ipos[None, :] <= pos[:, None]), float("-inf"))


def test_tokidx_scores_torch_is_bit_identical_to_the_inline_chain():
    g = torch.Generator().manual_seed(0)
    for T, H, d, N in ((1, 4, 64, 300), (5, 4, 32, 257), (3, 2, 16, 64)):
        q = torch.randn(T, H, d, generator=g)
        ik = torch.randn(N, d, generator=g)
        w = torch.randn(T, H, generator=g)
        pos = torch.arange(N - T, N) if N > T else torch.arange(T)
        ipos = torch.arange(N)
        got = tokidx_scores_torch(q, ik, w, pos, ipos)
        assert torch.equal(got, _inline_scores(q, ik, w, pos, ipos))
        # rows where pos < ipos (invisible keys) are -inf, visible ones finite
        assert torch.isneginf(got[:, ipos > int(pos[-1])]).all()


class _Be:
    def __init__(self, has_multi):
        self.ws = None
        if has_multi:
            self.linear_multi = lambda x, ws: [f"multi:{w}" for w in ws]

    def linear(self, x, weight=None):
        return f"lin:{weight}"


def test_proj_multi_one_helper_fused_or_per_weight():
    # no linear_multi (CUDA / K not in the kernel set): one linear per weight, in order
    assert proj_multi(_Be(False), None, "qkv", "z", "a", "b") == ["lin:qkv", "lin:z", "lin:a", "lin:b"]
    # backend with linear_multi (ROCm fused_proj): ONE fused call taking all weights
    assert proj_multi(_Be(True), None, "qkv", "z", "a", "b") == ["multi:qkv", "multi:z", "multi:a", "multi:b"]
