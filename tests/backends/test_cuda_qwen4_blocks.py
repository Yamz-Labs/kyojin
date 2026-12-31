"""CudaBackend serves the Qwen4 (hc + gdn + qsa + PLE) graph blocks through TorchRef and reads Q3_K expert stacks raw."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda.backend import CudaBackend  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

NEED = "add attn_gqa dense_mlp embed expand_streams gdn hc_gated_mix hc_residual linear moe_experts moe_route ple_ngram qsa_indexer rmsnorm row_select rope_heads sigmoid_gate split_gate lm_head".split()


def test_supports_every_qwen4_block():
    be = CudaBackend.__new__(CudaBackend)
    assert [n for n in NEED if not be.supports(n)] == []


def test_q3_k_experts_stay_raw():
    assert "q3_k" in CudaBackend.raw_expert_fmts


def test_hc_residual_and_split_gate_match_ref():
    be = CudaBackend.__new__(CudaBackend)
    be.ref = TorchRef("cpu")
    from kyojin_core.backends.cuda.backend import _FastRef
    be.fast = _FastRef("cpu")
    x, post, out = torch.randn(3, 4, 8), torch.randn(3, 4), torch.randn(3, 8)
    assert torch.equal(be.hc_residual(x, post, out), be.ref.hc_residual(x, post, out))
    q, g = be.split_gate(torch.randn(3, 2 * 2 * 4), n_head=2, head_dim=4)
    assert q.shape == g.shape == (3, 8)


def test_delegated_blocks_run_exl3_linears_on_the_owner(monkeypatch):
    """gdn / qsa_indexer / ple_ngram run on the fast ref: an EXL3 weight inside them goes to the owner's trellis kernels, any other the ref's linear"""
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.backends.cuda import backend as B
    be = CudaBackend.__new__(CudaBackend)
    be.fast = B._FastRef("cpu")
    be.fast.owner = be
    packed = object()
    seen = []
    monkeypatch.setattr(EK, "_is_exl3", lambda t: t is packed)
    monkeypatch.setattr(B.Exl3Mixin, "linear", lambda self, x, *, weight, bias=None: seen.append(self) or x)
    x, w = torch.randn(2, 4), torch.randn(3, 4)
    assert be.fast.linear(x, weight=packed) is x and seen == [be]
    assert torch.allclose(be.fast.linear(x, weight=w), x @ w.T) and seen == [be]
