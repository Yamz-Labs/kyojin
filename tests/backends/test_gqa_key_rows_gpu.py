"""prompt rows under a per-row key selection (KeyAllow) on the 2 kv head x 256 layout: the block-selection kernel reads its own row format only, so
these rows take another route and match the reference store."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("device only", allow_module_level=True)
from kyojin_core.backends.attn_kernels import AttnKernels  # noqa: E402
from kyojin_core.graph.qsa_allow import KeyAllow  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

H, KV, D, T = 16, 2, 256, 40


class Fast(AttnKernels, TorchRef):
    pass


def _case():
    g = torch.Generator("cuda").manual_seed(0)
    q, k, v = (torch.randn(T, h * D, device="cuda", generator=g).half() for h in (H, KV, KV))
    pos = torch.arange(T, device="cuda")
    sc = torch.rand(T, T, device="cuda", generator=g).masked_fill(pos[None] > pos[:, None], -1)
    val, idx = sc.topk(12, 1)
    idx, o = idx.sort(1)
    return q, k, v, pos, KeyAllow(idx, (val >= 0).gather(1, o), T)


def test_fp16_store():
    q, k, v, pos, allow = _case()
    kw = dict(n_head=H, n_kv=KV, head_dim=D, window=0)
    a = Fast().attn_gqa(q, k, v, pos, allow, state={}, **kw)
    b = TorchRef().attn_gqa(q.float(), k.float(), v.float(), pos, allow.to_dense_mask(T), state={}, **kw)
    assert (a.float() - b.float()).abs().max().item() < 5e-3


def test_packed_store_declines_the_selection(monkeypatch):
    from kyojin_core.kv import qc_rows, qc_sparse
    q, k, v, pos, allow = _case()
    K, V = (t.reshape(T, KV, D).transpose(0, 1).contiguous() for t in (k, v))
    monkeypatch.setattr(qc_sparse, "dequant", lambda *a, **kw: (K, V))
    assert qc_rows.prefill_fp16({}, q, 0, allow, H, KV, D, None) is None
