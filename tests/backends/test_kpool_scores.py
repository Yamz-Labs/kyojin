"""fused k-pool indexer scorer (kpool_triton.kpool_scores, the decode / verify path of graph/kpool_block.buffered on a GPU): == the masked
einsum it replaces (sum_h wt * relu(iq . pk), -inf on the blocks not visible from the row's position), and the indexer decode step selects
the same pooled blocks with it (GPU); its shape scope (CPU)."""
import math

import pytest

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


def _ref(iq, wt, pk, pos, cap, k, tail):
    R, H, d = iq.shape
    sc = (torch.relu(torch.matmul(iq.reshape(R * H, d), pk[:cap].T).reshape(R, H, cap)) * wt[:, :, None]).sum(1)
    gend = torch.arange(cap, device=pk.device) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if tail else (gend[None] <= pos[:, None])
    return torch.where(vis, sc, torch.full_like(sc, -math.inf))


@gpu
@pytest.mark.parametrize("H,d,tail,k", [(16, 128, True, 4), (32, 128, False, 4), (64, 128, True, 4), (16, 64, True, 8)])
def test_scores_match_einsum(H, d, tail, k):
    from kyojin_core.backends import kpool_triton as KT
    assert KT.kpool_scores_ok(H, d)
    g = torch.Generator(device="cuda").manual_seed(0)
    cap = 1000
    pk = torch.randn(cap + 24, d, generator=g, device="cuda")
    iq = torch.randn(4, H, d, generator=g, device="cuda")
    wt = torch.randn(4, H, generator=g, device="cuda")
    pos = torch.tensor([0, 5, 2047, cap * k + 50], device="cuda")          # nothing visible, a few blocks, half, everything
    out = KT.kpool_scores(iq, wt, pk, pos, cap, k, tail)
    ref = _ref(iq, wt, pk, pos, cap, k, tail)
    fin = torch.isfinite(ref)
    assert torch.equal(fin, torch.isfinite(out))
    assert torch.allclose(out[fin], ref[fin], rtol=1e-5, atol=1e-4)


def test_scores_scope():
    pytest.importorskip("triton")                     # kpool_triton imports triton at module level (no-triton hosts: Mac)
    from kyojin_core.backends import kpool_triton as KT
    assert not KT.kpool_scores_ok(12, 128) and not KT.kpool_scores_ok(16, 96) and not KT.kpool_scores_ok(128, 128)


@gpu
@pytest.mark.parametrize("H,L", [(32, 16384), (16, 9001)])
def test_indexer_decode_selects_same_blocks(monkeypatch, H, L):
    """kpool_indexer's capture-safe T = 1 step with the fused scorer == with the masked einsum (same selected pooled blocks)"""
    from kyojin_core.backends import torch_ref as TR
    from kyojin_core.backends.attn_kernels import AttnKernels

    class BE(AttnKernels, TR.TorchRef):
        pass
    be = BE()
    D, QL, d = 1024, 512, 128
    g = torch.Generator(device="cuda").manual_seed(1)
    r = lambda *s, sc=1.0, dt=torch.bfloat16: (torch.randn(*s, generator=g, device="cuda") * sc).to(dt)
    IDX = dict(n_head=H, head_dim=d, top_k=2048, kpool=4, select_tail=True, rope_dim=64, rope_base=1e4, eps=1e-5)
    IW = dict(attn_k=r(d, D, sc=D ** -0.5), attn_q_b=r(H * d, QL, sc=QL ** -0.5), k_norm=torch.ones(d, device="cuda"), proj=r(H, D, sc=D ** -0.5),
              ape=r(4, d, sc=0.1, dt=torch.float32), gate=r(d, d, sc=0.1), norm=torch.ones(d, device="cuda"), value=r(d, d, sc=d ** -0.5))
    cur, qa = r(1, D), r(1, QL)
    from kyojin_core.graph import kpool_block as KB
    fused = KB.step_scores

    def einsum_sc(be_, o_, iq, wt, pk, pos, k, select_tail, gend, scale):
        return _ref(iq, wt, pk, pos.reshape(-1), pk.shape[0], k, select_tail)
    sel = {}
    for tag, fn in (("einsum", einsum_sc), ("fused", fused)):
        monkeypatch.setattr(KB, "step_scores", fn)
        be._cur_pos = torch.tensor([0], device="cuda")
        st = {"max_ctx": L + 64}
        be.kpool_indexer(cur, qa, **IDX, **IW, state=st)
        st["pk"].copy_(torch.randn(st["pk"].shape, generator=torch.Generator(device="cuda").manual_seed(2), device="cuda"))
        st["n"] = L - 1
        be._cur_pos = torch.tensor([L - 1], device="cuda")
        a = be.kpool_indexer(cur, qa, **IDX, **IW, state=st)
        sel[tag] = set(a.top_p.reshape(-1)[a.valid_p.reshape(-1)].tolist())
    assert len(sel["fused"]) == len(sel["einsum"]) > 0
    assert len(sel["fused"] & sel["einsum"]) >= 0.995 * len(sel["einsum"])
