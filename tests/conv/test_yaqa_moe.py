# SPDX-License-Identifier: MIT
"""CPU tests for tools/conv/yaqa (torch port + MoE sketch). The trellis quantizer is the `fake` uniform grid here (the real one is CUDA only)."""
import os, sys, shutil, tempfile
import numpy as np
import pytest
torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "conv", "yaqa"))
import yaqa_torch as Y                                                              # noqa: E402
import moe_model as M                                                               # noqa: E402
import moe_sketch as S                                                              # noqa: E402


def rand_h(k, rank, seed):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(k, rank, generator=g)
    return A @ A.T / rank


def test_wavefront_equals_ldlq_without_output_feedback():
    k, n = 256, 128
    g = torch.Generator().manual_seed(0)
    wr = torch.randn(k, n, generator=g)
    q = Y.Quantizer(2, "fake", "cpu")
    L_I, _ = Y.finalize_h(rand_h(k, 64, 1), Y.signs(3, k), 0.025)
    ref = Y.ldlq_ref(wr, L_I, q)
    wq, _ = Y.yaqa_round(wr, L_I, None, q)
    assert torch.equal(ref, wq)
    L_O0 = torch.zeros(n, n)                                                         # H_O = I  ->  L_O' = 0
    wq2, _ = Y.yaqa_round(wr, L_I, L_O0, q)
    assert torch.equal(ref, wq2)
    L_Oi, _ = Y.finalize_h(torch.eye(n), Y.signs(10, n), 0.025)
    assert float(L_Oi.abs().max()) < 1e-6


def test_block_ldl_is_strictly_block_lower_and_factorises():
    H = rand_h(128, 200, 2).double() + 0.1 * torch.eye(128, dtype=torch.float64)
    L = Y.block_ldl(H, 16).double()
    Lv = L.reshape(8, 16, 8, 16)
    for i in range(8):
        assert float(Lv[i, :, i, :].abs().max()) == 0.0
        assert float(Lv[i, :, i + 1:, :].abs().max()) == 0.0 if i < 7 else True
    # LDL: H = (L+I) D (L+I)^T with block-diagonal D
    Lu = L + torch.eye(128, dtype=torch.float64)
    D = torch.linalg.solve(Lu, H) @ torch.linalg.inv(Lu).T
    Dv = D.reshape(8, 16, 8, 16)
    off = sum(float(Dv[i, :, j, :].abs().max()) for i in range(8) for j in range(8) if i != j)
    assert off < 1e-8


def test_quantize_unit_roundtrip_with_fine_grid():
    W = torch.randn(128, 256) * 0.05
    q = Y.Quantizer(8, "fake", "cpu")
    for ho in (None, rand_h(128, 40, 5)):
        deq, proxy, _ = Y.quantize_unit(W, q, 4, rand_h(256, 64, 6), ho)
        assert deq.shape == W.shape
        assert float((deq - W).norm() / W.norm()) < 0.05, "Hadamard / sign / scale round trip is broken"


def test_yaqa_beats_ldlq_on_the_kronecker_proxy():
    out, inn = 128, 256
    g = torch.Generator().manual_seed(7)
    W = torch.randn(out, inn, generator=g) * 0.05
    HI, HO = rand_h(inn, 24, 8), rand_h(out, 12, 9)
    q = Y.Quantizer(2, "fake", "cpu")
    p_l = np.mean([Y.quantize_unit(W, q, s, HI, None)[1] for s in range(3)])
    p_y = np.mean([Y.quantize_unit(W, q, s, HI, HO)[1] for s in range(3)])
    assert p_y < p_l, (p_y, p_l)


def tiny():
    torch.manual_seed(0)
    c = M.Cfg(layers=2, experts=4, topk=2, d=128, ff=128, shared_ff=128, ctx=64, heads=2)
    m = M.MoELM(c)
    seqs = torch.randint(0, 256, (6, 65))
    return m, seqs


def autograd_h(m, seqs, seed):
    HI, HO, H1 = {}, {}, {}
    gen = torch.Generator().manual_seed(seed)
    for p in m.parameters():
        p.requires_grad_(True)
    for s in seqs:
        for p in m.parameters():
            p.grad = None
        S.seq_loss(m, s, gen, input_grad=False).backward()
        for k, u in m.units().items():
            if u.weight.grad is None:
                continue
            G = u.weight.grad.double()
            HI[k] = HI.get(k, 0) + G.T @ G
            HO[k] = HO.get(k, 0) + G @ G.T
    return HI, HO, m.router_grad_nonzero() if hasattr(m, "router_grad_nonzero") else None


@pytest.mark.parametrize("group", [1, 2])
def test_streamed_sketch_equals_autograd(group):
    m, seqs = tiny()
    hi_ref, ho_ref, _ = autograd_h(m, seqs, 11)
    # router must be in the VJP path: its weight gets a gradient
    assert all(float(b.moe.router.weight.grad.abs().sum()) > 0 for b in m.blocks)
    work = tempfile.mkdtemp(dir=os.environ.get("YAQA_TMP", None))
    try:
        out = os.path.join(work, "sk")
        stats = S.sketch_model(m, seqs, out, work, group=group, seed=11, log=lambda *a: None)
        n = len(seqs)
        checked = 0
        for k in m.units():
            hi = S.load_h(out, k, "hi")
            if k not in hi_ref:                                                      # expert that no token of any sequence picked
                assert hi is None and stats[S.uname(k)]["tokens"] == 0
                continue
            ho = S.load_h(out, k, "ho")
            assert torch.allclose(hi.double(), (hi_ref[k] / n).float().double(), rtol=2e-3, atol=1e-6 * float(hi_ref[k].abs().max()))
            assert torch.allclose(ho.double(), (ho_ref[k] / n).float().double(), rtol=2e-3, atol=1e-6 * float(ho_ref[k].abs().max()))
            checked += 1
        assert checked >= 2 * (4 + 4 * 3 + 3)                                    # attention + experts + shared in both layers
        # expert H_1 only counts tokens routed to that expert: trace(H1) ~ (#routed tokens) * mean |x|^2
        k0 = (0, "moe.e0.gate")
        h1 = S.load_h(out, k0, "h1")
        assert stats[S.uname(k0)]["tokens"] > 0 and float(h1.diagonal().sum()) > 0
        left = os.listdir(work)
        assert "factors" not in left, "factor files must be deleted after each layer group"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def test_expert_sees_only_its_tokens():
    m, seqs = tiny()
    work = tempfile.mkdtemp(dir=os.environ.get("YAQA_TMP", None))
    try:
        stats = S.sketch_model(m, seqs, os.path.join(work, "sk"), work, group=2, seed=1, log=lambda *a: None)
        for li in range(2):
            routed = sum(stats[S.uname((li, f"moe.e{e}.gate"))]["tokens"] for e in range(4))
            assert routed == len(seqs) * 64 * 2                                      # every token goes to exactly top-2 experts
            assert stats[S.uname((li, "moe.shared.gate"))]["tokens"] == len(seqs) * 64
            assert stats[S.uname((li, "attn.q"))]["tokens"] == len(seqs) * 64
    finally:
        shutil.rmtree(work, ignore_errors=True)
