"""hc_down_hip (gfx11.5 WMMA hyper-connection prefill down projection) against the torch reference it replaces:
di = F.linear(normed, [down; inject]) in fp16, t = silu(di[:, :rank] / hc).half(), post = 2 sigmoid(di[:, rank:] / hc). Skipped off gfx11.5."""
import pytest
pytest.importorskip("torch")
import torch
import torch.nn.functional as F

pytest.importorskip("triton")
from kyojin_core.ext.hc_fn import hc_down_hip as HD

needs_gfx115 = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip and HD.supported()), reason="gfx11.5 ROCm device only")


def _ref(normed, proj, hc, rank):
    di = F.linear(normed, proj).float()
    return F.silu(di[:, :rank] / hc).half(), 2.0 * torch.sigmoid(di[:, rank:] / hc)


@needs_gfx115
@pytest.mark.parametrize("R", [1, 37, 2048, 3100])
@pytest.mark.parametrize("hc,D,rank", [(4, 2560, 320), (4, 1024, 64), (4, 2048, 256)])
def test_hc_down_matches_reference(R, hc, D, rank):
    g = torch.Generator(device="cuda").manual_seed(R + rank)
    normed = torch.randn(R, hc * D, device="cuda", generator=g).half()
    proj = (torch.randn(rank + hc, hc * D, device="cuda", generator=g) * 0.02).half()
    assert HD.ok(normed, proj, hc, rank)
    t, post = HD.hc_down(normed, proj, hc, rank)
    t_ref, post_ref = _ref(normed, proj, hc, rank)
    assert t.shape == (R, rank) and t.dtype == torch.float16 and post.shape == (R, hc) and post.dtype == torch.float32
    torch.testing.assert_close(t.float(), t_ref.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(post, post_ref, atol=2e-3, rtol=2e-3)


@needs_gfx115
@pytest.mark.parametrize("R", [5, 64, 300])
@pytest.mark.parametrize("hc,D,rank", [(4, 2560, 320), (4, 2048, 256), (4, 1024, 70)])
def test_the_tile_changes_no_bit(R, hc, D, rank, monkeypatch):
    g = torch.Generator(device="cuda").manual_seed(R)
    x = torch.randn(R, hc, D, device="cuda", generator=g).half()
    proj = (torch.randn(rank + hc, hc * D, device="cuda", generator=g) * 0.02).half()
    rs, nw = torch.rand(R * hc, device="cuda", generator=g) + 0.5, torch.rand(hc * D, device="cuda", generator=g) + 0.5
    first = None
    for plan in ((32, 128, 64, 1, 1), (64, 128, 64, 1, 1), (32, 128, 64, 2, 2), (64, 64, 128, 1, 1)):
        monkeypatch.setattr(HD, "tile", lambda *a, p=plan: p)
        out = HD.hc_down_stream(x, proj, hc, rank, rs, nw)
        first = first or out
        assert all(torch.equal(a, b) for a, b in zip(out, first)), plan


@needs_gfx115
def test_hc_down_gate_rejects_bad_shapes():
    normed = torch.zeros(8, 4 * 2560, device="cuda", dtype=torch.float16)
    assert not HD.ok(normed, torch.zeros(323, 4 * 2560, device="cuda", dtype=torch.float16), 4, 320)      # rows != rank + hc
    assert not HD.ok(normed.float(), torch.zeros(324, 4 * 2560, device="cuda"), 4, 320)                   # fp32 operands
    assert not HD.ok(normed[:, :4 * 2560 - 64], torch.zeros(324, 4 * 2560 - 64, device="cuda", dtype=torch.float16), 4, 320)  # K % 128


@needs_gfx115
@pytest.mark.parametrize("T", [37, 2048])
def test_hc_gated_mix_prefill_same_as_hipblaslt_path(T, monkeypatch):
    """the fused gated-mix prefill with the hc_down kernel == the same call on the hipBLASLt down-projection path"""
    from kyojin_core.backends import fastops_triton as FT
    hc, D, rank = 4, 2560, 320
    g = torch.Generator(device="cuda").manual_seed(T)
    x = torch.randn(T, hc, D, device="cuda", generator=g).half()
    norm = (1.0 + 0.1 * torch.randn(hc * D, device="cuda", generator=g))
    down = (torch.randn(rank, hc * D, device="cuda", generator=g) * 0.02).half()
    up = (torch.randn(hc * D, rank, device="cuda", generator=g) * 0.02).half()
    inject = (torch.randn(hc, hc * D, device="cuda", generator=g) * 0.02).half()
    kw = dict(hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)
    monkeypatch.setattr(FT, "_HC_CUT16", 0)                  # few rows take the cut 16-bit products by default: this is about the kernel
    calls = []
    real, real_s = HD.hc_down, HD.hc_down_stream
    monkeypatch.setattr(HD, "hc_down", lambda *a: calls.append(1) or real(*a))
    monkeypatch.setattr(HD, "hc_down_stream", lambda *a: calls.append(2) or real_s(*a))
    m_new, i_new = FT.hc_gated_mix(x, **kw)
    assert calls, "hc_down kernel not taken"
    monkeypatch.setattr(HD, "ok", lambda *a: False)
    monkeypatch.setattr(HD, "ok_stream", lambda *a: False)
    m_old, i_old = FT.hc_gated_mix(x, **kw)
    assert m_new.dtype == m_old.dtype and i_new.dtype == i_old.dtype and i_new.shape == i_old.shape
    torch.testing.assert_close(m_new.float(), m_old.float(), atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(i_new.float(), i_old.float(), atol=2e-3, rtol=2e-3)


@needs_gfx115
@pytest.mark.parametrize("T", [37, 2048])
@pytest.mark.parametrize("residual", [False, True])
def test_hc_gated_mix_stream_norm_bitwise(T, residual, monkeypatch):
    """FUSE_NORM hc_down_stream (norm built in the A load path, no nf buffer) == the two-step norm(nf) + hc_down path, bitwise"""
    from kyojin_core.backends import fastops_triton as FT
    from kyojin_core.ext.hc_fn import hc_down_hip as HD
    hc, D, rank = 4, 2048, 256
    g = torch.Generator(device="cuda").manual_seed(T)
    x = (torch.randn(T, hc, D, device="cuda", generator=g) * 3).half()
    post = torch.rand(T, hc, device="cuda", generator=g)
    out = torch.randn(T, D, device="cuda", generator=g).half()
    norm = (1.0 + 0.1 * torch.randn(hc * D, device="cuda", generator=g)).half()
    down = (torch.randn(rank, hc * D, device="cuda", generator=g) * 0.02).half()
    up = (torch.randn(hc * D, rank, device="cuda", generator=g) * 0.02).half()
    inject = (torch.randn(hc, hc * D, device="cuda", generator=g) * 0.02).half()
    kw = dict(hc=hc, eps=1e-6, use_combine=True, norm=norm, down=down, up=up, inject=inject)

    def run(sn):
        monkeypatch.setattr(HD, "ok_stream", real_ok if sn else lambda *a: False)
        if residual:
            xr, res = FT.hc_residual_gated_mix(x, post, out, torch.float16, **kw)
            return (xr,) + tuple(res)
        return (x,) + tuple(FT.hc_gated_mix(x, **kw))

    monkeypatch.setattr(FT, "_HC_CUT16", 0)                  # few rows take the cut 16-bit products by default: this is about the kernel
    calls = []
    real, real_ok = HD.hc_down_stream, HD.ok_stream
    monkeypatch.setattr(HD, "hc_down_stream", lambda *a: calls.append(1) or real(*a))
    a = run(False)
    b = run(True)
    assert calls, "hc_down_stream kernel not taken"
    for u, v in zip(a, b):
        assert u.dtype == v.dtype and u.shape == v.shape and torch.equal(u, v)


def test_hc_down_grid_plan():
    """64-row tiles while the grid (column tiles x row blocks) leaves a block slot free (< 80 = 2 blocks per CU), 32-row tiles from 80 blocks on"""
    assert [HD._bm(R, 256) for R in (1024, 2048, 2304, 2496, 2560, 3072, 4096, 8192)] == [64, 64, 64, 64, 32, 32, 32, 32]
    assert [HD._bm(R, 320) for R in (1536, 2048)] == [64, 32]
    assert HD._bm(37, 64) == 64
