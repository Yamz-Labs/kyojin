import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import attn_kernels


def _inputs(H, R, N, P, dev, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    nope = 256 - P
    k_b = (torch.randn(H, R, nope, generator=g, device=dev) * 0.1).half()
    v_b = (torch.randn(H, 256, R, generator=g, device=dev) * 0.1).half()
    kc = torch.randn(N, R + P, generator=g, device=dev).half()
    return kc, k_b, v_b, nope


def _slab_ref(kc, k_b, v_b, nope, P):
    """the former formulation: one bmm of the clamped latent into a [H, N, 512] slab, then the rope key broadcast into K cols nope..255"""
    H, R = k_b.shape[0], k_b.shape[1]
    lat = kc[:, :R].float().clamp(-65504.0, 65504.0).half()
    W = torch.zeros(H, R, 512, dtype=torch.float16, device=kc.device)
    W[:, :, :nope] = k_b
    W[:, :, 256:] = v_b.transpose(1, 2)
    slab = torch.bmm(lat.unsqueeze(0).expand(H, kc.shape[0], R), W)
    if P > 0:
        slab[:, :, nope:256] = kc[:, R:].half()[None]
    return slab[:, :, :256].permute(1, 0, 2), slab[:, :, 256:].permute(1, 0, 2)


@pytest.mark.parametrize("P", [0, 32])
def test_head_major_kv_matches_einsum(P):
    H, R, N = 3, 16, 10
    kc, k_b, v_b, nope = _inputs(H, R, N, P, "cpu")
    attn_kernels._KV_W_CACHE.clear()
    k, v = attn_kernels._ck_kv_head_major(kc, k_b, v_b, nope, P)
    lat = kc[:, :R].float()
    kn = torch.einsum("nr,hrk->nhk", lat, k_b.float())
    vv = torch.einsum("nr,hdr->nhd", lat, v_b.float())
    if P:
        kn = torch.cat([kn, kc[:, R:].float()[:, None, :].expand(N, H, P)], -1)
        assert torch.equal(k[..., nope:], kc[:, R:][:, None, :].expand(N, H, P))     # the identity block copies the rope key exactly
    assert k.shape == (N, H, 256) and v.shape == (N, H, 256)
    assert k.stride(2) == 1 and v.stride(2) == 1 and k.stride(0) == 256 and k.stride(1) == N * 256
    assert torch.allclose(k.float(), kn, atol=2e-2, rtol=2e-2)
    assert torch.allclose(v.float(), vv, atol=2e-2, rtol=2e-2)
    k2, _ = attn_kernels._ck_kv_head_major(kc, k_b, v_b, nope, P)      # cached weights reused
    assert len(attn_kernels._KV_W_CACHE) == 1 and torch.equal(k, k2)


def test_a_new_weight_at_the_address_of_a_freed_one_is_not_the_cached_one():
    kc, k_b, v_b, nope = _inputs(3, 16, 10, 32, "cpu")
    attn_kernels._KV_W_CACHE.clear()
    raw = bytearray(k_b.numel() * 2)
    held = lambda x: torch.frombuffer(raw, dtype=torch.float16).view_as(k_b).copy_(x)                # the same address for both weights
    a = held(k_b)
    k, _ = attn_kernels._ck_kv_head_major(kc, a, v_b, nope, 32)
    at, ver = a.data_ptr(), a._version
    del a
    b = held(k_b * 2)
    assert (b.data_ptr(), b._version) == (at, ver)
    k2, _ = attn_kernels._ck_kv_head_major(kc, b, v_b, nope, 32)
    assert not torch.equal(k2[..., :nope], k[..., :nope]) and len(attn_kernels._KV_W_CACHE) == 1
    assert torch.equal(k2, attn_kernels._ck_kv_head_major(kc, b.clone(), v_b, nope, 32)[0])


def test_fp16_clamp_keeps_the_fp32_round_trip():
    """the fp16 store is clamped in fp16: inf -> +-65504, nan kept, -0 kept, like the former float -> clamp -> half"""
    kc, k_b, v_b, nope = _inputs(2, 16, 6, 32, "cpu", seed=3)
    kc[0, 1], kc[1, 2], kc[2, 3], kc[3, 4] = float("inf"), float("-inf"), float("nan"), -0.0
    out = torch.empty(6, 16, dtype=torch.float16)
    torch.clamp(kc[:, :16], -65504.0, 65504.0, out=out)
    ref = kc[:, :16].float().clamp(-65504.0, 65504.0).half()
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU GEMM")
@pytest.mark.parametrize("H,N,P", [(64, 4607, 64), (32, 8192, 64), (16, 1000, 0)])
def test_head_major_kv_bitwise_the_slab_form(H, N, P):
    """the two GEMMs (identity rows for the rope key) give bitwise the former slab GEMM + broadcast copy at the hy4 window / DSA shapes"""
    kc, k_b, v_b, nope = _inputs(H, 512, N, P, "cuda", seed=1)
    kc = (kc.float() * 3).half()
    attn_kernels._KV_W_CACHE.clear()
    k, v = attn_kernels._ck_kv_head_major(kc, k_b, v_b, nope, P)
    kr, vr = _slab_ref(kc, k_b, v_b, nope, P)
    assert torch.equal(k.contiguous().view(torch.int16), kr.contiguous().view(torch.int16))
    assert torch.equal(v.contiguous().view(torch.int16), vr.contiguous().view(torch.int16))
