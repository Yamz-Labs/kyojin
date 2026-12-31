"""Prompt rows of a grouped-query attention (attn_kernels.gqa_prompt, triton_gqa_prefill): causal and sliding window, 16-bit types, head counts and sizes,
strides; and the served attn_gqa of every KV format against the fp32 reference."""
import pytest

from kyojin_core.kv import dense_plan as DP

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


def test_call_rows_split_only_long_products():
    assert DP.prompt_call_rows(8192, 32768, 128) == 2048 and DP.prompt_call_rows(8192, 32768, 256) == 1024
    assert DP.prompt_call_rows(8192, 0, 256) == 0 and DP.prompt_call_rows(2048, 32768, 128) == 0 and DP.prompt_call_rows(4096, 8192, 128) == 0
    assert DP.staged_copy_pays(512, 32, 8) and not DP.staged_copy_pays(128, 32, 8)


def test_key_tiles_take_long_causal_rows_of_the_tile_width_only():
    assert DP.key_tiles_pay(4096, 8192, 128) and DP.key_tiles_pay(8192, 131072, 128)
    assert not DP.key_tiles_pay(4095, 65536, 128) and not DP.key_tiles_pay(4096, 8191, 128)
    assert not any(DP.key_tiles_pay(8192, 65536, d) for d in (64, 96, 256))


def reference(q, K, V, window):
    """q [T, H, D], K / V [N, G, D], the last query on the last key; fp32 math"""
    (T, H, D), N = q.shape, K.shape[0]
    rep, qp, kp = H // K.shape[1], torch.arange(N - T, N, device=q.device)[:, None], torch.arange(N, device=q.device)[None]
    seen = (kp <= qp) & (kp > qp - (window or N + 1))
    qh, k, v = q.float().transpose(0, 1), *(x.float().transpose(0, 1).repeat_interleave(rep, 0) for x in (K, V))
    return (torch.softmax((qh @ k.transpose(1, 2) * D ** -0.5).masked_fill(~seen, float("-inf")), -1) @ v).transpose(0, 1)


def rows(*shape, dtype=torch.float16, seed=0, std=0.7):
    return (torch.randn(*shape, device="cuda", generator=torch.Generator("cuda").manual_seed(seed)) * std).to(dtype)


@gpu
@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-3), (torch.bfloat16, 1.5e-2)])
@pytest.mark.parametrize("H,G,D", [(8, 2, 128), (6, 3, 64), (4, 4, 256), (6, 1, 96), (2, 1, 512)])
@pytest.mark.parametrize("T,past,window", [(33, 0, 7), (200, 90, 100), (700, 300, 257), (300, 500, 0), (130, 0, 0), (129, 1000, 1)])
def test_kernel_is_the_reference(H, G, D, T, past, window, dtype, tol):
    pytest.importorskip("triton")
    from kyojin_core.backends import triton_gqa_prefill as GP
    q, sk, sv = rows(T, H, D, dtype=dtype), rows(G, past + T + 5, D, dtype=dtype, seed=1), rows(G, past + T + 5, D, dtype=dtype, seed=2)
    K, V = (x[:, :past + T].transpose(0, 1) for x in (sk, sv))             # strided keys, rows after the live ones never read
    sk[:, past + T:], sv[:, past + T:] = float("nan"), float("nan")
    assert GP.covers(q, K, V)
    y = GP.prefill(q, K, V, D ** -0.5, window)
    assert (y.float() - reference(q, K, V, window)).abs().max().item() < tol


@gpu
@pytest.mark.parametrize("H,G,D", [(32, 2, 128), (32, 8, 128), (24, 4, 256), (16, 2, 64)])
@pytest.mark.parametrize("T,past,window", [(300, 0, 0), (1100, 700, 0), (1100, 700, 512), (64, 600, 512)])
def test_every_route_is_the_reference(H, G, D, T, past, window):
    from kyojin_core.backends.attn_kernels import gqa_prompt
    from kyojin_core.backends.torch_sdpa_prefill import masked_prefill_sdpa
    q, K, V = rows(H, T, D), rows(G, past + T + 9, D, seed=1), rows(G, past + T + 9, D, seed=2)
    y = gqa_prompt(q, K, V, past + T, window)
    if y is None:
        assert not window
        y = masked_prefill_sdpa(q, K, V, past)
    want = reference(q.transpose(0, 1), *(x[:, :past + T].transpose(0, 1) for x in (K, V)), window).transpose(0, 1)
    assert (y.float() - want).abs().max().item() < 2e-3                     # values reach 2: the fp16 rounding of the exact result alone is 0.9e-3


@gpu
@pytest.mark.parametrize("H,G", [(32, 2), (8, 8)])
def test_long_causal_rows_take_the_key_tiles_and_are_the_reference(H, G):
    pytest.importorskip("triton")
    from kyojin_core.backends.attn_kernels import gqa_prompt
    T, past, D = 4100, 4300, 128
    q, K, V = rows(H, T, D), rows(G, past + T + 9, D, seed=1), rows(G, past + T + 9, D, seed=2)
    K[:, past + T:], V[:, past + T:] = float("nan"), float("nan")
    y = gqa_prompt(q, K, V, past + T)
    assert y is not None
    want = reference(q.transpose(0, 1), *(x[:, :past + T].transpose(0, 1) for x in (K, V)), 0).transpose(0, 1)
    assert (y.float() - want).abs().max().item() < 2e-3


@gpu
@pytest.mark.parametrize("bits,tol", [("", 2e-3), ("8,8", 0.06), ("4,4", 0.7)])
@pytest.mark.parametrize("window", [0, 300])
def test_served_formats(bits, tol, window, monkeypatch):
    """two prompt chunks through the served entry point; a window layer keeps 16-bit keys whatever the format, so it has the 16-bit tolerance"""
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.kv.qc_static import QcAttnMixin

    class Served(QcAttnMixin, AttnKernels, TorchRef):
        pass
    monkeypatch.setenv("KYOJIN_KV_BITS", bits)
    H, G, D, be, state, outs = 8, 2, 128, Served(), {}, []
    q, k, v = rows(900, H * D), rows(900, G * D, seed=1), rows(900, G * D, seed=2)
    for a, b in ((0, 500), (500, 900)):
        outs.append(be.attn_gqa(q[a:b], k[a:b], v[a:b], torch.arange(a, b, device="cuda"), None, n_head=H, n_kv=G, head_dim=D, window=window, state=state).float())
    want = reference(q.view(900, H, D), k.view(900, G, D), v.view(900, G, D), window).reshape(900, -1)
    assert (torch.cat(outs) - want).abs().max().item() < (2e-3 if window else tol)


def latent_case(T, past, H, R, nope, dr, vd):
    N = past + T
    return (rows(T, H, nope + dr), rows(N, R, seed=1), rows(N, dr, seed=2), rows(H, R, nope, seed=3, std=R ** -0.5), rows(H, vd, R, seed=4, std=R ** -0.5))


def latent_reference(q, lat, kpe, kb, vb, window):
    k = torch.cat([torch.einsum("nr,hrd->nhd", lat.double(), kb.double()), kpe.double()[:, None].expand(-1, q.shape[1], -1)], -1)
    return reference(q, k, torch.einsum("nr,hdr->nhd", lat.double(), vb.double()), window)


@gpu
@pytest.mark.parametrize("nope,dr,vd", [(192, 64, 256), (192, 64, 64), (64, 64, 128)])
@pytest.mark.parametrize("T,past,window", [(200, 700, 0), (200, 700, 300), (1200, 0, 0), (300, 0, 50)])
@pytest.mark.parametrize("budget", [1 << 30, 1 << 22])
def test_latent_rows_are_the_reference(nope, dr, vd, T, past, window, budget, monkeypatch):
    """decompressed per head, in one group of heads and in several"""
    import kyojin_core.backends.attn_kernels as AK
    monkeypatch.setattr(AK, "HEADS_BYTES", budget)
    x = latent_case(T, past, 8, 128, nope, dr, vd)
    y = AK.latent_heads_prompt(*x, window)
    if y is None:                                                          # ROCm: causal and short window rows keep the caller's own route
        assert AK._HIP and (not window or T < AK._HEADS_WINDOW_MIN)
        return
    want = latent_reference(*x, window)
    assert (y.float() - want).abs().max().item() < 4e-3 * want.abs().max().item()


@gpu
def test_key_blocks_step_their_tiles_down():
    """key and value 256 at the 128 x 64 tiles need more shared memory than a consumer card has: smaller tiles, not an error"""
    pytest.importorskip("triton")
    from kyojin_core.backends import triton_attn_rows as A
    q, lat, kpe, kb, vb = latent_case(200, 300, 8, 128, 192, 64, 256)
    k, v = torch.einsum("nr,hrd->nhd", lat, kb).contiguous(), torch.einsum("nr,hdr->nhd", lat, vb).contiguous()
    y, _ = A.mla_mha_rows(q, k, kpe, v, 256 ** -0.5, 300, 0)
    want = latent_reference(q, lat, kpe, kb, vb, 0)
    assert (y - want).abs().max().item() < 4e-3 * want.abs().max().item()
