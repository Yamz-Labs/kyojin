# SPDX-License-Identifier: MIT
"""Low-rank relative-bias + sink GQA prefill attention: the gfx11 WMMA `.hip` kernel against its Triton variant on real prefill shapes."""
from __future__ import annotations

import pytest
torch = pytest.importorskip("torch")


def _gpu_hip_ready() -> bool:
    try:
        import torch
        import triton  # noqa: F401
        if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
            return False
        from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as A
        return A._hip_lr_lib() is not None
    except Exception:
        return False


def _parity_metrics(a, b) -> tuple[float, float, float]:
    """Return `(max_abs_diff, min_row_cosine, max_row_kl)` between two `[T, nh, hd]` attention outputs."""
    import torch
    af, bf = a.float(), b.float()
    max_abs = float((af - bf).abs().max().item())
    # Row-wise cosine similarity across head_dim
    a_flat = af.reshape(-1, af.shape[-1])
    b_flat = bf.reshape(-1, bf.shape[-1])
    cos = torch.nn.functional.cosine_similarity(a_flat, b_flat, dim=-1, eps=1e-8)
    min_cos = float(cos.min().item())
    # Symmetric KL divergence of softmax-normalized output distributions along head_dim (numerical floor proxy)
    pa = torch.softmax(a_flat, dim=-1).clamp_min(1e-8)
    pb = torch.softmax(b_flat, dim=-1).clamp_min(1e-8)
    kl_ab = (pa * (pa.log() - pb.log())).sum(dim=-1)
    kl_ba = (pb * (pb.log() - pa.log())).sum(dim=-1)
    max_kl = float((0.5 * (kl_ab + kl_ba)).max().item())
    return max_abs, min_cos, max_kl


GPU_PARITY_CASES = [
    # (T, pos0, nh, nkv, swa, window, extent, dtype_name)
    # ink2-class GQA 24/8, fp16 & bf16, local SWA & global
    (256, 0, 24, 8, True, 1024, 1024, "float16"),
    (256, 512, 24, 8, False, 0, 1024, "bfloat16"),
    (1024, 0, 24, 8, True, 1024, 1024, "float16"),
    (1024, 1024, 24, 8, False, 0, 1024, "bfloat16"),
    (4096, 0, 24, 8, True, 1024, 1024, "float16"),
    (4096, 0, 24, 8, False, 0, 1024, "float16"),
    # hy4-class GQA 32/8
    (256, 0, 32, 8, True, 1024, 1024, "float16"),
    (1024, 512, 32, 8, False, 0, 1024, "bfloat16"),
    # fn-class GQA 16/2
    (256, 0, 16, 2, True, 1024, 1024, "float16"),
    (1024, 0, 16, 2, False, 0, 1024, "bfloat16"),
]


@pytest.mark.skipif(not _gpu_hip_ready(), reason="ROCm gfx11 GPU + Triton + attn_relbias_sink_pf_lr.hip")
@pytest.mark.parametrize("T,pos0,nh,nkv,swa,window,extent,dtype_name", GPU_PARITY_CASES)
def test_gpu_relbias_hip_vs_triton_parity(T, pos0, nh, nkv, swa, window, extent, dtype_name):
    import torch
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as A

    hd, rk = 128, 16
    N = pos0 + T
    dt = getattr(torch, dtype_name)
    g = torch.Generator(device="cpu").manual_seed(T * 13 + pos0 * 7 + nh * 3 + nkv + int(swa))
    q = (torch.randn(T, nh, hd, generator=g) * 0.5).to(device="cuda", dtype=dt)
    k = (torch.randn(nkv, N, hd, generator=g) * 0.5).to(device="cuda", dtype=dt)
    v = (torch.randn(nkv, N, hd, generator=g) * 0.5).to(device="cuda", dtype=dt)
    R = (torch.randn(T, nh, rk, generator=g) * 0.6).to(device="cuda", dtype=torch.float32)
    tbl = (torch.randn(rk, extent, generator=g) * 0.2).to(device="cuda", dtype=torch.float32)
    sinks = torch.randn(T, nh, generator=g).to(device="cuda", dtype=torch.float32)

    args = (q, k, v, R, tbl, sinks, pos0, 0, swa, window, extent)
    out_tri = A.attn_prefill_lr_triton(*args)
    out_hip = A.attn_prefill_lr_hip(*args)

    assert out_hip.shape == out_tri.shape == (T, nh, hd)
    assert out_hip.dtype == out_tri.dtype == torch.float32
    assert torch.isfinite(out_hip).all() and torch.isfinite(out_tri).all()

    max_abs, min_cos, max_kl = _parity_metrics(out_hip, out_tri)
    assert max_abs < 4e-3, f"max_abs={max_abs:.3e} (T={T} pos0={pos0} {nh}/{nkv} swa={swa} {dtype_name})"
    assert min_cos > 0.9999, f"min_cos={min_cos:.6f} (T={T} pos0={pos0} {nh}/{nkv} swa={swa} {dtype_name})"
    assert max_kl < 1e-4, f"max_kl={max_kl:.3e} (T={T} pos0={pos0} {nh}/{nkv} swa={swa} {dtype_name})"


def test_prompt_tile_of_each_device():
    """64 query rows per tile on gfx11 from 256 rows of a global layer only, 128 on sm_86 over 2048 keys; the tile of a device is data of its table"""
    from kyojin_core.backends.torch_tables import CUDA, ROCM

    assert [ROCM.prefill_tile(T, w)["bq"] for T, w in ((255, 0), (256, 0), (8192, 0), (256, 512), (8192, 512))] == [32, 64, 64, 32, 32]
    assert [CUDA.prefill_tile(*a)["bq"] for a in ((255, 0, 8192), (256, 0, 2048), (512, 0, 1024), (512, 512, 8192), (2048, 512, 0))] == [32, 128, 32, 32, 128]
    assert {t.prefill_tile(8192, 512)["bn"] for t in (CUDA, ROCM)} == {32}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
@pytest.mark.parametrize("T,P", [(300, 0), (300, 1700), (1000, 3000)])
def test_the_served_tile_is_the_small_one_up_to_rounding(T, P):
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as A
    from kyojin_core.backends.torch_tables import CUDA, ROCM

    torch.manual_seed(5)
    x = lambda *s, d=torch.float16: torch.randn(*s, device="cuda", dtype=d)
    nh, nkv, hd, ext, f32 = 8, 2, 128, 512, torch.float32
    a = x(T, nh, hd) * 0.3, x(nkv, T + P, hd), x(nkv, T + P, hd), x(T, nh, ext, d=f32), x(T, nh, d=f32), P, 0, False, 0, ext
    tile = (ROCM if torch.version.hip else CUDA).prefill_tile(T, 0, T + P)
    small, served = A.attn_prefill(*a, bq=32, bn=32), A.attn_prefill(*a, **tile)
    assert torch.isfinite(served).all() and float((small - served).abs().max()) < 1e-4
