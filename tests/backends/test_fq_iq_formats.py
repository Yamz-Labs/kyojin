# SPDX-License-Identifier: MIT
"""Unit & GPU parity tests for unified CUDA+ROCm GGUF IQ/K-quant formats
(Q2_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, IQ2_XXS MoE + K>8192, IQ4_NL)."""
from __future__ import annotations

import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core import fastpath
from kyojin_core.weights import ggml_dequant, ggml_grids, ggml_grids_gen, gguf

_TYPES_BY_NAME = {n.upper(): (be, bb) for n, be, bb in gguf.TYPES.values()}


NEW_FORMATS = ("q2_k", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_m", "iq2_xxs", "iq4_nl")
ALL_KQ_FORMATS = ("q4_k", "q5_k", "q6_k", "iq4_xs", "q3_k") + NEW_FORMATS


def _torch_mods():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from kyojin_core.backends import foreign_quant_kernels as FQ
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    return torch, F, FQ, CudaBackend, TorchRocmBackend


def _make_valid_blocks(fmt: str, shape: tuple[int, ...], seed: int, scale: float = 0.25) -> np.ndarray:
    """Generate random GGUF packed bytes with strictly finite fp16 block scales."""
    rng = np.random.default_rng(seed)
    be, bb = _TYPES_BY_NAME[fmt.upper()]
    k = shape[-1]
    assert k % be == 0
    nb = k // be
    lead = shape[:-1]
    raw = rng.integers(0, 256, size=lead + (nb, bb), dtype=np.uint8)
    scale_f16 = rng.uniform(-scale, scale, size=lead + (nb,)).astype(np.float16)
    scale_u16 = scale_f16.view(np.uint16)

    if fmt == "q2_k":
        d_u16 = scale_u16
        dmin_u16 = rng.uniform(-0.15, 0.15, size=lead + (nb,)).astype(np.float16).view(np.uint16)
        raw[..., 80:82] = d_u16.view(np.uint8).reshape(lead + (nb, 2))
        raw[..., 82:84] = dmin_u16.view(np.uint8).reshape(lead + (nb, 2))
    elif fmt == "iq1_m":
        # fp16 delta is split across the top 4 bits of the 4 uint16 scale words at bytes [48:56].
        sc = raw[..., 48:56].copy().view(np.uint16)
        for j in range(4):
            nib = ((scale_u16 >> (4 * j)) & 0xF).astype(np.uint16)
            sc[..., j] = (sc[..., j] & np.uint16(0x0FFF)) | (nib << np.uint16(12))
        raw[..., 48:56] = sc.view(np.uint8)
    elif fmt in ("iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl"):
        raw[..., 0:2] = scale_u16.view(np.uint8).reshape(lead + (nb, 2))
    elif fmt in ("q4_k", "q5_k"):
        dmin_u16 = rng.uniform(-0.15, 0.15, size=lead + (nb,)).astype(np.float16).view(np.uint16)
        raw[..., 0:2] = scale_u16.view(np.uint8).reshape(lead + (nb, 2))
        raw[..., 2:4] = dmin_u16.view(np.uint8).reshape(lead + (nb, 2))
    elif fmt == "q6_k":
        raw[..., 208:210] = scale_u16.view(np.uint8).reshape(lead + (nb, 2))
    elif fmt == "q3_k":
        raw[..., 108:110] = scale_u16.view(np.uint8).reshape(lead + (nb, 2))
    elif fmt == "iq4_xs":
        raw[..., 0:2] = scale_u16.view(np.uint8).reshape(lead + (nb, 2))
    return np.ascontiguousarray(raw.reshape(lead + (nb * bb,)))


class _FakeWeight:
    def __init__(self, fmt: str, shape: tuple[int, ...], raw: np.ndarray, name: str = "w"):
        self.fmt = fmt
        self.shape = tuple(shape)
        self._raw = np.ascontiguousarray(raw)
        self.nbytes = int(self._raw.nbytes)
        self.name = name

    def view(self):
        return self._raw


# ---------------------------------------------------------------------------
# CPU tests (always executed)
# ---------------------------------------------------------------------------

def test_make_valid_blocks_and_ggml_dequant_finite():
    for idx, fmt in enumerate(ALL_KQ_FORMATS):
        assert fmt in fastpath.FMT_TOKENS
        K = 352 if fmt == "iq4_nl" else 512
        raw = _make_valid_blocks(fmt, (7, K), seed=10 + idx)
        w = ggml_dequant.dequant(fmt.upper(), raw, K)
        assert w.shape == (7, K)
        assert np.isfinite(w).all(), f"{fmt}: non-finite dequant"


def test_registry_and_metadata_complete():
    _torch, _F, FQ, CudaBackend, TorchRocmBackend = _torch_mods()
    assert set(FQ.KQ_FMT_ID) == set(ALL_KQ_FORMATS)
    assert sorted(FQ.KQ_FMT_ID.values()) == list(range(13))
    for fmt in ALL_KQ_FORMATS:
        be, bb = _TYPES_BY_NAME[fmt.upper()]
        assert FQ.KQ_BLOCK_GROUP[fmt] == be
        assert FQ.KQ_BLOCK_BYTES[fmt] == bb
        assert fmt in FQ.DENSE_FQ_FMTS
        assert fmt in FQ.MOE_KQ_FMTS
        assert fmt in FQ.ForeignQuantMixin.raw_dense_fmts
        assert fmt in CudaBackend.raw_expert_fmts
        assert fmt in TorchRocmBackend.raw_expert_fmts
        assert fmt in fastpath.FMT_TOKENS
        assert fmt in FQ._KQ_DEQUANT_FN
        if fmt != "iq2_xxs":
            assert fmt in FQ._KQ_GEMV_FN


def test_shape_rules_and_iq2_xxs_large_k():
    _torch, _F, FQ, _cb, _rb = _torch_mods()
    for fmt in ("q2_k", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_m", "iq2_xxs"):
        assert FQ._shape_ok(fmt, 64, 256)
        assert FQ._shape_ok(fmt, 64, 12288)
        assert not FQ._shape_ok(fmt, 64, 128)
        assert not FQ._shape_ok(fmt, 0, 256)
    assert FQ._shape_ok("iq4_nl", 64, 32)
    assert FQ._shape_ok("iq4_nl", 64, 352)
    assert not FQ._shape_ok("iq4_nl", 64, 48)


def test_ext_compat_guards():
    _torch, _F, FQ, _cb, _rb = _torch_mods()
    old_ext = SimpleNamespace(fq_gemv_q4_k_q8=object(), fq_dequant_q4_k=object())
    assert FQ._ext_supports_dense(old_ext, "q4_k", 4096)
    assert FQ._ext_supports_dense(old_ext, "iq2_xxs", 8192)
    assert not FQ._ext_supports_dense(old_ext, "iq2_xxs", 12288)
    assert not FQ._ext_supports_dense(old_ext, "iq3_s", 4096)
    assert not FQ._ext_supports_dense(old_ext, "iq4_nl", 352)
    assert FQ._ext_supports_moe(old_ext, "q4_k", "q3_k", "q6_k")
    assert not FQ._ext_supports_moe(old_ext, "iq3_s", "iq3_s", "iq3_s")
    assert not FQ._ext_supports_moe(old_ext, "q4_k", "q4_k", "iq4_nl")

    new_attrs = {fn: object() for fn in FQ._KQ_GEMV_FN.values()}
    new_attrs.update({fn: object() for fn in FQ._KQ_DEQUANT_FN.values()})
    new_ext = SimpleNamespace(**new_attrs)
    for fmt in ALL_KQ_FORMATS:
        assert FQ._ext_supports_dense(new_ext, fmt, 12288)
        assert FQ._ext_supports_moe(new_ext, fmt, fmt, fmt)


def test_fq_tables_iq_cuh_matches_ggml_grids():
    """Verify generated lookup tables in fq_tables_iq.cuh match ggml_grids bit-for-bit."""
    cuh = os.path.join(
        os.path.dirname(__file__),
        "..", "..", "kyojin_core", "ext", "csrc", "foreign_quant", "fq_tables_iq.cuh",
    )
    txt = open(cuh, encoding="utf-8").read()

    def _parse_u64_array(name: str) -> np.ndarray:
        m = re.search(rf"{name}\[\d+\]\s*=\s*\{{(.*?)\}};", txt, re.S)
        assert m is not None, f"missing table {name}"
        vals = [int(tok.rstrip("ULLull"), 0) for tok in re.findall(r"0x[0-9a-fA-F]+(?:ULL|ull)?", m.group(1))]
        return np.array(vals, dtype=np.uint64)

    def _parse_u32_array(name: str) -> np.ndarray:
        m = re.search(rf"{name}\[\d+\]\s*=\s*\{{(.*?)\}};", txt, re.S)
        assert m is not None, f"missing table {name}"
        vals = [int(tok.rstrip("Uu"), 0) for tok in re.findall(r"0x[0-9a-fA-F]+(?:U|u)?", m.group(1))]
        return np.array(vals, dtype=np.uint32)

    assert np.array_equal(_parse_u64_array("FQ_IQ2XS_GRID").view(np.uint8).reshape(512, 8), ggml_grids_gen.iq2_grid("xs"))
    assert np.array_equal(_parse_u64_array("FQ_IQ2S_GRID").view(np.uint8).reshape(1024, 8), ggml_grids_gen.iq2_grid("s"))
    assert np.array_equal(_parse_u32_array("FQ_IQ3XXS_GRID"), np.array(ggml_grids.IQ3XXS_GRID, dtype=np.uint32))
    assert np.array_equal(_parse_u32_array("FQ_IQ3S_GRID"), np.array(ggml_grids.IQ3S_GRID, dtype=np.uint32))
    assert np.array_equal(_parse_u32_array("FQ_IQ3XXS_GRID").view(np.uint8).reshape(256, 4), ggml_grids_gen.iq3_grid("xxs"))
    assert np.array_equal(_parse_u32_array("FQ_IQ3S_GRID").view(np.uint8).reshape(512, 4), ggml_grids_gen.iq3_grid("s"))
    assert np.array_equal(_parse_u64_array("FQ_IQ1M_GRID").view(np.int8).reshape(2048, 8), ggml_grids_gen.iq1_grid())


# ---------------------------------------------------------------------------
# GPU tests (CUDA & ROCm)
# ---------------------------------------------------------------------------

def _require_gpu_iq_ext():
    torch, F, FQ, _cb, _rb = _torch_mods()
    if not torch.cuda.is_available():
        pytest.skip("no CUDA/ROCm GPU available")
    ext = FQ._get_ext()
    if ext is None or not hasattr(ext, FQ._IQ_EXT_MARKER):
        pytest.skip("kyojin_ext not built with IQ/K-quant kernels")
    return torch, F, FQ, ext


@pytest.mark.parametrize("fmt", NEW_FORMATS)
def test_gpu_dequant_bit_exact(fmt: str):
    torch, _F, FQ, ext = _require_gpu_iq_ext()
    N = 37
    K = 352 if fmt == "iq4_nl" else 512
    raw = _make_valid_blocks(fmt, (N, K), seed=100 + FQ.KQ_FMT_ID[fmt])
    ref_f32 = ggml_dequant.dequant(fmt.upper(), raw, K)
    ref_f16 = torch.from_numpy(ref_f32).to(torch.float16)

    if fmt == "iq2_xxs":
        packed = torch.from_numpy(raw).cuda().view(N, K // 256, 66).contiguous()
    else:
        packed = torch.from_numpy(raw).cuda().contiguous()
    out = torch.empty((N, K), dtype=torch.float16, device="cuda")
    getattr(ext, FQ._KQ_DEQUANT_FN[fmt])(packed, out)
    torch.cuda.synchronize()

    diff = (out.cpu().float() - ref_f16.float()).abs().max().item()
    assert diff == 0.0, f"{fmt}: dequant mismatch max_abs={diff}"


@pytest.mark.parametrize("fmt", NEW_FORMATS)
def test_gpu_dequant_grouped_bit_exact(fmt: str):
    torch, _F, FQ, ext = _require_gpu_iq_ext()
    E, N = 4, 29
    K = 352 if fmt == "iq4_nl" else 512
    raw = _make_valid_blocks(fmt, (E, N, K), seed=200 + FQ.KQ_FMT_ID[fmt])
    ref_f16 = torch.from_numpy(ggml_dequant.dequant(fmt.upper(), raw, K)).to(torch.float16)

    slab = torch.from_numpy(raw).cuda().contiguous()
    ex_bytes = int(slab[0].numel())
    base = slab.data_ptr()
    ptrs = torch.tensor([base + e * ex_bytes for e in range(E)], dtype=torch.int64, device="cuda")
    out = torch.empty((E, N, K), dtype=torch.float16, device="cuda")
    ext.fq_dequant_kq_grouped(ptrs, out, 0, E, N, K, FQ.KQ_FMT_ID[fmt])
    torch.cuda.synchronize()

    diff = (out.cpu().float() - ref_f16.float()).abs().max().item()
    assert diff == 0.0, f"{fmt}: grouped dequant mismatch max_abs={diff}"


@pytest.mark.parametrize("fmt", [f for f in NEW_FORMATS if f != "iq2_xxs"])
@pytest.mark.parametrize("M", [1, 2, 4, 8, 12])
def test_gpu_gemv_q8_parity(fmt: str, M: int):
    torch, _F, FQ, ext = _require_gpu_iq_ext()
    N = 67
    K = 352 if fmt == "iq4_nl" else 1024
    raw = _make_valid_blocks(fmt, (N, K), seed=300 + FQ.KQ_FMT_ID[fmt] * 17 + M)
    w_ref = torch.from_numpy(ggml_dequant.dequant(fmt.upper(), raw, K)).cuda()
    g = torch.Generator(device="cuda").manual_seed(42 + M)
    x = (torch.randn((M, K), generator=g, device="cuda", dtype=torch.float16) * 0.5).contiguous()

    qb = ext.fq_q8_scratch(0, M, K)
    ext.fq_quant_q8_1_rows(x, qb)
    packed = torch.from_numpy(raw).cuda().contiguous()
    out = torch.empty((M, N), dtype=torch.float32, device="cuda")
    getattr(ext, FQ._KQ_GEMV_FN[fmt])(qb, packed, out)
    torch.cuda.synchronize()

    ref = x.float() @ w_ref.t()
    rel = (out - ref).norm().item() / max(ref.norm().item(), 1e-6)
    assert rel < 1.5e-2, f"{fmt} M={M}: gemv rel_l2={rel:.5f}"


def test_gpu_iq2_xxs_large_k_over_8192():
    torch, _F, FQ, ext = _require_gpu_iq_ext()
    N, K, M = 32, 12288, 3
    raw = _make_valid_blocks("iq2_xxs", (N, K), seed=555)
    w_ref = torch.from_numpy(ggml_dequant.dequant("IQ2_XXS", raw, K)).cuda()
    x = (torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.25).contiguous()

    packed = torch.from_numpy(raw).cuda().view(N, K // 256, 66).contiguous()
    out = torch.empty((M, N), dtype=torch.float32, device="cuda")
    ext.fq_gemv_iq2_xxs(x, packed, out)
    torch.cuda.synchronize()

    ref = x.float() @ w_ref.t()
    rel = (out - ref).norm().item() / max(ref.norm().item(), 1e-6)
    assert rel < 1.5e-2, f"iq2_xxs K={K}: rel_l2={rel:.5f}"


@pytest.mark.parametrize("fmt", NEW_FORMATS)
@pytest.mark.parametrize("M", [1, 12, 48])
def test_gpu_linear_dispatch(fmt: str, M: int):
    torch, _F, FQ, _ext = _require_gpu_iq_ext()
    N = 48
    K = 352 if fmt == "iq4_nl" else 512
    raw = _make_valid_blocks(fmt, (N, K), seed=600 + FQ.KQ_FMT_ID[fmt] * 31 + M)
    w_ref = torch.from_numpy(ggml_dequant.dequant(fmt.upper(), raw, K)).cuda()
    w = _FakeWeight(fmt, (N, K), raw, name=f"lin_{fmt}_{M}")
    x = (torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.5).contiguous()
    owner = SimpleNamespace()
    assert FQ.can_handle_dense(x, w)

    y = FQ.linear(owner, x, w)
    torch.cuda.synchronize()
    ref = x.float() @ w_ref.t()
    rel = (y.float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    assert rel < 2.0e-2, f"linear {fmt} M={M}: rel_l2={rel:.5f}"


@pytest.mark.parametrize(
    "fg,fu,fd,H,I,R",
    [
        ("q2_k", "q2_k", "q2_k", 512, 512, 1),
        ("iq2_xs", "iq2_xs", "iq2_xs", 512, 512, 4),
        ("iq2_s", "iq2_s", "iq2_s", 512, 512, 1),
        ("iq3_xxs", "iq3_xxs", "iq3_xxs", 512, 512, 1),
        ("iq3_s", "iq3_s", "iq3_s", 512, 512, 4),
        ("iq1_m", "iq1_m", "iq1_m", 512, 512, 1),
        ("iq2_xxs", "iq2_xxs", "iq2_xxs", 512, 512, 1),
        ("iq4_nl", "iq4_nl", "iq4_nl", 352, 352, 4),
        ("iq3_s", "iq2_xs", "q4_k", 512, 512, 2),
        ("q4_k", "q4_k", "iq4_nl", 512, 352, 2),
        ("iq3_s", "iq3_s", "iq3_s", 512, 512, 24),
        ("iq4_nl", "iq4_nl", "iq4_nl", 352, 352, 24),
    ],
)
def test_gpu_moe_experts_kq(fg: str, fu: str, fd: str, H: int, I: int, R: int):
    torch, F, FQ, _ext = _require_gpu_iq_ext()
    E, topk = 4, 2
    g_raw = _make_valid_blocks(fg, (E, I, H), seed=700 + FQ.KQ_FMT_ID[fg] * 13 + R, scale=0.01)
    u_raw = _make_valid_blocks(fu, (E, I, H), seed=800 + FQ.KQ_FMT_ID[fu] * 17 + R, scale=0.01)
    d_raw = _make_valid_blocks(fd, (E, H, I), seed=900 + FQ.KQ_FMT_ID[fd] * 19 + R, scale=0.01)

    wg = _FakeWeight(fg, (E, I, H), g_raw, name=f"g_{fg}_{fu}_{fd}_{R}")
    wu = _FakeWeight(fu, (E, I, H), u_raw, name=f"u_{fg}_{fu}_{fd}_{R}")
    wd = _FakeWeight(fd, (E, H, I), d_raw, name=f"d_{fg}_{fu}_{fd}_{R}")

    # fixed input, small enough for a fp16 result: an unseeded 0.5 scale put the true output over 65504 (inf) or at the 2.5 % limit in 5 % of the draws
    x = (torch.randn((R, H), generator=torch.Generator().manual_seed(R)) * 0.1).to("cuda", torch.float16).contiguous()
    sel = torch.stack([torch.tensor([r % E, (r + 1) % E]) for r in range(R)]).to("cuda", dtype=torch.int64)
    w = torch.full((R, topk), 0.5, device="cuda", dtype=torch.float16)

    owner = SimpleNamespace()
    assert FQ.can_handle_moe_kq(x, "swiglu", wg, wu, wd)
    y = FQ.moe_experts_kq(owner, x, sel, w, gate=wg, up=wu, down=wd)
    torch.cuda.synchronize()

    g_ref = torch.from_numpy(ggml_dequant.dequant(fg.upper(), g_raw, H)).cuda()
    u_ref = torch.from_numpy(ggml_dequant.dequant(fu.upper(), u_raw, H)).cuda()
    d_ref = torch.from_numpy(ggml_dequant.dequant(fd.upper(), d_raw, I)).cuda()
    ref = torch.zeros((R, H), dtype=torch.float32, device="cuda")
    for r in range(R):
        xr = x[r].float()
        for k_i in range(topk):
            e = int(sel[r, k_i].item())
            gv = F.silu(g_ref[e] @ xr)
            uv = u_ref[e] @ xr
            ref[r] += float(w[r, k_i].item()) * (d_ref[e] @ (gv * uv))

    rel = (y.float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    assert rel < 2.5e-2, f"moe ({fg},{fu},{fd}) R={R}: rel_l2={rel:.5f}"
