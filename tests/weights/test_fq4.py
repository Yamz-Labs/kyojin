"""fractional_q4 packed INT4 (QAT) unpack: formula / nibble order / group layout and the drafter-directory materialization."""
import pytest
pytest.importorskip("torch")
import torch

from functools import partial  # noqa: E402

from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.weights import pack_ops as P  # noqa: E402

fq4_materialize_fq4, fq4_unpack_fq4 = partial(P.fq4_materialize, get_ops("torch")), partial(P.fq4_unpack, get_ops("torch"))

GROUP = 256


def materialize_fq4(raw):
    return fq4_materialize_fq4(raw, group=GROUP)


def unpack_fq4(packed, scale, offset):
    return fq4_unpack_fq4(packed, scale, offset, group=GROUP)


def _pack(w, group=256):
    """encode a float [N, K] weight as fractional_q4: w ~ (q + offset) * scale, q integer 0..15 (the model-card dequant formula)."""
    N, K = w.shape
    g = K // group
    wb = w.float().view(N, g, group)
    lo, hi = wb.amin(-1, keepdim=True), wb.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15.0).clamp_min(1e-8).half()                                   # fp16 scale
    offset = (lo / scale.float()).half()                                               # fractional zero point: w = (q + offset) * scale, q = 0 at lo (fp16)
    q = torch.round(wb / scale.float() - offset.float()).clamp(0, 15).to(torch.uint8).view(N, K)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).to(torch.uint8)                           # low nibble = even column
    return packed, scale.squeeze(-1), offset.squeeze(-1)


def test_unpack_fq4_matches_the_quantization_formula():
    torch.manual_seed(0)
    N, K = 4, 512
    w = torch.randn(N, K)
    packed, scale, offset = _pack(w)
    assert packed.shape == (N, K // 2) and scale.shape == (N, K // 256) and offset.shape == (N, K // 256)
    got = unpack_fq4(packed, scale, offset)
    p = packed.int()
    q = torch.stack([p & 0x0F, p >> 4], -1).reshape(N, K).float()
    ref = ((q.view(N, K // 256, 256) + offset.float()[..., None]) * scale.float()[..., None]).reshape(N, K)
    assert torch.equal(got, ref)
    assert (got - w).abs().max() < (scale.float() * 0.51).max()


def test_materialize_fq4_replaces_packed_triples_and_keeps_bf16():
    torch.manual_seed(1)
    N, K = 2, 256
    w = torch.randn(N, K)
    packed, scale, offset = _pack(w, group=256)
    raw = {"fc.weight_packed": packed, "fc.weight_scale": scale, "fc.weight_offset": offset,
           "norm.weight": torch.ones(8, dtype=torch.bfloat16)}
    out = materialize_fq4(raw)
    assert set(out) == {"fc.weight", "norm.weight"}
    assert out["fc.weight"].dtype == torch.bfloat16 and out["fc.weight"].shape == (N, K)
    assert torch.allclose(out["fc.weight"].float(), unpack_fq4(packed, scale, offset).to(torch.bfloat16).float())


def test_fq4_blocks_are_q4_k_super_blocks_of_the_same_values():
    """the packed form a drafter is served in: exact up to the fp16 rounding of offset * scale"""
    from kyojin_core.weights.ggml_dequant import dequant
    torch.manual_seed(2)
    N, K = 6, 1024
    packed, scale, offset = _pack(torch.randn(N, K) * 0.02)
    raw = {"fc.weight_packed": packed, "fc.weight_scale": scale, "fc.weight_offset": offset, "norm.weight": torch.ones(8)}
    out = P.fq4_blocks(get_ops("torch"), raw)
    assert set(out) == {"fc.weight", "norm.weight"}
    w = out["fc.weight"]
    assert w.fmt == "q4_k" and w.shape == (N, K) and w.nbytes == N * K // 256 * 144
    got = torch.from_numpy(dequant("Q4_K", w.view(), K))
    ref = unpack_fq4(packed, scale, offset)
    step = scale.float().repeat_interleave(256, 1)
    assert ((got - ref).abs() <= 16 * step * 2 ** -11).all()              # below the error of the dense bf16 form
    from kyojin_core.backends.w4_gemm import one_scale_rows
    assert one_scale_rows(torch.from_numpy(w.view().copy()), K) is not None   # read by the one-scale kernels


def test_drafter_weights_stay_packed_where_served():
    from kyojin_core.spec.heads.block_drafter import _packed, materialize_draft_weights
    packed, scale, offset = _pack(torch.randn(2, 256))
    raw = {"model.fc.weight_packed": packed, "model.fc.weight_scale": scale, "model.fc.weight_offset": offset}
    assert _packed(materialize_draft_weights(raw, get_ops("torch"), True)["fc.weight"])
    dense = materialize_draft_weights(raw, get_ops("torch"), False)["fc.weight"]
    assert not _packed(dense) and dense.dtype == torch.bfloat16
