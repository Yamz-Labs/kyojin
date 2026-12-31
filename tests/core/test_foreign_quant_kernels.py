"""Unit tests for Milestone 19 format-driven ForeignQuantMixin + gguf_common raw dense dispatch."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")


class _FakeRawTensor:
    def __init__(self, name: str, fmt: str, shape: tuple[int, ...], raw_bytes: np.ndarray, parts=None, meta=None):
        self.name = name
        self.fmt = fmt
        self.shape = shape
        self._buf = np.ascontiguousarray(raw_bytes, dtype=np.uint8)
        self.parts = parts
        self.meta = meta or {}
        self.nbytes = int(self._buf.nbytes)
        self.loc = None

    def view(self):
        return self._buf


class _FakeExt:
    def __init__(self):
        self.calls = []

    def fq_q8_scratch(self, dev, M, K):
        return torch.zeros((M, (K // 32) * 36), dtype=torch.uint8)

    def fq_quant_q8_1_rows(self, x, qb):
        self.calls.append(("quant", tuple(x.shape), tuple(qb.shape)))

    def fq_gemv_q4_k_q8(self, qb, packed, out):
        self.calls.append(("gemv_q4_k", tuple(packed.shape), tuple(out.shape)))
        out.fill_(1.5)

    def fq_gemv_q6_k_q8(self, qb, packed, out):
        self.calls.append(("gemv_q6_k", tuple(packed.shape), tuple(out.shape)))
        out.fill_(2.5)

    def fq_gemv_q8_0(self, x, packed, out):
        self.calls.append(("gemv_q8_0", tuple(packed.shape), tuple(out.shape)))
        out.fill_(3.0)

    def fq_gemv_nvfp4(self, x, packed, scales, gscale, out):
        self.calls.append(("gemv_nvfp4", tuple(packed.shape), tuple(scales.shape), gscale))
        out.fill_(4.0)

    def fq_dequant_q4_k(self, packed, out):
        self.calls.append(("dequant_q4_k", tuple(packed.shape), tuple(out.shape)))
        out.fill_(0.25)

    def fq_dequant_q8_0(self, packed, out):
        assert packed.shape[0] <= 65535
        self.calls.append(("dequant_q8_0", tuple(packed.shape), tuple(out.shape)))
        out.fill_(0.5)

    def fq_dequant_nvfp4(self, packed, scales, gscale, out):
        assert packed.shape[0] <= 65535
        self.calls.append(("dequant_nvfp4", tuple(packed.shape), tuple(scales.shape), gscale))
        out.fill_(0.5)

    def fq_moe_q4k_grouped_q8(self, h, sel, wts, gp, up, dp, gs, us, ds, partial, out):
        self.calls.append(("moe_q4k", tuple(h.shape), tuple(sel.shape), gs, us, ds))
        out.fill_(7.0)

    def fq_moe_kq_grouped_mixed_q8(self, h, sel, wts, gp, up, dp, gs, us, ds, fug, fd, partial, out):
        self.calls.append(("moe_mixed", tuple(h.shape), fug, fd))
        out.fill_(8.0)


def test_foreign_quant_dense_decode_and_prefill_dispatch(monkeypatch):
    from kyojin_core.backends import foreign_quant_kernels as FQ

    ext = _FakeExt()
    monkeypatch.setattr(FQ, "_ext", lambda: ext)

    class Owner:
        pass

    owner = Owner()

    # Decode (M=2 <= 8): q4_k uses fq_quant_q8_1_rows + fq_gemv_q4_k_q8
    # (On ROCm gfx11 the integer-WMMA K-quant kernel takes 2..16 rows first; not here: no HIP lib on this fake ext)
    monkeypatch.setattr(FQ, "_kqw_lib", lambda: None)
    w_q4k = _FakeRawTensor("w.q4k", "q4_k", (64, 256), np.zeros(64 * 144, dtype=np.uint8))
    y = FQ.linear(owner, torch.ones(2, 256, dtype=torch.float32), w_q4k)
    assert y.shape == (2, 64) and torch.allclose(y, torch.full((2, 64), 1.5))
    assert ("gemv_q4_k", (64, 144), (2, 64)) in ext.calls

    # 9..16 rows: q4_k runs two multi-token q8_1 GEMV launches over the row halves (weights read once per half, no fp16 dequant)
    y_mr = FQ.linear(owner, torch.ones(16, 256, dtype=torch.float16), w_q4k)
    assert y_mr.shape == (16, 64) and ("gemv_q4_k", (64, 144), (8, 64)) in ext.calls
    assert not any(c[0] == "dequant_q4_k" for c in ext.calls)

    # Prefill (M=24 > 16): q4_k uses transient fq_dequant_q4_k + F.linear
    y_pf = FQ.linear(owner, torch.ones(24, 256, dtype=torch.float16), w_q4k)
    assert y_pf.shape == (24, 64) and torch.allclose(y_pf.float(), torch.full((24, 64), 64.0))
    assert ("dequant_q4_k", (64, 144), (64, 256)) in ext.calls

    # Q8_0: 3D packed [N, K/32, 34] for both decode and prefill
    w_q8 = _FakeRawTensor("w.q8", "q8_0", (32, 128), np.zeros(32 * 4 * 34, dtype=np.uint8))
    y_q8d = FQ.linear(owner, torch.ones(1, 128, dtype=torch.float32), w_q8)
    assert torch.allclose(y_q8d, torch.full((1, 32), 3.0))
    assert ("gemv_q8_0", (32, 4, 34), (1, 32)) in ext.calls

    # 9..16 rows: Q8_0 runs ONE multi-token GEMV launch for all rows (weights read once).
    # (On ROCm gfx11 the integer-WMMA kernel takes 2..16 rows first; not here: no HIP lib on this fake ext -> _q8w_lib() is None)
    monkeypatch.setattr(FQ, "_q8w_lib", lambda: None)
    ext.calls.clear()
    y_q8m = FQ.linear(owner, torch.ones(12, 128, dtype=torch.float16), w_q8)
    assert torch.allclose(y_q8m.float(), torch.full((12, 32), 3.0))
    assert ext.calls == [("gemv_q8_0", (32, 4, 34), (12, 32))]

    # Large prefill (M=24 > 16): dequant + F.linear
    y_q8_big = FQ.linear(owner, torch.ones(24, 128, dtype=torch.float16), w_q8)
    assert y_q8_big.shape == (24, 32) and torch.allclose(y_q8_big.float(), torch.full((24, 32), 64.0))
    assert ("dequant_q8_0", (32, 4, 34), (32, 128)) in ext.calls

    # NVFP4 composite parts: packed [N, K/2], scales [N, K/16], global_scale (decode + M=20 prefill)
    w_fp4 = _FakeRawTensor(
        "w.fp4", "nvfp4", (32, 128), np.zeros(1, dtype=np.uint8),
        parts={
            "weight": _FakeRawTensor("p", "u8", (32, 64), np.zeros(32 * 64, dtype=np.uint8)),
            "scale": _FakeRawTensor("s", "u8", (32, 8), np.zeros(32 * 8, dtype=np.uint8)),
            "weight_scale_2": _FakeRawTensor("gs", "f32", (1,), np.array([0.5], dtype=np.float32).view(np.uint8)),
        },
    )
    y_fp4 = FQ.linear(owner, torch.ones(1, 128, dtype=torch.float32), w_fp4)
    assert torch.allclose(y_fp4, torch.full((1, 32), 4.0))
    assert ("gemv_nvfp4", (32, 64), (32, 8), 0.5) in ext.calls
    # 9..16 rows: NVFP4 stays on the multi-row GEMV (weights read once for all rows), never an fp16 dequant
    ext.calls.clear()
    y_fp4_mid = FQ.linear(owner, torch.ones(12, 128, dtype=torch.float16), w_fp4)
    assert y_fp4_mid.shape == (12, 32) and torch.allclose(y_fp4_mid.float(), torch.full((12, 32), 4.0))
    assert ext.calls == [("gemv_nvfp4", (32, 64), (32, 8), 0.5)]
    ext.calls.clear()
    y_fp4_big = FQ.linear(owner, torch.ones(20, 128, dtype=torch.float16), w_fp4)
    assert y_fp4_big.shape == (20, 32) and ("dequant_nvfp4", (32, 64), (32, 8), 0.5) in ext.calls
    # Shape guard: iq2_xxs requires K % 256 == 0 (K > 8192 supported since ced8e278b)
    assert FQ._shape_ok("iq2_xxs", 64, 8192) is True
    assert FQ._shape_ok("iq2_xxs", 64, 8448) is True
    assert FQ._shape_ok("iq2_xxs", 64, 8400) is False


def test_foreign_quant_grouped_moe_uniform_and_mixed(monkeypatch):
    from kyojin_core.backends import foreign_quant_kernels as FQ

    ext = _FakeExt()
    monkeypatch.setattr(FQ, "_ext", lambda: ext)

    class Owner:
        pass

    owner = Owner()
    E, I, H = 4, 256, 256
    g = _FakeRawTensor("g", "q4_k", (E, I, H), np.zeros(E * I * 144, dtype=np.uint8))
    u = _FakeRawTensor("u", "q4_k", (E, I, H), np.zeros(E * I * 144, dtype=np.uint8))
    d4 = _FakeRawTensor("d4", "q4_k", (E, H, I), np.zeros(E * H * 144, dtype=np.uint8))
    d6 = _FakeRawTensor("d6", "q6_k", (E, H, I), np.zeros(E * H * 210, dtype=np.uint8))
    x = torch.ones(2, H, dtype=torch.float32)
    sel = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    w = torch.full((2, 2), 0.5, dtype=torch.float32)

    y4 = FQ.moe_experts_kq(owner, x, sel, w, gate=g, up=u, down=d4)
    assert y4.shape == (2, H) and torch.allclose(y4, torch.full((2, H), 7.0))
    assert ("moe_q4k", (2, H), (2, 2), 144, 144, 144) in ext.calls

    y_mix = FQ.moe_experts_kq(owner, x, sel, w, gate=g, up=u, down=d6)
    assert y_mix.shape == (2, H) and torch.allclose(y_mix, torch.full((2, H), 8.0))
    assert ("moe_mixed", (2, H), 0, 2) in ext.calls


def test_gguf_common_weights_keeps_only_pure_linear_weights_raw():
    from kyojin_core.backends import torch_weights_backend as gguf_common

    class FakeWS:
        def __init__(self):
            self.items = {
                "blk.0.attn_q.weight": _FakeRawTensor("blk.0.attn_q.weight", "q4_k", (64, 256), np.zeros(64 * 144, dtype=np.uint8)),
                "blk.0.attn_res_query.weight": _FakeRawTensor("blk.0.attn_res_query.weight", "f32", (1, 256), np.zeros(256 * 4, dtype=np.uint8)),
                "blk.0.attn_k_proj_small.weight": _FakeRawTensor("blk.0.attn_k_proj_small.weight", "q4_k", (64, 128), np.zeros(64 * 72, dtype=np.uint8)),
            }

        def __contains__(self, k):
            return k in self.items

        def get(self, k):
            return self.items[k]

    ws = FakeWS()
    W = gguf_common.weights(
        ws, "cpu",
        linear_names={"blk.0.attn_q.weight", "blk.0.attn_k_proj_small.weight"},
        raw_dense_fmts=("q4_k", "q8_0"),
    )
    # K=256 aligned linear weight stays raw for ForeignQuantMixin
    assert W("blk.0.attn_q.weight") is ws.items["blk.0.attn_q.weight"]
    # Non-linear weight is dequantized to torch tensor
    assert torch.is_tensor(W("blk.0.attn_res_query.weight"))
    # Unaligned K=128 q4_k linear weight is NOT kept raw (fails K % 256 == 0)
    assert torch.is_tensor(W("blk.0.attn_k_proj_small.weight"))


def test_cuda_backend_falls_back_to_ref_without_block_unsupported():
    from kyojin_core.backends.cuda.backend import CudaBackend

    be = CudaBackend("cpu")
    x = torch.ones(2, 8, dtype=torch.float32)
    w = torch.ones(4, 8, dtype=torch.float32)
    # Dense torch tensor falls back cleanly to self.ref (no BlockUnsupported)
    y = be.linear(x, weight=w)
    assert y.shape == (2, 4) and torch.allclose(y, torch.full((2, 4), 8.0))
    # CPU non-CUDA raw tensor falls back cleanly to self.ref or raises only ref error, never BlockUnsupported
    lg = be.lm_head(x, vocab=4, softcap=0.0, weight=w)
    assert lg.shape == (2, 4)
