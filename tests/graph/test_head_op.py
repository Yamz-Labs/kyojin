# SPDX-License-Identifier: MIT
"""graph/logits_op.HeadOp: the one body of the output head (stored weight -> the backend's linear, fp32, vocab cut, softcap; else the port's dense logits)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.logits_op import HeadCall, HeadOp  # noqa: E402


class _Be:
    def __init__(self):
        self.calls = []

    def linear(self, x, *, weight):
        self.calls.append(tuple(x.shape))
        return (x.float() @ weight.float().T).half()


class _Stored(HeadOp):
    OPS = "torch"

    def stored(self, c):
        return c.weight.dtype == torch.float16


@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("mult", [1.0, 0.5])
def test_stored_weight_is_linear_then_fp32_then_cut(softcap, mult):
    g = torch.Generator().manual_seed(0)
    x, w = torch.randn(3, 8, generator=g), torch.randn(12, 8, generator=g).half()
    be = _Be()
    got = _Stored(be).run(HeadCall(x, 10, softcap, w, mult))
    want = (x @ w.float().T).half().float()[:, :10] * mult
    want = softcap * torch.tanh(want / softcap) if softcap else want
    assert got.dtype == torch.float32 and torch.equal(got, want) and be.calls == [(3, 8)]


def test_other_weights_take_the_dense_logits_or_the_reference():
    ref = lambda x, **k: ("ref", k["vocab"])
    c = HeadCall(torch.ones(1, 4), 2, 0.0, torch.ones(3, 4))
    assert _Stored(_Be(), ref).run(c) == ("ref", 2)

    class Dense(_Stored):
        def dense(self, c):
            return c.x @ c.weight[:c.vocab].T
    assert torch.equal(Dense(_Be(), ref).run(c), torch.full((1, 2), 4.0))


def test_quantized_head_on_the_card_equals_its_linear():
    if not torch.cuda.is_available():
        pytest.skip("GPU")
    from types import SimpleNamespace

    import numpy as np
    from kyojin_core.backends import foreign_quant_kernels as FQ
    if not FQ.fq_available():
        pytest.skip("kyojin_ext")
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    N, K = 512, 256
    raw = np.random.default_rng(0).integers(0, 256, (N, K // 32, 34), dtype=np.uint8)
    raw[..., 0], raw[..., 1] = 0, 0x20                                         # fp16 block scale 2**-7
    w = SimpleNamespace(fmt="q8_0", shape=(N, K), ndim=2, nbytes=raw.nbytes, name="head", parts=None, meta=None, view=lambda: raw)
    if not FQ._is_fq_tensor(w):
        pytest.skip("stub weight not taken")
    be = (TorchRocmBackend if getattr(torch.version, "hip", None) else CudaBackend)("cuda")
    for rows in (1, 4, 40):
        x = torch.randn(rows, K, generator=torch.Generator().manual_seed(rows)).cuda()
        want = 30.0 * torch.tanh(FQ.linear(be, x, w).float()[..., :500] / 30.0)
        got = be.lm_head(x, vocab=500, softcap=30.0, weight=w)
        assert got.shape == (rows, 500)
        if rows <= 8 and "decode" in be.DEVICE.head_steps:                    # the head decode kernel: fp16 rows x the stored int8 weight, closer to the
            q = torch.from_numpy(raw.copy()).view(torch.int8)[..., 2:].reshape(N, K).float().cuda() * 2.0 ** -7     # exact product than linear
            torch.testing.assert_close(got, 30.0 * torch.tanh((x @ q.T)[:, :500] / 30.0), atol=2e-2, rtol=0)
        else:
            assert torch.equal(got, want)
