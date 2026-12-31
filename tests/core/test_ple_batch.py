"""TorchRef.ple_ngram_batch (graph.batch.run_batch hook): N sessions x 1 staged row in one call == the per-session ple_ngram loop (output and conv state)"""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_ref as TR  # noqa: E402

HC, D, NH, E = 2, 8, 4, 160          # heads = (ngram_size - 1) * heads_per_ngram = 4; a staged trellis row decodes to 160 values per head


def _weights(g, trellis):
    w = dict(hc=HC, eps=1e-6, ngram_size=3, heads_per_ngram=2, eos_token_id=1, conv_k=3,
             key=torch.randn(HC * D, NH * E, generator=g) * 0.05, value=torch.randn(D, NH * E, generator=g) * 0.05,
             norm_key=torch.randn(HC * D, generator=g) * 0.1, norm_query=torch.zeros(HC * D), norm_conv=torch.randn(HC * D, generator=g) * 0.1,
             conv1d=torch.randn(HC * D, 3, generator=g) * 0.1)
    if trellis:
        w["head_bias"] = torch.randn(NH, E, generator=g) * 0.1
    return w


def _staged(g, trellis):
    """the rows ple_ngram_prepare stages for one decode row: dense float rows, or EXL3 mul1 trellis words (fp16 scale + 2-bit words per head)"""
    if not trellis:
        return torch.randn(NH, E, generator=g)
    words = torch.randint(-32768, 32767, (NH, 1 + E * 2 // 16), generator=g, dtype=torch.int16)
    words[:, 0] = torch.full((NH,), 0.02, dtype=torch.float16).view(torch.int16)
    return words


@pytest.mark.parametrize("trellis", [False, True])
@pytest.mark.parametrize("n", [2, 10])
def test_ple_ngram_batch_equals_the_per_session_loop(trellis, n):
    be, g = TR.TorchRef("cpu"), torch.Generator().manual_seed(7 + n)
    w = _weights(g, trellis)
    loop = [{"conv": torch.randn(6, HC * D, generator=g) if i % 2 else None} for i in range(n)]
    bat = [{"conv": None if st["conv"] is None else st["conv"].clone()} for st in loop]
    for step in range(3):
        x = torch.randn(n, HC, D, generator=g)
        for a, b in zip(loop, bat):
            a["_packed"] = _staged(g, trellis)
            b["_packed"] = a["_packed"].clone()
            a["_packed_ready"] = b["_packed_ready"] = 1
        ref = torch.cat([be.ple_ngram(x[i:i + 1], None, state=loop[i], **w) for i in range(n)])
        got = be.ple_ngram_batch(x, None, states=bat, rows=1, **w)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)           # CPU GEMM rounding follows the row count
        for a, b in zip(loop, bat):
            torch.testing.assert_close(b["conv"], a["conv"], rtol=1e-5, atol=1e-5)
            assert "_packed_ready" not in b


def test_ple_ngram_batch_hands_back_unstaged_or_multi_row_steps():
    be, g = TR.TorchRef("cpu"), torch.Generator().manual_seed(1)
    w = _weights(g, False)
    sts = [{"_packed": _staged(g, False), "_packed_ready": 1}, {"_packed": _staged(g, False)}]     # session 2: rows not staged for this step
    assert be.ple_ngram_batch(torch.randn(2, HC, D), None, states=sts, rows=1, **w) is None
    assert sts[0]["_packed_ready"] == 1                                       # nothing consumed: the per-session loop runs the step
    sts[1]["_packed_ready"] = 1
    assert be.ple_ngram_batch(torch.randn(4, HC, D), None, states=sts, rows=2, **w) is None


@pytest.mark.parametrize("K", [2, 3, 5])
def test_trellis_rows_are_the_same_bits_on_every_op_table(K):
    """float_rows (graph/ple_block): the ring decode == the bit-by-bit reference, torch and mlx"""
    import numpy as np
    from kyojin_core.backends.torch_ref_ple import TorchPleOps
    from kyojin_core.graph import ple_block as PB
    from kyojin_core.ref.exl3 import codebook
    rng, T = np.random.default_rng(K), 3
    rows = rng.integers(-32768, 32767, (T * NH, 1 + E * K // 16), dtype=np.int16)
    rows[:, 0] = (rng.standard_normal(T * NH) * 0.05).astype(np.float16).view(np.int16)
    bias = rng.standard_normal((NH, E)).astype(np.float32)
    bits = np.unpackbits(rows[:, 1:].copy().view(np.uint8), axis=1, bitorder="little")
    i, m = np.arange(E)[:, None], np.arange(16)[None]
    ids = (bits[:, ((i - m // K) % E) * K + m % K].astype(np.int64) << m).sum(-1)
    want = (codebook()[ids].astype(np.float32) * rows[:, :1].copy().view(np.float16).astype(np.float32)).reshape(T, NH, E) + bias
    for dev in ["cpu"] + ["cuda:0"] * torch.cuda.is_available():
        got = PB.float_rows(TorchPleOps(dev), torch.from_numpy(rows).to(dev), T, NH, torch.from_numpy(bias), {})
        assert np.array_equal(got.cpu().numpy(), want.reshape(T, -1)), dev
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_hc_qsa_ple import _OPS
    assert np.array_equal(np.asarray(PB.float_rows(_OPS, mx.array(rows), T, NH, mx.array(bias), {})), want.reshape(T, -1))
