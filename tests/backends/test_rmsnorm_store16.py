"""rmsnorm on a 16-bit stream with an fp32 weight: the graph executor casts the (promoted fp32) norm back to fp16; the fused kernel now stores
fp16 itself (keyword out16) instead of an fp32 temporary + a copy pass. Bitwise: the same fp32 values rounded once (RNE) either way."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
from kyojin_core.backends import fuse_triton as FT  # noqa: E402
from kyojin_core.backends.torch_fuse import TorchFuse  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402


def _x(T, n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(T, n, device="cuda", generator=g) * 3).half(), torch.randn(n, device="cuda", generator=g)


@pytest.mark.parametrize("T", [1, 7, 4096])
@pytest.mark.parametrize("n", [3072, 1000])
def test_kernel_store16_is_the_cast_of_the_fp32_norm(T, n):
    x, w = _x(T, n, T + n)
    ref = FT.rmsnorm(x, 1e-6, w)
    assert ref.dtype == torch.float32
    out = FT.rmsnorm(x, 1e-6, w, out_dtype=torch.float16)
    assert out.dtype == torch.float16 and torch.equal(out, ref.half())


def test_split_and_head_weight_store16():
    x, w = _x(64, 512, 3)
    assert torch.equal(FT.rmsnorm(x, 1e-6, w[:384], split=384, out_dtype=torch.float16), FT.rmsnorm(x, 1e-6, w[:384], split=384).half())
    assert torch.equal(FT.rmsnorm(x, 1e-6, w[:128], out_dtype=torch.float16), FT.rmsnorm(x, 1e-6, w[:128]).half())


@pytest.mark.parametrize("wscale", [1e-5, 3e-8, 4e4])
def test_store16_subnormal_and_overflow_range(wscale):
    """outputs in the fp16 subnormal range (and 0), and past 65504 (inf): still bitwise torch's .half()"""
    x, w = _x(512, 3072, 5)
    w = w * wscale
    ref = FT.rmsnorm(x, 1e-6, w).half()
    assert torch.equal(FT.rmsnorm(x, 1e-6, w, out_dtype=torch.float16), ref)


def test_exact_ties_round_to_even():
    """fp32 values exactly halfway between two fp16 neighbours (x = 1 per row so y = w): ties go to the even significand like torch"""
    k = torch.arange(1, 2049, device="cuda", dtype=torch.float32)
    w = 1.0 + (2 * k - 1) * 2.0 ** -11                                   # halfway between 1 + (k - 1) * 2^-10 and 1 + k * 2^-10 (exact in fp32)
    w = torch.cat([w, -w * 0.25, (2 * k - 1) * 2.0 ** -25])              # negative, and ties on the 2^-24 subnormal grid
    x = torch.ones(3, w.numel(), device="cuda", dtype=torch.float16)
    ref = FT.rmsnorm(x, 0.0, w).half()
    assert torch.equal(FT.rmsnorm(x, 0.0, w, out_dtype=torch.float16), ref)


class Be(TorchFuse, TorchRef):
    pass


def _run(be, x, w, out16_ok):
    g = Graph("rms16", {}, ("x",), ("h",), [Node("n0", "rmsnorm", ("x",), ("h",), {"eps": 1e-6}, {"weight": "nw"})])
    ex = Executor(g, be, lambda name: w if name == "nw" else None)
    if out16_ok is None:
        ex._rms_out16()                                                # probe the real method before the spy wraps it
    else:
        ex._rms16 = out16_ok
    seen = {}
    orig = be.rmsnorm
    be.rmsnorm = lambda *a, **k: (seen.update(k), orig(*a, **k))[1]
    try:
        return ex.run(x=x)["h"], seen.get("out16", False)
    finally:
        del be.rmsnorm


def test_executor_16bit_stream_equals_the_cast_path():
    be = Be("cuda")
    x, w = _x(4096, 3072, 11)
    new, used = _run(be, x, w, None)                                  # signature probe: TorchFuse.rmsnorm takes out16
    old, used_old = _run(be, x, w, False)                             # the previous path: fp32 norm + executor cast
    assert used and not used_old
    assert new.dtype == old.dtype == torch.float16 and torch.equal(new, old)
    h32, used32 = _run(be, x.float(), w, None)                        # fp32 stream: untouched
    assert not used32 and h32.dtype == torch.float32
