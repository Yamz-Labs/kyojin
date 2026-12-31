"""exl3_dec_moe_union: rows that share routed experts in one launch have the bits of each row decoded alone, whatever the row count, the bitrate, the codebook and
the number of rows of an expert; a slot of weight 0 runs nothing."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from kyojin_core import ext as kext  # noqa: E402

E = kext.load_ext() if kext.has_native_ext() else None
if not hasattr(E, "exl3_dec_moe_union"):
    pytest.skip("no trellis decode kernels in this build", allow_module_level=True)

N, TOPK = 12, 4


def stack(H, I, bits, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    sign = lambda *s: ((torch.randint(0, 2, s, device="cuda", generator=g) * 2 - 1) * (0.5 + torch.rand(*s, device="cuda", generator=g))).half()
    parts = []
    for K, M in ((H, I), (H, I), (I, H)):
        w = torch.randint(-32768, 32767, (N, K // 16, M // 16, int(16 * bits)), dtype=torch.int16, device="cuda", generator=g)
        parts += [w, sign(N, K), sign(N, M)]
    return parts, [torch.tensor([p[e].data_ptr() for e in range(N)], device="cuda") for p in parts]


def run(x, sel, w, tabs, I, bits, book):
    R, H = x.shape
    n = R * TOPK
    out = torch.full((R, H), float("nan"), device="cuda")
    act, part = torch.empty(n, I, dtype=torch.half, device="cuda"), torch.full((n, H), float("nan"), device="cuda")
    scratch, counters = torch.empty(n * max(16 * I, 8 * H), device="cuda"), torch.zeros(16384, dtype=torch.int32, device="cuda")
    at = (scratch, counters, I, bits, bits, False, 0.0, book, 0.0, 0.0)
    try:
        E.exl3_dec_moe(x, out, sel, w, *tabs, act, *at) if R == 1 else E.exl3_dec_moe_union(x, out, sel, w, *tabs, act, part, *at)
    except RuntimeError as e:
        if "not in this build" not in str(e):
            raise
        pytest.skip(str(e).splitlines()[0])
    assert not int(counters.abs().sum())
    return out


@pytest.mark.parametrize("H,I", [(2048, 768), (1024, 1792), (4608, 640)])
@pytest.mark.parametrize("book", [0, 1, 2])
@pytest.mark.parametrize("bits", [2.0, 2.5, 3.0, 4.0, 5.0, 6.0])
def test_a_row_has_its_own_bits(bits, book, H, I):
    keep, tabs = stack(H, I, bits, int(bits * 2) + book)
    g = torch.Generator("cuda").manual_seed(5)
    x = torch.randn(40, H, device="cuda", generator=g).half()
    pop = torch.linspace(3, 0, N, device="cuda")                              # the first experts are picked by nearly every row: groups of all sizes
    sel = (pop - torch.log(-torch.log(torch.rand(40, N, device="cuda", generator=g).clamp(1e-6, 1 - 1e-6)))).topk(TOPK, -1).indices.contiguous()
    w = torch.softmax(torch.randn(40, TOPK, device="cuda", generator=g), -1).half()
    w[::3, 1] = 0
    alone = torch.cat([run(x[r:r + 1], sel[r:r + 1], w[r:r + 1], tabs, I, bits, book) for r in range(40)])
    assert torch.isfinite(alone).all() and float(alone.norm())
    for R in (2, 3, 4, 5, 8, 9, 17, 40):
        assert torch.equal(run(x[:R], sel[:R], w[:R], tabs, I, bits, book), alone[:R]), R


def test_every_slot_masked_gives_zero():
    keep, tabs = stack(1024, 768, 3.0, 1)
    x, sel = torch.randn(6, 1024, device="cuda").half(), torch.zeros(6, TOPK, dtype=torch.long, device="cuda")
    assert not run(x, sel, torch.zeros(6, TOPK, dtype=torch.half, device="cuda"), tabs, 768, 3.0, 0).any()
