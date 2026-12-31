# SPDX-License-Identifier: MIT
"""The step rows of several latent stores in ONE attention launch (backends/kpool_triton.mla_decode_rows) equal every store's own launch bit for bit:
full, windowed (static and sliding) and block-selected keys, 16-bit and q8 stores."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from kyojin_core.backends import kpool_triton as KT  # noqa: E402

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)
                                     and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx11")), reason="needs the gfx11 kernel")

H, DA, DR, CAP, D = 16, 512, 64, 3000, 576


def stores(N, q8, dtype=torch.float16, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    ks, ss = [], []
    for _ in range(N):
        k = torch.randn((CAP, D), device="cuda", generator=g) * 0.5
        if q8:
            ks.append((k * 40).clamp(-127, 127).to(torch.int8))
            ss.append((torch.rand((CAP, DA // 64 + 1), device="cuda", generator=g) * 0.02 + 0.01).to(torch.float16))
        else:
            ks.append(k.to(dtype))
            ss.append(None)
    return ks, ss


def queries(T, dtype=torch.float16, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn((T, H, D), device="cuda", generator=g) * 0.4).to(dtype)


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("N,M", [(4, 4), (8, 1), (3, 5)])
def test_full(q8, N, M):
    ks, ss = stores(N, q8)
    q = queries(N * M)
    pos = torch.tensor([200 + 311 * s + t for s in range(N) for t in range(M)], device="cuda")
    sinks = torch.linspace(-1, 1, H, device="cuda")
    one = torch.cat([KT.mla_full_decode(q[s * M:(s + 1) * M], ks[s], pos[s * M:(s + 1) * M], 0.0625, sinks, DA, ks=ss[s]) for s in range(N)])
    got = KT.mla_decode_rows(q, ks, ss, [None] * N, pos, 0.0625, sinks, DA, rows_each=M)
    assert got is not None and torch.equal(got, one)


@pytest.mark.parametrize("sliding", [False, True])
def test_window(sliding):
    N, M, W = 4, 4, 512
    ks, _ = stores(N, False, seed=3)
    q = queries(N * M, seed=4)
    pos = torch.tensor([900 + 217 * s + t for s in range(N) for t in range(M)], device="cuda")
    bases = [torch.tensor([37 * s], dtype=torch.int32, device="cuda") for s in range(N)] if sliding else [None] * N
    local = [pos[s * M:(s + 1) * M] - (bases[s] if sliding else 0) for s in range(N)]
    one = torch.cat([KT.mla_window_decode(q[s * M:(s + 1) * M], ks[s], local[s], W, 0.0625, None, DA) for s in range(N)])
    got = KT.mla_decode_rows(q, ks, [None] * N, bases, pos, 0.0625, None, DA, window=W, rows_each=M)
    assert got is not None and torch.equal(got, one)


@pytest.mark.parametrize("q8", [False, True])
@pytest.mark.parametrize("N,M", [(4, 4), (8, 1)])
def test_selected_blocks(q8, N, M):
    kpool, ntop = 4, 100
    ks, ss = stores(N, q8, seed=5)
    q = queries(N * M, seed=6)
    pos = torch.tensor([1500 + 101 * s + t for s in range(N) for t in range(M)], device="cuda")
    g = torch.Generator().manual_seed(7)
    top = torch.stack([torch.randperm(int(p) // kpool, generator=g)[:ntop] for p in pos.cpu()]).cuda()
    valid = torch.rand((N * M, ntop), generator=g).cuda() > 0.05
    sinks = torch.linspace(-1, 1, H, device="cuda")
    cut = lambda x, s: x[s * M:(s + 1) * M]
    one = torch.cat([KT.mla_sparse_decode(cut(q, s), ks[s], cut(top, s), cut(valid, s), cut(pos, s), kpool, True, 0.0625, sinks, DA, ks=ss[s])
                     for s in range(N)])
    got = KT.mla_decode_rows(q, ks, ss, [None] * N, pos, 0.0625, sinks, DA, sel=(top, valid, kpool, True), rows_each=M)
    assert got is not None and torch.equal(got, one)
