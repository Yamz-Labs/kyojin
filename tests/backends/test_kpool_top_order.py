"""kpool_pf.top_order: the k-pool prefill selection (graph/kpool_block.buffered prefill rows) takes the n_top best groups without sorting all P columns.
It must return exactly torch.sort(-sc, dim=1, stable=True).indices[:, :n_top] (same ids, same order: the order feeds PoolRows / the gathered
attention), whatever the ties: within the kept set, at the n_top-th value, and on -inf rows (a row that sees fewer groups than n_top)."""
import math

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import kpool_pf as KP  # noqa: E402


def ref(sc, n_top):
    return torch.sort(-sc, dim=1, stable=True).indices[:, :n_top]


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("levels", [0, 7, 64])                          # 0 = continuous scores, else few distinct values (many ties)
def test_equals_the_stable_sort(seed, levels):
    g = torch.Generator().manual_seed(seed)
    T, P, n_top = 64, 2048, 127
    sc = torch.randn(T, P, generator=g)
    if levels:
        sc = torch.round(sc * levels / 3) / levels
    sc[:, -64:] = -math.inf                                            # groups past the rows' positions
    assert torch.equal(KP.top_order(sc, n_top), ref(sc, n_top))


@pytest.mark.parametrize("N", [4096, 8192, 16384, 32768, 65536, 131072])
@pytest.mark.parametrize("ties", [False, True])
def test_context_lengths_4k_to_128k(N, ties):
    """the prefill chunk at context end N (k-pool 4, top 2048 + tail: n_top 511, P = N / 4 groups); causal -inf past each row's position;
    ties = scores rounded to a coarse grid (hundreds of equal values, also at the n_top-th one)"""
    k, n_top, T = 4, 511, 16
    g = torch.Generator().manual_seed(N)
    P = N // k
    sc = torch.randn(T, P, generator=g)
    if ties:
        sc = torch.round(sc * 4) / 4
    pos = torch.arange(N - T, N)
    gend = torch.arange(P) * k + (k - 1)
    sc = torch.where(gend[None] < pos[:, None], sc, torch.full_like(sc, -math.inf))
    out = KP.top_order(sc, n_top)
    want = ref(sc, n_top)
    assert torch.equal(out, want)
    assert all(set(a.tolist()) == set(b.tolist()) for a, b in zip(out, want))   # the selected set (implied by the order, stated for the record)


def test_tie_at_the_threshold_and_inside_the_set():
    sc = torch.zeros(3, 1024)
    sc[0, 10:200] = 5.0                                                # 190 ties inside the kept set, the rest ties at 0 = AT the threshold
    sc[1, ::3] = 1.0                                                   # 342 ties > n_top: the set itself is a tie
    sc[2] = torch.arange(1024, dtype=torch.float32).flip(0) % 17       # periodic ties
    for n_top in (50, 63):                                             # 5 n_top < P: the topk path
        assert torch.equal(KP.top_order(sc, n_top), ref(sc, n_top))


def test_rows_seeing_fewer_groups_than_n_top():
    T, P, n_top = 8, 4096, 255
    sc = torch.randn(T, P)
    sc[:, 200:] = -math.inf                                            # every row sees 200 < n_top groups
    sc[0] = torch.randn(P)                                             # one full row
    assert torch.equal(KP.top_order(sc, n_top), ref(sc, n_top))


def test_small_p_and_empty():
    sc = torch.randn(4, 100)
    assert torch.equal(KP.top_order(sc, 50), ref(sc, 50))               # 5 n_top >= P: the full sort
    assert torch.equal(KP.top_order(sc, 200), ref(sc, 200))             # n_top > P
    assert KP.top_order(sc, 0).shape == (4, 0)
    assert KP.top_order(torch.zeros(4, 0), 10).shape == (4, 0)


def _sorted_widths(monkeypatch, sc, n_top):
    widths = []
    real = torch.sort

    def spy(x, *a, **k):
        widths.append(int(x.shape[-1]))
        return real(x, *a, **k)
    monkeypatch.setattr(torch, "sort", spy)
    out = KP.top_order(sc, n_top)
    monkeypatch.setattr(torch, "sort", real)
    assert torch.equal(out, ref(sc, n_top))
    return widths


def test_long_context_does_not_sort_every_column(monkeypatch):
    """distinct scores at P 8192: only the kept columns are ever sorted (the point of the helper)"""
    widths = _sorted_widths(monkeypatch, torch.randn(32, 8192), 511)
    assert widths and max(widths) <= 512


@pytest.mark.parametrize("P", [3072, 5120, 7168])
def test_mid_context_chunks_do_not_sort_every_column(monkeypatch, P):
    """the 12K..32K prefill chunks (k-pool 4, n_top 511: P 3072..8192) past the measured sort / topk crossover take topk too; the full
    stable sort of P > 4096 columns leaves torch's in-block path (gfx1151 T 4096: 10.1 ms at P 5120 vs 4.2 for topk)"""
    widths = _sorted_widths(monkeypatch, torch.randn(16, P), 511)
    assert widths and max(widths) <= 512


def test_tie_below_the_cut_is_not_ambiguous(monkeypatch):
    """the (n_top + 1)-th value tied with the (n_top + 2)-th (not with the n_top-th): the kept set is unique -> the topk path, exact"""
    T, P, n_top = 4, 4096, 255
    sc = torch.randn(T, P).abs() + 10.0                                # distinct and >= 10
    sc[:, :n_top] += 100.0                                             # the n_top best: columns 0 .. n_top - 1
    sc[:, n_top:n_top + 40] = 5.0                                      # the next 40 tie (ranks n_top + 1 .. n_top + 40)
    sc[:, n_top + 40:] = torch.rand(T, P - n_top - 40) * 4.0           # the rest strictly below 5
    widths = _sorted_widths(monkeypatch, sc, n_top)
    assert max(widths) <= n_top + 1                                    # no fallback to the full sort


def test_tie_across_the_cut_needs_no_full_sort(monkeypatch):
    """the n_top-th value tied with the (n_top + 1)-th: the lower ids decide, from the unique (score, id) images: same ids and order, no full sort"""
    T, P, n_top = 2, 4096, 255
    sc = torch.rand(T, P)
    sc[:, 100:100 + n_top - 10] = 50.0 + torch.arange(n_top - 10, dtype=torch.float32)
    sc[:, 3000:3020] = 7.0                                             # 20 columns tie at the cut: 10 are kept, by lower id
    assert P not in _sorted_widths(monkeypatch, sc, n_top)


def test_row_blocks_change_nothing(monkeypatch):
    """the bounded row blocks of a long context give the ids of one pass"""
    sc = torch.round(torch.randn(70, 4096) * 8) / 8
    monkeypatch.setattr(KP, "SORT_ELEMS", 16 * 4096)
    assert torch.equal(KP.top_order(sc, 255), ref(sc, 255))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
@pytest.mark.parametrize("N", [12288, 16384, 24576, 32768, 131072])
@pytest.mark.parametrize("ties", [False, True])
def test_gpu_equals_the_stable_sort(N, ties):
    """on the device, at the prefill chunk shapes (k-pool 4, n_top 511, T 256 rows ending at N): same ids and order as the stable sort"""
    k, n_top, T = 4, 511, 256
    g = torch.Generator(device="cuda").manual_seed(N)
    P = N // k
    sc = torch.randn(T, P, device="cuda", generator=g)
    if ties:
        sc = torch.round(sc * 4) / 4
    pos = torch.arange(N - T, N, device="cuda")
    gend = torch.arange(P, device="cuda") * k + (k - 1)
    sc = torch.where(gend[None] < pos[:, None], sc, torch.full_like(sc, -math.inf))
    assert torch.equal(KP.top_order(sc, n_top), ref(sc, n_top))
