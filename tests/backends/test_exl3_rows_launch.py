# SPDX-License-Identifier: MIT
"""backends/exl3_rows: 1..8 decode rows on trellis weights in one launch, against the fp64 product with the weights the trellis GEMM decodes."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_rows as E  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="needs a CUDA card")


def test_the_split_fills_the_card_once():
    assert [E.split(c, 82, 4096) for c in (82, 40, 32, 16)] == [1, 2, 5, 5]
    assert E.split(1187, 82, 2048, 1) == E.split(1187, 82, 2048, 2)
    for k in (128, 2048, 14336):
        assert all(8 * (2048 + (k // 16 / s + 16) * 64) <= E.SHARED for s in [E.split(40, 82, k, 8)] if s)


def _weight(k, n, bits, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    sign = lambda m: (torch.randint(0, 2, (m,), device="cuda", generator=g) * 2 - 1) * (0.5 + torch.rand(m, device="cuda", generator=g))
    return torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits), dtype=torch.int16, device="cuda", generator=g), sign(k).half(), sign(n).half()


def _gemm(x, w, book):
    from kyojin_core.ext import load_ext
    y = torch.empty(x.shape[0], w[0].shape[1] * 16, device="cuda")
    load_ext().exl3_gemm(x, w[0], y, w[1], torch.empty_like(x), w[2], 0, book == "mcg", book == "mul1", 0)
    return y


def _dense(w, k, book):
    return torch.cat([_gemm(r, w, book) for r in torch.eye(k, device="cuda").half().split(64)]).double()          # [k, n]


@gpu
@pytest.mark.parametrize("book", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("bits", E.BITS)
def test_every_bitrate_and_row_count_is_the_product(bits, book):
    k, ns = 1280, (1024, 128, 384)
    ws = [_weight(k, n, bits, i) for i, n in enumerate(ns)]
    assert all(E.takes(*w, bits, k) for w in ws)
    dense = [_dense(w, k, book) for w in ws]
    x = torch.randn(8, k, device="cuda", generator=torch.Generator("cuda").manual_seed(9)).half()
    for T in range(1, 9):
        outs = [torch.empty(T, n, dtype=dt, device="cuda") for n, dt in zip(ns, (torch.float16, torch.float32, torch.float16))]
        E.launch(x[:T], ws, outs, bits, book)
        for y, w, d in zip(outs, ws, dense):
            exact = x[:T].double() @ d
            err, ref = (float((v.double() - exact).norm() / exact.norm()) for v in (y, _gemm(x[:T], w, book)))
            assert err <= max(1.5 * ref, 3e-3), (T, err, ref)


@gpu
@pytest.mark.parametrize("book", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("bits", E.BITS)
def test_the_parts_of_k_are_the_product(bits, book):
    k, ns = 1280, (1024, 128, 384)                                             # 384: a block with half its columns
    ws = [_weight(k, n, bits, i) for i, n in enumerate(ns)]
    dense = [_dense(w, k, book) for w in ws]
    x = torch.randn(16, k, device="cuda", generator=torch.Generator("cuda").manual_seed(9)).half()

    def run(rows, dts=(torch.float16, torch.float32, torch.float16)):
        outs = [torch.empty(len(rows), n, dtype=dt, device="cuda") for n, dt in zip(ns, dts)]
        E.dense(rows, ws, outs, bits, book)
        return outs
    whole = run(x)
    for y, d in zip(whole, dense):
        exact = x.double() @ d
        assert float(((y.double() - exact).norm(dim=1) / exact.norm(dim=1)).max()) < 1.5e-3
    for lo, hi in ((0, 1), (3, 5), (4, 11), (0, 16)):                          # a row has the same bits alone and with others
        assert all(torch.equal(a, b[lo:hi]) for a, b in zip(run(x[lo:hi]), whole))
    x[:, 5] = 20000.0
    assert all(bool(torch.isfinite(y).all()) for y in run(x))


@gpu
@pytest.mark.parametrize("k, ns, bits", [(2048, (151936,), 6), (2048, (151936,), 4), (5120, (17408,), 6), (2048, (4096, 512, 512), 3), (1280, (1024, 128, 384), 8)])
def test_the_parts_write_only_their_outputs(k, ns, bits, monkeypatch):
    """every buffer in one arena, 4 KB of pattern between them: the weights, the rows and the gaps keep their bytes at every row count"""
    blocks, gap = sum(-(-n // 256) for n in ns), 4096
    S = E.dense_parts(blocks, k, E._units(torch.device("cuda")), bits)
    sizes = [("x", 16 * k * 2), ("had", len(ns) * 16 * k * 2), ("part", S * blocks * 16 * 256 * 4)]
    for i, n in enumerate(ns):
        sizes += [(f"w{i}", k * n * bits // 8), (f"su{i}", k * 2), (f"sv{i}", n * 2), (f"y{i}", 16 * n * 4)]
    at, end = {}, gap
    for name, size in sizes:
        at[name] = (end, size)
        end += -(-size // 256) * 256 + gap
    arena = torch.randint(0, 255, (end,), dtype=torch.uint8, device="cuda", generator=torch.Generator("cuda").manual_seed(1))
    part = lambda name, dt: arena[at[name][0]:at[name][0] + at[name][1]].view(dt)
    for name in ("x", *(f"{v}{i}" for v in ("su", "sv") for i in range(len(ns)))):
        part(name, torch.float16).normal_()
    ws = [(part(f"w{i}", torch.int16).view(k // 16, n // 16, 16 * bits), part(f"su{i}", torch.float16), part(f"sv{i}", torch.float16)) for i, n in enumerate(ns)]
    monkeypatch.setattr(E, "dense_reserve", lambda *a: (part("had", torch.float16), part("part", torch.float32)))
    kept = arena.clone()
    for T in (1, 2, 7, 16):
        outs = [part(f"y{i}", torch.float32)[:T * n].view(T, n) for i, n in enumerate(ns)]
        E.dense(part("x", torch.float16).view(16, k)[:T], ws, outs, bits, "mul1")
        used = {"had": len(ns) * T * k * 2, "part": S * blocks * T * 256 * 4, **{f"y{i}": T * n * 4 for i, n in enumerate(ns)}}
        for name, size in used.items():
            lo = at[name][0]
            arena[lo:lo + size] = kept[lo:lo + size]
        assert torch.equal(arena, kept), T


def test_the_parts_leave_no_unit_idle():
    shapes = (136, 5120), (68, 5120), (32, 5120), (32, 2048), (96, 4096), (20, 17408), (16, 8192), (8, 8192), (1, 128)
    assert [[E.dense_parts(b, k, 82, bits) for b, k in shapes] for bits in (3, 4)] == [[3, 6, 5, 5, 4, 8, 5, 10, 1], [4, 2, 5, 5, 3, 8, 5, 10, 1]]


def test_the_launch_of_a_shape():
    how = lambda k, n, bits, siblings=1, fed=False: [E.kernel(t, k, n, bits, "mul1", siblings, fed) for t in (1, 2, 8, 16, 17)]
    assert how(5120, 34816, 4, 2) == ["", "parts", "", "", ""] and how(4096, 24576, 4, 2)[1:4] == ["parts"] * 3 and how(5120, 8192, 3, 3) == ["parts"] * 4 + [""]
    assert how(2048, 1024, 4, 2) == ["rows", "rows", "rows", "parts", ""] and how(4096, 2048, 3) == ["rows", "rows", "rows", "parts", ""]
    assert how(17408, 5120, 4) == ["", "", "", "parts", ""] and E.few_from(17408, 5120, 4, "mul1") == 2 and how(2048, 8192, 4) == [""] * 5 and E.few_from(2048, 8192, 3, "mul1") == 1
    assert [t in E.few_rows(5120, 17408, 4, "mcg") for t in (1, 2, 16, 17, 24, 25, 32)] == [False, True, True, False, False, True, True] and 17 in E.few_rows(2048, 2048, 6, "mul1")
    assert how(5120, 17408, 4) == ["", "parts", "", "", ""] and how(5120, 17408, 6) == ["parts", "parts", "", "", ""] and min(E.few_rows(5120, 17408, 4, "mul1")) == 25 and how(2048, 8192, 6)[:2] == ["parts"] * 2
    assert how(2048, 151936, 6) == ["parts", "parts", "parts", "", ""] and sorted(E.few_rows(2048, 151936, 6, "mul1")) == list(range(9, 33))                    # output heads
    assert how(2048, 151936, 4) == [""] * 5 and sorted(E.few_rows(2048, 151936, 4, "mul1")) == list(range(1, 33))
    assert how(17408, 5120, 6) == ["parts", "parts", "parts", "parts", ""] and how(17408, 5120, 6, fed=True) == [""] * 5


@gpu
def test_a_repeated_launch_gives_the_same_bits_and_leaves_the_counters_clean():
    w, x = _weight(4096, 2048, 3, 0), torch.randn(2, 4096, device="cuda").half()
    ys = [torch.empty(2, 2048, dtype=torch.float16, device="cuda") for _ in range(20)]
    for y in ys:
        E.launch(x, [w], [y], 3, "3inst")
    assert all(torch.equal(y, ys[0]) for y in ys) and not int(E.reserve(x.device, 16)[1].abs().sum())


@gpu
@pytest.mark.parametrize("T", [1, 4])
def test_large_rows_stay_finite(T):
    """a spike as large as a hidden stream carries, and a result beyond fp16: saturated, never inf"""
    w, x = _weight(1024, 512, 4, 1), torch.randn(T, 1024, device="cuda").half()
    x[:, 5] = 2000.0
    y, wide = torch.empty(T, 512, dtype=torch.float16, device="cuda"), torch.empty(T, 512, device="cuda")
    E.launch(x, [w], [y], 4, "3inst")
    E.launch(x, [w], [wide], 4, "3inst")
    ref = _gemm(x, w, "3inst")
    assert float((wide - ref).norm() / ref.norm()) < 5e-3
    x[:, 5] = 20000.0                                        # the GEMM has infinities here
    E.launch(x, [w], [y], 4, "3inst")
    assert bool(torch.isfinite(y).all()) and float(y.abs().max()) == 65504.0


@gpu
def test_linears_and_merged_siblings_take_it():
    from kyojin_core.backends import linear_merge as M
    from kyojin_core.ext import load_ext
    from kyojin_core.ext.exl3_linear import LinearEXL3
    ws = [_weight(1024, n, 3, n) for n in (2048, 256, 256)]
    lin = [LinearEXL3(None, 1024, w[0].shape[1] * 16, suh=w[1], svh=w[2], trellis=w[0]) for w in ws]
    plan = M.sliced_plan(lin, torch.device("cuda"), load_ext())
    group = M.SlicedLaunch(plan, load_ext(), torch.device("cuda"))
    for T in (1, 4):
        x = torch.randn(T, 1024, device="cuda").half()
        assert lin[0].route(T, None, x.device) == "rows" and group.takes(T)
        for got, one, w in zip(group.launch(x, T), lin, ws):
            ref = _gemm(x, w, "3inst")
            for y in (got, one.forward(x)):
                assert y.dtype == torch.float16 and float((y.float() - ref).norm() / ref.norm()) < 3e-3
    assert lin[0].route(9, None, "cuda") == "few" and lin[1].route(16, None, "cuda") == "rows" and lin[1].route(17, None, "cuda") == "few" and group.takes(16)


def test_experts_stay_on_the_fused_kernel_where_it_wins(monkeypatch):
    monkeypatch.setattr(E, "experts_lib", lambda: 1)
    takes = lambda R, b, d, book: E.experts_take(type("X", (), dict(is_cuda=True, shape=(R, 2048)))(), 8, 2048, 768, b, d, E.BOOKS[book])
    assert [[R for R in range(1, 6) if takes(R, b, b, "3inst")] for b in (2, 3, 4, 5, 6, 8)] == [[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3], [1], [1], []]
    assert not takes(1, 4, 4, "mul1") and takes(2, 4, 4, "mul1") and not takes(2, 3, 5, "3inst") and not takes(1, 1, 1, "mcg")


def test_expert_parts_keep_the_card_busy():
    assert [E.expert_split(u, 2048, 82) for u in (96, 128, 192, 10)] == [2, 1, 1, 6] and E.expert_split(4, 128, 82) == 1
    assert E.expert_split(1000, 14336, 82) == 2 and E.expert_split(1000, 14336, 82, 4) == 3 and not E.expert_split(1000, 1 << 20, 82)


def _experts(n, k, m, bits):
    ws = [_weight(k, m, bits, 100 * bits + i) for i in range(n)]
    ws = [(t, su, (sv * 0.05).half()) for t, su, sv in ws]
    return ws, [torch.tensor([w[j].data_ptr() for w in ws], device="cuda") for j in range(3)]


@gpu
@pytest.mark.parametrize("book", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("bits,down", [(2, 3), (3, 3), (4, 4), (5, 6), (6, 5), (8, 8)])
@pytest.mark.parametrize("limit", [0.0, 3.0])
def test_experts_are_the_products_of_each_pair(bits, down, book, limit, monkeypatch):
    monkeypatch.setattr(E, "expert_split", lambda *a: 2)                        # the same parts of k at every row count: the same sums
    n, H, I, topk = 6, 512, 384, 3
    (g, tg), (u, tu), (d, td) = _experts(n, H, I, bits), _experts(n, H, I, bits), _experts(n, I, H, down)
    bufs, gen = {}, torch.Generator("cuda").manual_seed(3)
    x = torch.randn(4, H, device="cuda", generator=gen).half()
    sel = torch.stack([torch.randperm(n, device="cuda", generator=gen)[:topk] for _ in range(4)])
    w = torch.softmax(torch.randn(4, topk, device="cuda", generator=gen), -1).half()
    w[1, 2], w[2] = 0, 0                                                       # a pair, and a whole row, without a weight
    ref = torch.zeros(4, H, device="cuda")
    for r in range(4):
        for k in range(topk):
            e, xr = int(sel[r, k]), x[r:r + 1]
            a, b = torch.nn.functional.silu(_gemm(xr, g[e], book)), _gemm(xr, u[e], book)
            if limit:
                a, b = a.clamp(max=limit), b.clamp(-limit, limit)
            ref[r] += float(w[r, k]) * _gemm((a * b).half(), d[e], book)[0]
    alone = {}
    for lo, R in ((0, 1), (1, 1), (2, 1), (3, 1), (0, 2), (2, 2), (1, 3), (0, 4)):                            # 6 experts, 3 a row: the rows share some
        rows = slice(lo, lo + R)
        y, again = (E.experts(x[rows], sel[rows], w[rows], (tg, tu, td), I=I, bits=bits, bits_down=down, book=E.BOOKS[book], limit=limit, bufs=bufs) for _ in "ab")
        assert torch.equal(y, again) and not int(bufs[("expert_rows", topk, H, I)][2].abs().sum())
        alone.setdefault(lo, y[0])
        for r in range(R):
            assert torch.equal(y[r], alone[lo + r])                            # a row has the same bits alone and with others
            assert not y[r].any() if lo + r == 2 else float((y[r] - ref[lo + r]).norm() / ref[lo + r].norm()) < (1.2e-2 if book == "mul1" else 4e-3)


def _routed(sel, w, x, g, u, d, book, limit):
    """the reference, pair by pair on the trellis GEMM"""
    ref = torch.zeros(len(x), d[0][2].numel(), device="cuda")
    for r in range(len(x)):
        for e, v in zip(sel[r].tolist(), w[r].tolist()):
            if v:
                a, b = torch.nn.functional.silu(_gemm(x[r:r + 1], g[e], book)), _gemm(x[r:r + 1], u[e], book)
                if limit:
                    a, b = a.clamp(max=limit), b.clamp(-limit, limit)
                ref[r] += v * _gemm((a * b).half(), d[e], book)[0]
    return ref


@gpu
@pytest.mark.parametrize("book", ["3inst", "mcg", "mul1"])
@pytest.mark.parametrize("bits,down,limit", [(2, 3, 0.0), (3, 3, 3.0), (4, 4, 0.0), (5, 6, 3.0), (8, 8, 0.0)])
def test_expert_groups_are_the_products_of_each_pair(bits, down, limit, book):
    n, H, I, topk = 7, 512, 384, 4
    (g, tg), (u, tu), (d, td) = _experts(n, H, I, bits), _experts(n, H, I, bits), _experts(n, I, H, down)
    gen = torch.Generator("cuda").manual_seed(5)
    x = torch.randn(40, H, device="cuda", generator=gen).half()
    sel = torch.stack([torch.randperm(n, device="cuda", generator=gen)[:topk] for _ in range(40)])
    sel[:, 0] = torch.where((sel[:, 1:] == 6).any(1), sel[:, 0], 6)            # one expert on every row: more rows than a group holds
    w = torch.softmax(torch.randn(40, topk, device="cuda", generator=gen), -1).half()
    w[1, 2], w[2] = 0, 0                                                       # a pair, and a whole row, without a weight
    ref, bufs = _routed(sel, w, x, g, u, d, book, limit), {}
    run = lambda rows: E.groups(x[rows], sel[rows], w[rows], (tg, tu, td), I=I, bits=bits, bits_down=down, book=E.BOOKS[book], limit=limit, bufs=bufs)
    whole = run(slice(0, 40))
    assert torch.equal(whole, run(slice(0, 40))) and not whole[2].any() and torch.equal(whole[7:23], run(slice(7, 23)))      # a row has the same bits in any company
    keep = [r for r in range(40) if r != 2]
    assert float(((whole - ref)[keep].norm(dim=1) / ref[keep].norm(dim=1)).max()) < (1.2e-2 if book == "mul1" else 4e-3)


def test_expert_groups_take_many_pairs(monkeypatch):
    monkeypatch.setattr(E, "groups_lib", lambda: 1)
    takes = lambda R, k, H=2048, b=4: E.groups_take(type("X", (), dict(is_cuda=True))(), R, k, H, 768, b, b)
    assert [R for R in (1, 4, 8, 32, 64, 65) if takes(R, 8)] == [8, 32, 64] and takes(16, 4) and not takes(8, 8, 2000) and not takes(8, 8, 2048, 7)
