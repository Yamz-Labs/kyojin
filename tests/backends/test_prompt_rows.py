# SPDX-License-Identifier: MIT
"""Prompt product on stored weights (ext/csrc/prompt_rows.cu, backends/prompt_rows.py): the range table on the CPU; on a card, every format against the fp64
product with its dequantized matrix, and the served linear on both sides of the range."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import linear_route as lr  # noqa: E402
from kyojin_core.ext.build import ROWS_READERS  # noqa: E402
from kyojin_core.weights.formats import FP8_STORED_FORMATS  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm card")


def test_ranges():
    for (unit, fmt), steps in lr.PROMPT_ROWS_RANGE.items():
        assert unit in (lr.TENSOR_CORE, lr.WMMA) and fmt in ROWS_READERS
        for cols, first, last in steps:
            assert cols >= 2048 and 9 <= first < last <= 8192, (unit, fmt)                 # up to 8 rows: the decode kernels
    assert lr.prompt_rows_win("q2_k", lr.TENSOR_CORE, 512, 4096) and not lr.prompt_rows_win("q2_k", lr.TENSOR_CORE, 513, 4096)
    assert lr.prompt_rows_win("q2_k", lr.TENSOR_CORE, 1024, 16384) and not lr.prompt_rows_win("q2_k", lr.TENSOR_CORE, 1025, 16384)
    assert lr.prompt_rows_win("q2_k", lr.WMMA, 64, 4096) and not lr.prompt_rows_win("q2_k", lr.WMMA, 32, 4096) and not lr.prompt_rows_win("q2_k", lr.WMMA, 512, 1024)
    assert not lr.prompt_rows_win("q2_k", "", 512, 16384)
    nv = lambda rows, cols: lr.prompt_rows_win("nvfp4", lr.WMMA, rows, cols)          # gfx11: wide matrices from 513 rows on, up to the largest prompt chunk
    assert nv(513, 6144) and nv(8192, 6656) and not any((nv(512, 6656), nv(8193, 6656), nv(2048, 5120)))


def test_few_rows_calls_taken_by_the_prompt_kernel():
    for (unit, fmt), steps in lr.FEW_ROWS_AS_PROMPT.items():
        for cols, k, first, last in steps:
            assert first > 16 and first < last <= 64 and lr.few_range(fmt, unit, k)[0] <= first       # inside the FEW_ROWS route, past the int8 rows
    takes = lambda rows, cols, k, unit=lr.WMMA: lr.few_rows_as_prompt("nvfp4", unit, rows, cols, k)
    assert takes(33, 16384, 6144) and takes(64, 39936, 6656)
    assert not any((takes(32, 39936, 6656), takes(65, 39936, 6656), takes(48, 13312, 6656), takes(48, 39936, 5120), takes(48, 39936, 6656, lr.TENSOR_CORE)))


@gpu
@pytest.mark.parametrize("rows", [33, 64])
def test_few_rows_call_on_the_prompt_kernel(rows, monkeypatch):
    import numpy as np
    from kyojin_core.backends import caps, foreign_quant_kernels as FQ, prompt_rows as P
    from tests.backends.test_fp4_rows import _dev, handle, weights
    if (caps.of(torch.device("cuda")).matrix_unit, "nvfp4") not in lr.FEW_ROWS_AS_PROMPT:
        pytest.skip("the few-row kernel keeps this range on this unit")
    monkeypatch.setenv("KYOJIN_STORED_ROWS", "1")
    n, k = 16384, 6144
    q, s, w, gs, _ = weights("nvfp4", n, k, 3)
    h, owner = handle("nvfp4", n, k, q, s, gs), SimpleNamespace()
    FQ._state(owner)["dense"][(id(h), 0)] = FQ.FqMatrix.of("nvfp4", n, k, qs=_dev(q), meta=_dev(s), gs=float(gs))
    W = _dev(w.astype(np.float16)).double() * gs
    calls, real = [], P.product
    monkeypatch.setattr(P, "product", lambda *a: calls.append(1) or real(*a))
    x = (torch.randn(rows, k, generator=torch.Generator().manual_seed(2)) * 0.05).half().cuda()
    y, want = FQ.linear(owner, x, h).float(), (x.double() @ W.T).float()
    assert len(calls) == 1 and y.shape == (rows, n) and float((y - want).abs().max()) <= 2e-3 * float(want.abs().max())


@gpu
@pytest.mark.parametrize("fmt", ROWS_READERS)
@pytest.mark.parametrize("k,n", [(512, 1), (2048, 70), (1280, 131), (5120, 1024)])
def test_equals_dequantized(fmt, k, n):
    import numpy as np
    from kyojin_core.backends import prompt_rows as P
    from kyojin_core.backends.rocm.kernels import launch
    from tests.backends.test_fp4_rows import _dev, weights
    q, s, w, gs, base = weights(fmt, n, k)
    qs, meta, W = _dev(q), _dev(s), _dev(w.astype(np.float16)).double() * gs
    x = (torch.randn(300, k + 8, generator=torch.Generator().manual_seed(1)) * 0.05).half().cuda()      # rows further apart than their length
    want, size = (x[:, :k].double() @ W.T).float(), float((x[:, :k].double().abs() @ W.abs().T).max())
    for m in (1, 17, 65, 128, 129, 300):
        for dt in (torch.float32, torch.float16):
            y = torch.full((m + 1, n + 3), 7.0, dtype=dt, device="cuda")
            launch(P.lib(fmt).prompt_rows_launch, x, qs, meta, gs, base, y, int(dt == torch.float32), m, n, k, k + 8, n + 3)
            # one fp32 sum over all of k per output: measured up to 1.7e-6 (sm_86) and 3.0e-6 (gfx11) of the sum of magnitudes at k = 5120, growing with k
            # fp8b: blocks 2^15 apart, a few of them carry the sum (4.7e-6 on gfx11)
            tol = (8e-6 if fmt == "fp8b" else 4e-6) * size if dt == torch.float32 else 6e-4 * float(want.abs().max())
            assert float((y[:m, :n].float() - want[:m]).abs().max()) <= tol, (m, dt)
            assert bool((y[m] == 7).all()) and bool((y[:, n:] == 7).all())                       # nothing written outside [m, n]


@gpu
@pytest.mark.parametrize("fmt", ["q4_k", "q6_k", "iq4_xs", "nvfp4"])
def test_the_width_of_a_block_does_not_change_a_bit(fmt):
    """the kernel takes the block width by the multiprocessors its blocks fill: the columns of a wide matrix are those of the same rows alone"""
    import numpy as np
    from kyojin_core.backends import caps, prompt_rows as P
    from kyojin_core.backends.rocm.kernels import launch
    from tests.backends.test_fp4_rows import _dev, weights
    k, units = 512, caps.units(torch.device("cuda"))
    q, s, _, gs, base = weights(fmt, 70, k)
    x = (torch.randn(130, k, generator=torch.Generator().manual_seed(1)) * 0.05).half().cuda()

    def run(copies, m):
        n = 70 * copies
        y = torch.zeros((m, n), dtype=torch.float32, device="cuda")
        launch(P.lib(fmt).prompt_rows_launch, x, _dev(np.tile(q, (copies, *[1] * (q.ndim - 1)))), None if s is None else _dev(np.tile(s, (copies, *[1] * (s.ndim - 1)))), gs, base, y, 1, m, n, k, k, n)
        return y.view(m, copies, 70)
    for m in (64, 130):
        alone = run(1, m)
        for cols in (64, 128, 192, 256):                      # one round of 64, of 128 and of 192 columns a block, then more than one
            assert bool((run(cols * units // 70, m) == alone).all()), (m, cols)


@gpu
@pytest.mark.parametrize("fmt", sorted({f for _, f in lr.PROMPT_ROWS_RANGE}))
def test_served_linear(fmt, monkeypatch):
    import numpy as np
    from kyojin_core.backends import caps, foreign_quant_kernels as FQ, prompt_rows as P
    from tests.backends.test_fp4_rows import _dev, handle, weights
    unit = caps.of(torch.device("cuda")).matrix_unit
    steps = lr.PROMPT_ROWS_RANGE.get((unit, fmt))
    if not steps:
        pytest.skip("another route is faster on this unit")
    monkeypatch.setenv("KYOJIN_STORED_ROWS", "1")
    n = steps[0][0]
    first, last = min(f for c, f, _ in steps if c <= n), max(l for c, _, l in steps if c <= n)
    k = 1024
    q, s, w, gs, _ = weights(fmt, n, k, 3)
    block = {"q8_0": 34, "iq2_xxs": 66}.get(fmt)                             # their decode kernels take [n, blocks, bytes]
    qs, meta = _dev(q if block is None else q.reshape(n, -1, block)), _dev(s)
    h, owner = handle(fmt, n, k, q, s, gs), SimpleNamespace()
    FQ._state(owner)["dense"][(id(h), 0)] = FQ.FqMatrix.of(fmt, n, k, qs=qs, meta=meta, gs=float(gs))
    W = _dev(w.astype(np.float16)).double() * gs
    calls, real = [], P.product
    monkeypatch.setattr(P, "product", lambda *a: calls.append(1) or real(*a))
    below = ((first - 1, 0),) if first > 17 else ()                         # the few-row kernel; up to 16 rows an int8 kernel rounds x
    for m, here in ((first, 1), *below, (last + 1, 0)):
        x = (torch.randn(m, k, generator=torch.Generator().manual_seed(2)) * 0.05).half().cuda()
        calls.clear()
        y, want = FQ.linear(owner, x, h).float(), (x.double() @ W.T).float()
        assert len(calls) == here and y.shape == (m, n) and float((y - want).abs().max()) <= 2e-3 * float(want.abs().max()), m


@gpu
def test_refuses_what_it_cannot_read():
    from kyojin_core.backends import prompt_rows as P
    from kyojin_core.backends.rocm.kernels import launch
    from tests.backends.test_fp4_rows import _dev, weights
    q, s, _, gs, _ = weights("nvfp4", 16, 512)
    qs, meta, x, y = _dev(q), _dev(s), torch.zeros(65, 520, device="cuda").half(), torch.zeros(65, 16, device="cuda")
    for m, k, ldx, ldy in ((0, 512, 520, 16), (65, 480, 520, 16), (65, 512, 500, 16), (65, 512, 520, 15)):
        with pytest.raises(RuntimeError):
            launch(P.lib("nvfp4").prompt_rows_launch, x, qs, meta, gs, 0, y, 1, m, 16, k, ldx, ldy)


def _hidden(act, g, u, beta, lb, limit):
    """the hidden units as ext/csrc/expert_act.cuh defines them, fp64"""
    if act == "relu2_clamp":
        return (limit * torch.tanh(u / limit)).clamp(min=0) ** 2
    if act == "geglu":
        return 0.5 * g * (1 + torch.tanh(0.7978845608028654 * (g + 0.044715 * g ** 3))) * u
    if act == "situ":
        return beta * torch.tanh(g / beta) * torch.sigmoid(g) * (lb * torch.tanh(u / lb))
    return torch.nn.functional.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)


@gpu
@pytest.mark.parametrize("fmt", ROWS_READERS)
@pytest.mark.parametrize("act,layout", [("swiglu", "ptrs"), ("situ", "interleaved"), ("geglu", "concat"), ("relu2_clamp", "concat")])
@pytest.mark.parametrize("thin", [False, True])
def test_experts(monkeypatch, fmt, act, layout, thin):
    """every product of the routed experts: uneven tiles, an expert without rows, sizes that fill no block"""
    import numpy as np
    from kyojin_core.backends import prompt_rows as P
    from kyojin_core.backends.fp4_rows import EXPERT_SCALE
    from kyojin_core.graph.expert_pass import SwitchCall
    from kyojin_core.graph.grouped_experts import run
    from tests.backends.test_fp4_rows import _dev, weights
    if fmt in FP8_STORED_FORMATS:
        pytest.skip("no routed expert stack is kept in these bytes")
    E, H, I, T, k = 5, 768, 1280, 330, 2
    monkeypatch.setattr(P, "THIN_ROWS", dict.fromkeys(P.THIN_ROWS, 1e9 if thin else 0.0))
    relu2, (base, gs) = act == "relu2_clamp", EXPERT_SCALE.get(fmt, (0, 1.0))
    n_up = I if relu2 else 2 * I

    def stack(n, kk, seed):
        q, s, w, _, _ = weights(fmt, E * n, kk, seed)
        return _dev(q).reshape(E, n, -1), None if s is None else _dev(s).reshape(E, n, -1), _dev(w.astype(np.float16)).double().reshape(E, n, kk) * gs

    (q, s, W), (qd, sd, D) = stack(n_up, H, 5), stack(H, I, 6)
    up_row, step = (1, 2) if layout == "interleaved" else (I, 1)
    fac = None if layout == "ptrs" else torch.linspace(0.5, 1.5, E, device="cuda")
    if layout == "ptrs" and s is None:
        at = lambda b, row: torch.arange(E, dtype=torch.int64, device="cuda") * b.stride(0) + b.data_ptr() + row * b.stride(1)
        up, down = P.ExpertRows(fmt, I, H, q.stride(1), at=at(q, 0), up_at=at(q, I)), P.ExpertRows(fmt, H, I, qd.stride(1), at=at(qd, 0))
    else:
        rows = lambda b, c, n, kk, r, st: P.ExpertRows(fmt, n, kk, b.stride(1) * st, 0 if c is None else c.stride(1) * st, qs=b, meta=0 if c is None else c, fac=0 if fac is None else fac,
                                                      eq=b.stride(0), em=0 if c is None else c.stride(0), uq=b.stride(1) * r, um=0 if c is None else c.stride(1) * r, base=base, gs=gs)
        up, down = rows(q, s, I, H, 0 if relu2 else up_row, step), rows(qd, sd, H, I, 0, 1)
    limit, beta, lb = 6.0, 2.0, 3.0
    g = P.PromptExperts.of(E, up, down, act, torch.device("cuda"), limit=limit, beta=beta, linear_beta=lb)
    if g is None:
        pytest.skip("no matrix unit, or rows this reader does not take")
    r = torch.Generator().manual_seed(7)
    sel = torch.multinomial(torch.tensor([0.9, 0.05, 0.0, 0.03, 0.02]).expand(T, E), k, generator=r).cuda()      # expert 2: no row; expert 0: more than one tile
    size = float(W.abs().mean())
    x, w = (torch.randn(T, H, generator=r) * min(1.0, 0.1 / size)).half().cuda(), torch.rand(T, k, generator=r).cuda()
    y = run(g, SwitchCall(x, sel, w, T, k))
    want = torch.zeros(T, H, dtype=torch.float64, device="cuda")
    for e in range(E):
        t, slot = (sel == e).nonzero(as_tuple=True)
        f, p = 1.0 if fac is None else float(fac[e]), x[t].double() @ W[e].T
        a, b = (p, p) if relu2 else (p[:, 0::2], p[:, 1::2]) if layout == "interleaved" else (p[:, :I], p[:, I:])
        h = _hidden(act, a * f, b * f, beta, lb, limit).float().half().double()
        want.index_add_(0, t, h @ D[e].T * f * w[t, slot].double()[:, None])
    assert float((y.double() - want).norm() / want.norm()) < 5e-4 and torch.equal(y, run(g, SwitchCall(x, sel, w, T, k)))
