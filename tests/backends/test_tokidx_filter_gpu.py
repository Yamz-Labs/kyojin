"""tokidx_stream fp16 tensor-core filter + interval selection + exact rescoring selects EXACTLY the keys of the fp32 collect path:
ties, tiny / huge magnitudes (fp16 subnormals / range), duplicated keys, negative head weights, rows that see fewer than K keys."""
import pytest

torch = pytest.importorskip("torch")
S = pytest.importorskip("kyojin_core.backends.tokidx_stream")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton)")


def _mask(i, v, N):
    m = torch.zeros(i.shape[0], N, dtype=torch.bool, device=i.device)
    r, c = v.nonzero(as_tuple=True)
    m[r, i[r, c]] = True
    return m


def _case(monkeypatch, T=48, N=6144, H=4, d=128, K=192, seed=0, qs=1.0, ks=1.0, quant=None, dup=False, wneg=True, krange=False, start=None, cap=None):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)
    q, ik, w = r(T, H, d) * qs, r(N, d) * ks, r(T, H) if wneg else torch.rand(T, H, device="cuda", generator=g)
    if krange:
        ik = ik * (10.0 ** (torch.rand(N, 1, device="cuda", generator=g) * 4 - 2))
    if quant:
        q, ik = (q * quant).round() / quant, (ik * quant).round() / quant
    if dup:
        ik[N // 2:N // 2 + 512] = ik[:512]
    ipos = torch.arange(N, device="cuda")
    pos = torch.arange(N - T, N, device="cuda") if start is None else torch.arange(start, start + T, device="cuda")
    with monkeypatch.context() as m:
        m.setattr(S._S.kern, "candidates", lambda *a: None, raising=False)     # the scoring pass of the widths without a matrix kernel of their own
        m.setattr(S._S.kern, "scores", lambda *a: None, raising=False)
        c = S.topk_rows(q, ik, w, pos, ipos, K, cap=cap)
    a = S.exact_rows(q, ik, w, pos, ipos, K)                           # the reference: the top-K of all the fp32 scores
    b = S.topk_rows(q, ik, w, pos, ipos, K, cap=cap)
    assert torch.equal(_mask(*a, N), _mask(*b, N)) and torch.equal(_mask(*a, N), _mask(*c, N))
    return a, b


@pytest.mark.parametrize("kw", [dict(), dict(seed=1, wneg=False), dict(seed=2, quant=2), dict(seed=3, quant=1), dict(seed=4, dup=True), dict(seed=5, qs=1e-4, ks=1e-3),
                                dict(seed=6, qs=1e-6, ks=1e-5), dict(seed=7, krange=True), dict(seed=8, qs=300.0, ks=40.0), dict(seed=9, start=100)], ids=str)
def test_filter_selects_exactly_the_fp32_keys(monkeypatch, kw):
    _case(monkeypatch, **kw)


@pytest.mark.parametrize("kw", [dict(qs=1e5), dict(ks=1e6), dict(qs=3e7, ks=2e5), dict(qs=1e5, krange=True)], ids=str)
def test_operands_past_the_fp16_range_are_scaled(monkeypatch, kw):
    _case(monkeypatch, seed=10, **kw)                                  # |x| > 6e4: the fp16 cast of x itself would overflow


@pytest.mark.parametrize("kw", [dict(cap=200), dict(cap=200, quant=1), dict(cap=256, quant=1, wneg=False, start=150), dict(cap=200, dup=True, T=7),
                                dict(cap=128, N=70000, T=20), dict(cap=100, start=20)], ids=str)
def test_overflowing_rows_are_selected_exactly(monkeypatch, kw):
    """a candidate buffer too small for the threshold's keys (or for K): the guarded exact pass takes those rows, all of them if need be"""
    _case(monkeypatch, seed=12, **kw)


@pytest.mark.parametrize("N,cap", [(6144, None), (6144, 200), (200000, None)])
def test_the_selection_never_waits_for_the_device(N, cap):
    """sync debug mode "error": any scalar read, nonzero or copy to the host raises (200000 keys: the sample is wider than the in-register select)"""
    g = torch.Generator(device="cuda").manual_seed(14)
    T, K = 32, 192
    q, ik, w = (torch.randn(*s, device="cuda", generator=g) for s in ((T, 4, 128), (N, 128), (T, 4)))
    ipos, pos = torch.arange(N, device="cuda"), torch.arange(N - T, N, device="cuda")
    old = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = S.topk_rows(q, ik, w, pos, ipos, K, cap=cap)
        with pytest.raises(RuntimeError):
            got[1].any().item()                                        # the guard is live
    finally:
        torch.cuda.set_sync_debug_mode(old)
    assert torch.equal(_mask(*got, N), _mask(*S.exact_rows(q, ik, w, pos, ipos, K), N))


@pytest.mark.parametrize("H,d", [(4, 128), (3, 128), (2, 64), (9, 40)])
def test_pick_ranks_any_row_it_cannot_decide(H, d):
    """candidates that miss keys, too many of them, none at all, rows that see 0 .. K + 1 keys, two turns of the id bitmap: the ids are those of the dense order, ascending"""
    from kyojin_core.backends import key_pick as KP
    g = torch.Generator(device="cuda").manual_seed(13)
    T, N, K, cap = 9, 140000, 64, 128
    q, ik, w = (torch.randn(*s, device="cuda", generator=g) for s in ((T, H, d), (N, d), (T, H)))
    ik[70000:70500] = ik[:500]
    q[1] = 0                                                           # every score equal: the first K keys
    nvis = torch.tensor([N, 139000, 65, 64, 63, 1, 0, 300, 135000], device="cuda")
    ub, ci = torch.full((T, cap), 1e9, device="cuda"), torch.zeros((T, cap), dtype=torch.int32, device="cuda")
    cnt = torch.tensor([0, cap + 1, 0, 3, 0, 0, 0, 10, 1 << 20], dtype=torch.int32, device="cuda")
    ids = KP.pick(q, ik, w, ub, ub, ci, cnt, torch.zeros(T, device="cuda"), nvis, K)
    i, v = S.exact_rows(q, ik, w, nvis - 1, torch.arange(N, device="cuda"), K)
    ref = torch.sort(torch.where(v, i, N), 1).values
    assert torch.equal(torch.where(ids < 0, N, ids.long()), ref)


def test_both_key_layouts_of_the_collect_pass_give_the_same_scores():
    from kyojin_core.backends import tokidx_stream_kernel as SK
    g = torch.Generator(device="cuda").manual_seed(21)
    T, C, H, d = 32, 4096, 2, 64
    q, ik, w = torch.randn(T, H, d, device="cuda", generator=g), torch.randn(C, d, device="cuda", generator=g), torch.randn(T, H, device="cuda", generator=g)
    pos, ipos = torch.full((T,), C - 1, device="cuda"), torch.arange(C, device="cuda")      # every key visible: cs is fully written (slots come in tile order)
    lo = torch.full((T,), float("-inf"), device="cuda")
    ref = (torch.relu(torch.einsum("thd,nd->thn", q.float(), ik.float())) * w[:, :, None]).sum(1)
    outs = []
    for km in (None, False, True):
        cs, ci, cnt = SK.collect(q, ik, w, pos, ipos, lo, C, "fp16", None, kmajor=km)
        assert bool((cnt == C).all())
        dense = torch.full((T, C), float("nan"), device="cuda")
        dense.scatter_(1, ci.long(), cs)
        outs.append(dense)
    assert torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])                # default == stored layout; [D, N] key layout: same bits
    assert float((outs[0] - ref).abs().max()) < 1e-3 * float(ref.abs().max())             # fp16 operands, fp32 accumulate (0.04 on 110)


def test_scores_and_bounds_hold_the_exact_scores():
    """matrix-unit scores and their error bounds: every visible key is a candidate under -inf, and its fp32 score lies in [lb, ub]"""
    from kyojin_core.backends import key_pick as KP
    g = torch.Generator(device="cuda").manual_seed(22)
    T, N, H, d = 37, 5003, 4, 128                                      # no multiple of a tile
    q, ik, w = (torch.randn(*s, device="cuda", generator=g) for s in ((T, H, d), (N, d), (T, H)))
    ipos, pos = torch.arange(N, device="cuda"), torch.arange(N - T, N, device="cuda")
    (kh, kn, ekn), (qh, qn, eqn), aw = S._S._side(ik), S._S._side(q), w.abs()
    sc = KP.scores(qh, kh, w, pos, ipos)
    if sc is None:
        pytest.skip("no matrix kernel on this card")
    ref = S._scores(q, ik, w, pos, ipos)
    seen = torch.isfinite(ref)
    assert torch.equal(seen, torch.isfinite(sc)) and float((sc - ref)[seen].abs().max()) < 1e-3 * float(ref[seen].abs().max())
    ub, lb, ci, cnt = KP.candidates(qh, kh, w, ((aw * eqn).sum(1), (aw * qn).sum(1)), (kn, ekn), torch.full((T,), float("-inf"), device="cuda"), pos + 1, N)
    assert torch.equal(cnt.long(), pos + 1)
    for t in range(T):
        c = int(cnt[t])
        o = torch.argsort(ci[t, :c])
        assert torch.equal(ci[t, :c][o].long(), torch.arange(c, device="cuda"))
        e = ref[t, :c]
        assert bool((lb[t, :c][o] <= e).all()) and bool((e <= ub[t, :c][o]).all())
