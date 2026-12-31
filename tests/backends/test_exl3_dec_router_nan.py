"""exl3_dec_router / exl3_dec_router_rows (CUDA + ROCm sigmoid top-k router): a row with non-finite choices
(NaN logits, -inf bias) still selects valid, distinct experts (finite ones first by choice, then the
non-finite ones lowest id first), never the 0x7fffffff sentinel or a repeat of a retired expert.
Finite rows follow the fp32 oracle; the multi-row launch stays bitwise equal to single-row launches."""
import pytest

torch = pytest.importorskip("torch")

H = 512
TOPK = 8


def _ext():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA/ROCm device")
    from kyojin_core.ext import load_ext
    ext = load_ext()
    if ext is None or not hasattr(ext, "exl3_dec_router"):
        pytest.skip("ext without exl3_dec_router")
    return ext


def _inputs(E, seed, nr=1):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(nr, H, generator=g) * 0.5).half()
    gate = (torch.randn(H, E, generator=g) * 0.05).half()
    bias = (torch.randn(E, generator=g) * 0.1).float()
    return x.cuda(), gate.cuda(), bias.cuda()


def _route(ext, x, gate, bias, scale=2.5):
    E = gate.shape[1]
    nr = x.shape[0]
    sel = torch.full((nr, TOPK), -7, dtype=torch.long, device="cuda")
    wts = torch.zeros((nr, TOPK), dtype=torch.half, device="cuda")
    scratch = torch.zeros(nr * (H // 64) * E, dtype=torch.float, device="cuda")
    counters = torch.zeros(4096 + 16, dtype=torch.int32, device="cuda")
    if nr == 1:
        ext.exl3_dec_router(x, gate, bias, sel.view(-1), wts.view(-1), scratch, counters, scale)
    else:
        ext.exl3_dec_router_rows(x, gate, bias, sel, wts, scratch, counters, scale)
    torch.cuda.synchronize()
    return sel.cpu(), wts.cpu()


def _oracle_choice(x, gate, bias):
    logit = (x.float() @ gate.float()).half().float()
    return torch.sigmoid(logit) + bias.float()


def _expected_ids(choice_row):
    """Finite and +inf choices by value (desc), then non-finite-low ones (NaN, -inf) by id."""
    fin = [e for e in range(choice_row.numel()) if not (torch.isnan(choice_row[e]) or choice_row[e] == float("-inf"))]
    bad = [e for e in range(choice_row.numel()) if e not in set(fin)]
    fin.sort(key=lambda e: -float(choice_row[e]))
    return fin, bad


def _check_row(sel_row, choice_row):
    E = choice_row.numel()
    ids = sel_row.tolist()
    assert all(0 <= i < E for i in ids), ids
    assert len(set(ids)) == TOPK, ids
    fin, bad = _expected_ids(choice_row)
    nf = min(TOPK, len(fin))
    assert ids[nf:] == bad[:TOPK - nf], (ids, bad[:TOPK])
    # finite picks: the oracle's top values (tolerant to fp32 sum-order ties)
    got = sorted((float(choice_row[i]) for i in ids[:nf]), reverse=True)
    want = [float(choice_row[e]) for e in fin[:nf]]
    if nf:
        assert max(abs(a - b) for a, b in zip(got, want)) < 1e-3, (got, want)


@pytest.mark.parametrize("E", [128, 264])
def test_router_all_nan_row_picks_valid_distinct_ids(E):
    ext = _ext()
    x, gate, bias = _inputs(E, 1)
    x[:] = float("nan")
    sel, wts = _route(ext, x, gate, bias)
    assert sel[0].tolist() == list(range(TOPK))
    assert torch.isnan(wts.float()).all()          # the upstream fault stays visible in the weights


@pytest.mark.parametrize("E", [128, 264])
def test_router_mixed_nan_and_neg_inf_rows(E):
    ext = _ext()
    x, gate, bias = _inputs(E, 2)
    gate[:, 3::5] = float("nan")                   # NaN logits on every 5th expert
    bias_cpu = torch.full((E,), float("-inf"))     # -inf choices everywhere else ...
    keep = torch.tensor([7, 11, E - 42])           # ... except 3 finite experts -> 5 non-finite picks
    bias_cpu[keep] = bias[keep].cpu()
    bias = bias_cpu.cuda()
    sel, _ = _route(ext, x, gate, bias)
    _check_row(sel[0], _oracle_choice(x.cpu(), gate.cpu(), bias.cpu())[0])


@pytest.mark.parametrize("E", [128, 264])
def test_router_finite_row_matches_oracle(E):
    ext = _ext()
    x, gate, bias = _inputs(E, 3)
    sel, wts = _route(ext, x, gate, bias, scale=2.5)
    ch = _oracle_choice(x.cpu(), gate.cpu(), bias.cpu())[0]
    _check_row(sel[0], ch)
    sc = torch.sigmoid((x.cpu().float() @ gate.cpu().float()).half().float())[0]
    w = sc[sel[0]] * (2.5 / sc[sel[0]].sum())
    torch.testing.assert_close(wts[0].float(), w, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("nr", [2, 4, 8])
def test_router_rows_bitwise_single_rows_with_bad_rows(nr):
    ext = _ext()
    E = 264
    x, gate, bias = _inputs(E, 4 + nr, nr=nr)
    x[1] = float("nan")                            # row 1 all NaN
    if nr > 2:
        x[2, :7] = float("inf")                    # row 2: inf * signed gate -> NaN / inf logits
    sel, wts = _route(ext, x, gate, bias)
    ch = _oracle_choice(x.cpu(), gate.cpu(), bias.cpu())
    for r in range(nr):
        s1, w1 = _route(ext, x[r:r + 1].contiguous(), gate, bias)
        assert torch.equal(sel[r], s1[0])
        assert torch.equal(wts[r].view(torch.int16), w1[0].view(torch.int16))
        ids = sel[r].tolist()
        assert all(0 <= i < E for i in ids) and len(set(ids)) == TOPK, (r, ids)
        if r != 2:
            _check_row(sel[r], ch[r])
    assert sel[1].tolist() == list(range(TOPK))


def test_router_rejects_topk_zero_and_above_e():
    ext = _ext()
    x, gate, bias = _inputs(16, 5)
    scratch = torch.zeros((H // 64) * 16, dtype=torch.float, device="cuda")
    counters = torch.zeros(4096 + 16, dtype=torch.int32, device="cuda")
    for k in (0, 17):
        sel = torch.zeros(k, dtype=torch.long, device="cuda")
        wts = torch.zeros(k, dtype=torch.half, device="cuda")
        with pytest.raises(RuntimeError):
            ext.exl3_dec_router(x, gate, bias, sel, wts, scratch, counters, 1.0)
