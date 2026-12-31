"""kv/qc_rows.attend_sel without the [T, n_head, keys, hd] blow-up: parity with the previous implementation (33dfd09f) on small shapes, and
the sizes handed to SDPA at the qwen4_exp shape (T 1024, 8K keys, 24 heads / 2 kv, hd 256), where the old bool-mask branch built
[1024, 24, 8192, 256] fp32 = 206 GB."""
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402
from kyojin_core.kv import qc_rows as R  # noqa: E402
from kyojin_core.kv import qc_static as QC  # noqa: E402

NH, NKV, HD = 8, 2, 64


@pytest.fixture(scope="module")
def kp():
    """kpool_triton (PoolRows) over the triton shim of the CPU tests"""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tq"))
    import triton_shim as TS
    return TS.load_module("kpool_triton")


def _old_attend_sel(state, q, n0, allow, *, n_head, n_kv, head_dim, scale=None):
    """attend_sel as of 33dfd09f (the reference of the parity tests)"""
    T = q.shape[0]
    kb, vb = state["_kvfmt"]
    kk, vv, sk, sv = state["kk"][0], state["vv"][0], state["sk"][0], state["sv"][0]
    qh = q.reshape(T, n_head, 1, head_dim).float()
    sel = R.rows_of(allow, T, q.device)
    if sel is not None:
        idx, ok = sel
        flat = idx.clamp(0, kk.shape[0] - 1).reshape(-1)
        K = R.dequant_rows(kk.index_select(0, flat), sk.index_select(0, flat), kb).reshape(T, -1, n_kv, head_dim).transpose(1, 2)
        V = R.dequant_rows(vv.index_select(0, flat), sv.index_select(0, flat), vb).reshape(T, -1, n_kv, head_dim).transpose(1, 2)
        m = ok[:, None, None, :]
    else:
        need = n0 + T
        m = allow.to(device=q.device, dtype=torch.bool)
        m = m.reshape(-1, m.shape[-1])[:, :need]
        if m.shape[-1] < need:
            m = F.pad(m, (0, need - m.shape[-1]))
        m = m.expand(T, -1)[:, None, None, :]
        K = R.dequant_rows(kk[:need], sk[:need], kb).reshape(need, n_kv, head_dim).transpose(0, 1)[None].expand(T, -1, -1, -1)
        V = R.dequant_rows(vv[:need], sv[:need], vb).reshape(need, n_kv, head_dim).transpose(0, 1)[None].expand(T, -1, -1, -1)
    if n_kv != n_head:
        K = K.repeat_interleave(n_head // n_kv, dim=1)
        V = V.repeat_interleave(n_head // n_kv, dim=1)
    return F.scaled_dot_product_attention(qh, K, V, attn_mask=m, scale=scale).reshape(T, n_head * head_dim)


def _state(n, n_kv=NKV, hd=HD, kb=4, vb=4, seed=0):
    """a packed store with n random rows (random code words + small fp16 scales: any words are valid codes)"""
    g = torch.Generator().manual_seed(seed)
    st = {}
    QC.alloc(st, n, n_kv, hd, kb, vb, "cpu")
    for k in ("kk", "vv"):
        st[k][:, :n] = torch.randint(-2 ** 31, 2 ** 31 - 1, st[k][:, :n].shape, generator=g, dtype=torch.int64).to(torch.int32)
    for k in ("sk", "sv"):
        st[k][:, :n] = (torch.rand(st[k][:, :n].shape, generator=g) * 0.2 + 0.01).half()
    st["n"] = n
    return st


def _sparse_causal(n0, T, p=0.4, seed=1):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(T, n0 + T, generator=g) < p
    for t in range(T):
        m[t, n0 + t] = True
        m[t, n0 + t + 1:] = False
    return m


def _causal(n0, T):
    return torch.arange(n0 + T)[None, :] <= (n0 + torch.arange(T))[:, None]


@pytest.mark.parametrize("kind", ["sparse", "causal", "mixed"])
@pytest.mark.parametrize("budget", [None, 1, 3])
def test_bool_mask_matches_the_previous_implementation(monkeypatch, kind, budget):
    """sparse causal, purely causal (the causal_lower_right path) and mixed masks; whole T or query chunks of 1 / 3 rows"""
    n0, T = 30, 7
    st = _state(n0 + T)
    q = torch.randn(T, NH * HD, generator=torch.Generator().manual_seed(4))
    m = {"sparse": _sparse_causal(n0, T), "causal": _causal(n0, T)}.get(kind)
    if kind == "mixed":                                              # the first rows within the budget (causal), the rest sparse
        m = _sparse_causal(n0, T)
        m[:3] = _causal(n0, T)[:3]
    if budget:
        monkeypatch.setattr(R, "_score_budget", lambda: budget * NH * (n0 + T) * 4)
    got = R.attend_sel(st, q, n0, m, n_head=NH, n_kv=NKV, head_dim=HD)
    want = _old_attend_sel(st, q, n0, m, n_head=NH, n_kv=NKV, head_dim=HD)
    assert got.shape == (T, NH * HD) and got.dtype == torch.float32
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5), float((got - want).abs().max())


def test_selection_matches_the_previous_implementation(kp):
    n0, T, k = 40, 3, 4
    st = _state(n0 + T)
    q = torch.randn(T, NH * HD, generator=torch.Generator().manual_seed(5))
    a = PoolRows(top_p=torch.tensor([[0, 5, 9], [2, 9, 3], [7, 1, 9]]), valid_p=torch.tensor([[True, True, False], [True, True, True],
                            [False, True, True]]), pos=torch.arange(n0, n0 + T), k=k, select_tail=True)
    got = R.attend_sel(st, q, n0, a, n_head=NH, n_kv=NKV, head_dim=HD)
    want = _old_attend_sel(st, q, n0, a, n_head=NH, n_kv=NKV, head_dim=HD)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)


def test_a_broadcast_mask_gets_the_causal_mask():
    """a [1, n0 + T] mask: rows past each query are masked, as TorchRef.attn_gqa ANDs its causal mask (the old branch attended them)"""
    n0, T = 20, 5
    st = _state(n0 + T)
    q = torch.randn(T, NH * HD, generator=torch.Generator().manual_seed(6))
    m = torch.ones(1, n0 + T, dtype=torch.bool)
    m[0, 3] = False
    got = R.attend_sel(st, q, n0, m, n_head=NH, n_kv=NKV, head_dim=HD)
    want = _old_attend_sel(st, q, n0, m.expand(T, -1) & _causal(n0, T), n_head=NH, n_kv=NKV, head_dim=HD)
    assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)


class _Rec:
    """stand-in SDPA: records the shapes / bytes of its inputs, returns zeros of the output shape (no compute at the real sizes)"""

    def __init__(self):
        self.calls = []

    def __call__(self, q, k, v, attn_mask=None, scale=None, enable_gqa=False, **kw):
        bias = type(attn_mask).__name__ == "CausalBias"                 # a torch.Tensor subclass that is never materialised
        nb = lambda t: t.numel() * t.element_size() if torch.is_tensor(t) and type(t).__name__ != "CausalBias" else 0
        self.calls.append({"q": tuple(q.shape), "k": tuple(k.shape), "mask": "CausalBias" if bias else tuple(attn_mask.shape),
                           "max_bytes": max(nb(q), nb(k), nb(v), nb(attn_mask)), "gqa": enable_gqa})
        return torch.zeros(*q.shape[:-1], v.shape[-1], dtype=q.dtype)


@pytest.mark.parametrize("kind", ["sparse", "causal"])
def test_prefill_past_the_budget_at_the_qwen4_exp_shape(monkeypatch, kind):
    """T 1024 rows, 8192 keys, 24 heads / 2 kv, hd 256 (qwen4_exp full attention): every SDPA input <= 16 MB, K / V on the 2 kv heads
    (enable_gqa), the scores of each call within the budget, all T rows covered; a causal mask runs as causal_lower_right"""
    nh, nkv, hd, T, need = 24, 2, 256, 1024, 8192
    n0 = need - T
    st = _state(need, nkv, hd)
    rec = _Rec()
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", rec)
    deq = []
    real = R.dequant_rows
    monkeypatch.setattr(R, "dequant_rows", lambda w, s, b: deq.append(w.shape[0]) or real(w, s, b))
    m = _causal(n0, T) if kind == "causal" else _sparse_causal(n0, T, p=0.1)
    out = R.attend_sel(st, torch.randn(T, nh * hd), n0, m, n_head=nh, n_kv=nkv, head_dim=hd)
    assert out.shape == (T, nh * hd)
    g = nh // nkv                                                        # a bool mask folds the g heads of a kv head into the rows (gqa_sdpa)
    rows = sum(c["q"][2] if c["gqa"] else c["q"][2] // g for c in rec.calls)
    assert rows == T and all(c["k"][1] == nkv and c["gqa"] == (kind == "causal") for c in rec.calls)
    assert max(c["max_bytes"] for c in rec.calls) <= max(16 << 20, R._score_budget() // (4 * nkv))     # the bool mask, a row per head of the group
    assert all(c["q"][1] * c["q"][2] * c["k"][2] * 4 <= R._score_budget() for c in rec.calls)
    assert max(deq) <= R.DEQUANT_ROWS and sum(deq) == 2 * need
    masks = {c["mask"] if isinstance(c["mask"], str) else "bool" for c in rec.calls}
    assert masks == ({"CausalBias"} if kind == "causal" else {"bool"})
    old = T * nh * need * hd * 4                                        # what the previous branch materialised (K alone)
    assert old > 200e9


@pytest.mark.parametrize("rows", [1, "T"])
def test_chunk_mask_is_the_full_mask_sliced(rows):
    """chunk_mask(t0, t1) == the full [T, need] (allow & causal) restricted to rows t0:t1, keys :n0 + t1; a 1-row allow is broadcast"""
    n0, T = 37, 23
    need = n0 + T
    m = torch.rand(1 if rows == 1 else T, need + 5, generator=torch.Generator().manual_seed(3)) < 0.5
    full_causal = torch.arange(need)[None, :] <= (n0 + torch.arange(T))[:, None]
    full = m[:, :need].expand(T, -1) & full_causal
    for t0, t1 in [(0, 7), (7, 8), (8, 23), (0, 23)]:
        mc, causal = R.chunk_mask(m, n0, t0, t1)
        assert mc.shape == causal.shape == (t1 - t0, n0 + t1)
        assert torch.equal(mc, full[t0:t1, :n0 + t1]) and torch.equal(causal, full_causal[t0:t1, :n0 + t1])


@pytest.mark.parametrize("kind", ["sparse", "causal"])
def test_no_mask_over_the_whole_prefill_chunk(monkeypatch, kind):
    """T 2048 rows, 16K keys, 24 heads: every bool AND (the allow & causal mask) covers one query chunk, never [T, keys] (32M elements)"""
    nh, nkv, hd, T, need = 24, 2, 256, 2048, 16384
    n0 = need - T
    st = _state(need, nkv, hd)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", _Rec())
    sizes, orig = [], torch.Tensor.__and__

    def rec_and(a, b):
        r = orig(a, b)
        sizes.append(r.numel())
        return r
    m = _causal(n0, T) if kind == "causal" else _sparse_causal(n0, T, p=0.1)
    monkeypatch.setattr(torch.Tensor, "__and__", rec_and)
    R.attend_sel(st, torch.randn(T, nh * hd), n0, m, n_head=nh, n_kv=nkv, head_dim=hd)
    monkeypatch.setattr(torch.Tensor, "__and__", orig)
    step = R._score_budget() // (nh * need * 4)
    assert sizes and step < T and max(sizes) <= step * need < T * need


def test_selection_branch_does_not_repeat_heads(monkeypatch, kp):
    st = _state(64, 2, 256)
    rec = _Rec()
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", rec)
    a = PoolRows(top_p=torch.tensor([[0, 3, 7]]), valid_p=torch.tensor([[True, True, True]]), pos=torch.tensor([63]), k=4,
                            select_tail=True)
    R.attend_sel(st, torch.randn(1, 24 * 256), 63, a, n_head=24, n_kv=2, head_dim=256)
    (c,) = rec.calls
    assert c["k"][:2] == (1, 2) and c["q"][1:3] == (2, 12) and not c["gqa"]     # 24 heads = 2 kv heads of 12 rows each, no K / V copy


def test_sel_dtype():
    assert R.sel_dtype("cpu") == torch.float32 and R.sel_dtype(torch.device("cuda")) == torch.float16
    assert R._score_budget() == 256 << 20
    x = _state(5000)
    y = R.dequant_into(x["kk"][0, :5000], x["sk"][0, :5000], 4, torch.float16, rows=2048)
    assert y.dtype == torch.float16 and torch.allclose(y.float(), R.dequant_rows(x["kk"][0, :5000], x["sk"][0, :5000], 4), atol=2e-3, rtol=1e-3)
