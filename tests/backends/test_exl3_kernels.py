"""K1 CPU tests: format-based dispatch of the exl3 mixin, dense fallback = CPU oracle (no served ext, no GPU needed)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as K


class P:                                           # a weights Tensor part: raw bytes + fmt + shape (what the served binding reads through .view())
    def __init__(self, t, fmt):
        self._a, self.fmt, self.shape = t.numpy(), fmt, tuple(t.shape)

    def view(self):
        return self._a


class W:
    fmt = "exl3"

    def __init__(self, name, nout, kin, bits=2, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.name, self.shape, self.meta = name, (nout, kin), {}
        self.parts = {"trellis": P(torch.randint(-30000, 30000, (kin // 16, nout // 16, 16 * bits), generator=g, dtype=torch.int16), "i16"),
                      "suh": P(torch.randn(kin, generator=g).half(), "f16"), "svh": P(torch.randn(nout, generator=g).half(), "f16"),
                      "mul1": P(torch.zeros(1, dtype=torch.int32), "i32")}


class Base:
    dev = torch.device("cpu")

    def linear(self, x, *, weight, bias=None):
        return "base-linear"

    def dense_mlp(self, x, **k):
        return "base-mlp"

    def moe_experts(self, x, sel, w, **k):
        return "base-moe"

    def lm_head(self, x, **k):
        return "base-head"


class B(K.Exl3Mixin, Base):
    pass


def ref(w):
    from kyojin_core.ref.exl3 import CB_MUL1, dequant
    return dequant(torch.from_numpy(w.parts["trellis"].view()), torch.from_numpy(w.parts["suh"].view()),
                   torch.from_numpy(w.parts["svh"].view()), CB_MUL1).T.float()


def test_dense_weight_goes_down_the_chain():
    class D:
        fmt = "f16"
    assert B().linear(torch.zeros(1, 4), weight=D()) == "base-linear"
    assert B().lm_head(torch.zeros(1, 4), vocab=4, weight=D()) == "base-head"


def test_exl3_linear_cpu_fallback_matches_oracle():
    w = W("l.w", 128, 128)
    b = B()
    x = torch.randn(3, 128).half()
    y = b.linear(x, weight=w)
    r = x.float() @ ref(w).T
    assert (y.float() - r).norm() / r.norm() < 2e-3
    assert K.stats(b) == {"kernel": 0, "dense": 1}


def test_moe_grouped_by_expert_matches_dense():
    ws = {e: (W("g%d" % e, 128, 128, seed=e), W("u%d" % e, 128, 128, seed=10 + e), W("d%d" % e, 128, 128, seed=20 + e)) for e in range(3)}
    b = B()
    x = torch.randn(4, 128).half()
    sel = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]])
    w = torch.rand(4, 2)
    y = b.moe_experts(x, sel, w, act="silu", n_expert=3, expert=lambda e: ws[e])
    out = torch.zeros(4, 128)
    for t in range(4):
        for s in range(2):
            g, u, d = ws[int(sel[t, s])]
            h = torch.nn.functional.silu(x[t].float() @ ref(g).T) * (x[t].float() @ ref(u).T)
            out[t] += (h.half().float() @ ref(d).T) * w[t, s]
    assert (y.float() - out).norm() / out.norm() < 5e-3


def _hip_gpu():
    return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()


def _gate_lin(XL, *, mcg=False, mul1=False, K=3):
    lin = object.__new__(XL.LinearEXL3)
    lin.mcg, lin.mul1, lin.K = mcg, mul1, K
    return lin


@pytest.mark.parametrize("fam", [0, 1, 2])
def test_hip_gemv_rows_gate(monkeypatch, fam):
    """CPU: which row counts the HIP exl3_gemv takes. 3inst at K != 4: the RDNA dot kernel only (gfx12 = 1, gfx11.5 = 2), rows 1..8
    there, 9..16 on gfx11.5 (MR M = 16); mcg / mul1 / K == 4: 1..8 everywhere, 9..16 on gfx11.5. Kill flags restore the old rule."""
    from kyojin_core.engine.exl3_route import mr_max_rows
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    monkeypatch.setattr(G, "wmma_family", lambda ext, dev: fam)
    top = 16 if fam == 2 else 8
    plain, k4, mul1 = _gate_lin(XL), _gate_lin(XL, K=4), _gate_lin(XL, mul1=True)
    for rows in range(1, 18):
        assert plain._hip_gemv_rows_ok(None, "cuda", rows) == (fam in (1, 2) and rows <= top), (fam, rows)
        assert k4._hip_gemv_rows_ok(None, "cuda", rows) == (rows <= top), (fam, rows)
        assert mul1._hip_gemv_rows_ok(None, "cuda", rows) == (rows <= top), (fam, rows)
    assert not _gate_lin(XL, K=2.5)._hip_gemv_rows_ok(None, "cuda", 1)          # fractional 3inst never (half-K needs mul1)
    monkeypatch.setattr(XL.LinearEXL3, "knobs", XL.LinearEXL3.knobs._replace(gemv_3inst_mr=False))
    assert [r for r in range(1, 17) if plain._hip_gemv_rows_ok(None, "cuda", r)] == ([1] if fam else [])
    assert k4._hip_gemv_rows_ok(None, "cuda", 8)                                 # K == 4 keeps its rows
    monkeypatch.setattr(XL.LinearEXL3, "knobs", XL.LinearEXL3.knobs._replace(gemv_3inst_mr=True))
    monkeypatch.setattr(XL.LinearEXL3, "knobs", XL.LinearEXL3.knobs._replace(gemv_mr_max_rows=8))
    assert not any(lin._hip_gemv_rows_ok(None, "cuda", 9) for lin in (plain, k4, mul1))
    monkeypatch.setattr(XL.LinearEXL3, "knobs", XL.LinearEXL3.knobs._replace(gemv_3inst=False))
    assert not any(plain._hip_gemv_rows_ok(None, "cuda", r) for r in range(1, 17))
    assert [mr_max_rows(v) for v in (None, "", "4", "8", "12", "32")] == [16, 16, 8, 8, 12, 16]


def _exl3_lin(XL, bits, kin, nout, seed, cb=None):
    g = torch.Generator().manual_seed(seed)
    tr = torch.randint(-32768, 32767, (kin // 16, nout // 16, 16 * bits), generator=g, dtype=torch.int16).cuda()
    suh = torch.where(torch.rand(kin, generator=g) < 0.5, -1.0, 1.0).half().cuda()
    svh = (torch.rand(nout, generator=g) * 0.02 + 0.01).half().cuda()
    kw = {cb: torch.zeros(1, dtype=torch.int32).cuda()} if cb else {}
    return XL.LinearEXL3(None, kin, nout, suh=suh, svh=svh, trellis=tr, **kw), g


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_hip_gemv_3inst_matches_reconstruct(bits):
    """3inst (no mcg / mul1) trellis, rows 1..16: the RDNA dot GEMV (M == 1 and the split-K MR form, row tiles 2/3/4/8/16) gives the
    reconstruct + hgemm product, and every row count takes it (rows 9..16 on gfx11.5 only)"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    fam = G.wmma_family(XL.load_ext(), torch.device("cuda"))
    if fam not in (1, 2):
        pytest.skip("RDNA dot kernel only")
    lin, g = _exl3_lin(XL, bits, 2048, 1024, bits)
    taken = []
    orig = lin._gemv_launch
    lin._gemv_launch = lambda x2, *a: taken.append(x2.shape[0]) or orig(x2, *a)
    rows_set = (1, 2, 3, 4, 5, 7, 8, 9, 12, 16)
    for rows in rows_set:
        x = torch.randn(rows, 2048, generator=g).half().cuda()
        ref = lin.decoded(x, rows, torch.float32)
        got = lin.forward(x, out_dtype=torch.float32)
        assert ((got - ref).abs().max() / ref.abs().max()).item() < 1e-3, (bits, rows)
    assert taken == [r for r in rows_set if r <= (16 if fam == 2 else 8)]


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
@pytest.mark.parametrize("rows", [2, 5, 9, 16])
def test_hip_gemv_3inst_mr_matches_cpu_oracle(rows):
    """MR rows against the CPU dequant oracle (independent of the reconstruct kernel), fp16 out, distinct rows (a row tile that
    drops, repeats or mixes rows fails here)"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    from kyojin_core.ref.exl3 import CB_PLAIN, dequant
    fam = G.wmma_family(XL.load_ext(), torch.device("cuda"))
    if fam not in (1, 2) or (rows > 8 and fam != 2):
        pytest.skip("RDNA dot kernel rows")
    lin, g = _exl3_lin(XL, 3, 1024, 512, 100 + rows)
    w = dequant(lin.trellis.cpu(), lin.suh.cpu(), lin.svh.cpu(), CB_PLAIN).float()       # [kin, nout]
    x = torch.randn(rows, 1024, generator=g).half()
    ref = x.float() @ w
    y = lin.forward(x.cuda())
    assert y.dtype == torch.float16
    got = y.float().cpu()
    err = ((got - ref).abs().max(dim=1).values / ref.abs().max(dim=1).values)
    assert err.max().item() < 2e-3, err


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
@pytest.mark.parametrize("cb", ["mul1", "mcg"])
def test_hip_dec_gemv_r_shared_decode_is_bitwise(monkeypatch, cb):
    """exl3_dec_gemv_r: the shared-decode forms (EXL3_GEMV_R_DEC1 / RM6 / WIDE8, now default) are bit-identical to the per-row decode
    for rows 2..12 (9..12: two 6-row chunks), K 4 and 5"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    for bits in (4, 5):
        lin, g = _exl3_lin(XL, bits, 2048, 1024, bits, cb=cb)
        assert lin.dec_ok
        for rows in (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
            x = torch.randn(rows, 2048, generator=g).half().cuda()
            for k in ("EXL3_GEMV_R_DEC1", "EXL3_GEMV_R_RM6", "EXL3_GEMV_R_WIDE8"):
                monkeypatch.delenv(k, raising=False)
            new = lin.dec_gemv_r(x, rows, torch.float32).clone()
            monkeypatch.setenv("EXL3_GEMV_R_DEC1", "0")
            old = lin.dec_gemv_r(x, rows, torch.float32).clone()
            assert torch.equal(new, old), (cb, bits, rows)
            monkeypatch.delenv("EXL3_GEMV_R_DEC1")


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
@pytest.mark.parametrize("cb", [None, "mul1", "mcg"])
def test_hip_dec_rows_match_one_row(cb):
    """a verify pass (rows 2..8, exl3_dec_gemv_r) gives every row bitwise the output of that row decoded alone (exl3_dec_gemv, T = 1):
    both launches pick the same codebook form (folded or not)"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    for bits in (2, 3, 4, 5):
        lin, g = _exl3_lin(XL, bits, 2048, 1024, 10 + bits, cb=cb)
        if not lin.dec_ok:
            continue
        for rows in (2, 3, 4, 8):
            x = torch.randn(rows, 2048, generator=g).half().cuda()
            many = lin.forward(x, out_dtype=torch.float32).clone()
            for r in range(rows):
                one = lin.forward(x[r:r + 1].contiguous(), out_dtype=torch.float32)
                assert torch.equal(many[r], one[0]), (cb, bits, rows, r)


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
@pytest.mark.parametrize("cb", [None, "mul1", "mcg"])
@pytest.mark.parametrize("fold", ["1", "0"])
def test_hip_dec_gemv_r_rows_match_one_row_dec_gemv(monkeypatch, cb, fold):
    """every row of exl3_dec_gemv_r (rows 2..16: one chunk, 4/6/8-row chunks, two 6-row chunks) is bit-identical to its one-row
    exl3_dec_gemv: same ktw / kbs, same codebook form (EXL3_DEC_DENSE_FOLD folded mul1 or exact), same per-row accumulation"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    monkeypatch.setenv("EXL3_DEC_DENSE_FOLD", fold)
    for kin, nout in ((2048, 4096), (2560, 6144)):
        lin, g = _exl3_lin(XL, 4, kin, nout, 7, cb=cb)
        scratch, counters = G.dec_workspace(torch.device("cuda"))
        x = torch.randn(16, kin, generator=g).half().cuda()
        ref = torch.empty(16, nout, device="cuda")
        for r in range(16):
            lin.ext.exl3_dec_gemv(x[r:r + 1], lin.trellis, lin.suh, lin.svh, ref[r:r + 1], scratch, counters, float(lin.K), lin.cbk)
        for rows in range(2, 17):
            got = lin.dec_gemv_r(x[:rows].contiguous(), rows, torch.float32)
            assert torch.equal(got, ref[:rows]), (cb, fold, kin, nout, rows, (got - ref[:rows]).abs().max().item())


class _FakeDecExt:
    """dec_gemv_r overflows the scratch above `cap` rows (wide or not); y row r = 2 * x row r; records the launches"""
    def __init__(self, cap):
        self.cap, self.calls = cap, []

    def exl3_dec_gemv_r(self, x, tr, suh, svh, y, scratch, counters, K, mcg):
        if x.shape[0] > self.cap:
            raise RuntimeError("exl3_dec_gemv_r: scratch too small")
        assert x.is_contiguous() and y.is_contiguous()
        self.calls.append(("r", x.shape[0]))
        y.copy_(2 * x)

    def exl3_dec_gemv(self, x, tr, suh, svh, y, scratch, counters, K, mcg):
        self.calls.append(("1", x.shape[0]))
        y.copy_(2 * x)


@pytest.mark.parametrize("rows,cap,want", [(16, 8, [("r", 8), ("r", 8)]), (12, 4, [("r", 3)] * 4), (5, 2, [("r", 2), ("r", 1), ("r", 2)]),
                                            (3, 0, [("1", 1)] * 3)])
def test_dec_gemv_r_overflow_halves_rows(monkeypatch, rows, cap, want):
    """CPU, fake ext: rows whose partials overflow the wide scratch are halved until each chunk fits (one-row dec_gemv only at 1 row),
    every output row lands in its own slot"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    lin = object.__new__(XL.LinearEXL3)
    lin.ext, lin.trellis, lin.suh, lin.svh, lin.K, lin.cbk, lin.bias = _FakeDecExt(cap), None, None, None, 4, 0, None
    lin.in_features = lin.out_features = 8
    lin.default_out_dtype = torch.float32
    monkeypatch.setattr(G, "dec_workspace", lambda dev: (torch.zeros(1), torch.zeros(1)))
    monkeypatch.setattr(G, "wide_scratch", lambda dev: torch.zeros(1))
    x = torch.randn(rows, 8)
    y = lin.dec_gemv_r(x, rows, torch.float32)
    assert torch.equal(y, 2 * x)
    assert lin.ext.calls == want


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
def test_hip_dec_gemv_r_overflow_split_is_bitwise(monkeypatch):
    """the scratch-overflow row halving (lm_head-sized partials) on the real kernel: with a scratch sized for ~4 rows, 16 rows come out
    bit-identical to 16 one-row dec_gemv launches"""
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    lin, g = _exl3_lin(XL, 4, 2048, 4096, 9, cb="mul1")
    scratch, counters = G.dec_workspace(torch.device("cuda"))
    x = torch.randn(16, 2048, generator=g).half().cuda()
    ref = torch.empty(16, 4096, device="cuda")
    for r in range(16):
        lin.ext.exl3_dec_gemv(x[r:r + 1], lin.trellis, lin.suh, lin.svh, ref[r:r + 1], scratch, counters, float(lin.K), lin.cbk)
    need = 256
    while True:                                                    # smallest power-of-two scratch one row fits in
        try:
            lin.ext.exl3_dec_gemv_r(x[:1], lin.trellis, lin.suh, lin.svh, torch.empty(1, 4096, device="cuda"),
                                    torch.zeros(need, device="cuda"), counters, float(lin.K), lin.cbk)
            break
        except RuntimeError as e:
            assert "scratch too small" in str(e)
            need *= 2
    small = torch.zeros(4 * need, device="cuda")
    monkeypatch.setattr(G, "dec_workspace", lambda dev: (small, counters))
    monkeypatch.setattr(G, "wide_scratch", lambda dev: small)
    got = lin.dec_gemv_r(x, 16, torch.float32)
    assert torch.equal(got, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
@pytest.mark.parametrize("rows", [1, 4, 300])
def test_served_exl3_linear_with_and_without_bias(rows):
    """the served binding builds LinearEXL3 with bias= whatever the pack holds (None included: every EXL3 pack failed to load on CUDA when the
    argument was gone); a stored bias is added once, in the output's own dtype"""
    from kyojin_core.ext import exl3_linear as XL
    plain, g = _exl3_lin(XL, 4, 512, 512, 7, "mul1")
    kw = dict(suh=plain.suh, svh=plain.svh, trellis=plain.trellis, mul1=torch.zeros(1).cuda())
    bias = torch.randn(512, generator=g).cuda()
    x = (torch.randn(rows, 512, generator=g) * 0.5).half().cuda()
    want = plain.forward(x)
    assert torch.equal(XL.LinearEXL3(None, 512, 512, bias=None, **kw).forward(x), want)
    got = XL.LinearEXL3(None, 512, 512, bias=bias, **kw).forward(x)
    assert got.dtype == want.dtype and torch.equal(got, want + bias.half())


def test_every_head_row_asks_the_product_for_fp32():
    """the logits leave the product in fp32 (CUDA: its error-feedback pass) at every row count, whatever dtype the hidden rows have: a verify pass of drafts
    has the logits of the one-row steps"""
    from types import SimpleNamespace as NS
    from kyojin_core.graph import exl3_block as XB
    seen = []

    def forward(x, params, dt):
        seen.append((tuple(x.shape), x.dtype, dt))
        return torch.zeros(x.shape[0], 32, dtype=dt)
    op = NS(inner=NS(forward=forward), group=None, err=None)
    ek = NS(caps=NS(on_accel=lambda x: True), _state=lambda o: {"kernel": 0, "fallback": 0}, _op=lambda o, w: lambda x, st, wide=False: XB.run_op(XB.get_ops("torch"), op, x, st, wide),
            _head_epilogue=lambda y, v, s: y[:, :v].float())
    owner = NS()
    for rows in (1, 2, 8):
        y = XB.lm_head(ek, owner, torch.ones(rows, 16, dtype=torch.bfloat16), 30, 0.0, NS(name="h"))
        assert y.shape == (rows, 30) and y.dtype == torch.float32
        assert seen.pop() == ((rows, 16), torch.float16, torch.float32)


@pytest.mark.parametrize("rows", [1, 2, 8])
def test_the_stored_head_asks_for_fp32_at_every_row_count(rows):
    """the same rule on the head port of the gdn / kda family (cuda/blocks_exl3_gdn_kda.StoredHead)"""
    from types import SimpleNamespace as NS
    from kyojin_core.backends.cuda.blocks_exl3_gdn_kda import StoredHead
    asked = []

    def lin(x, out_dtype=None):
        asked.append((tuple(x.shape), out_dtype))
        return torch.zeros(x.shape[0], 12, dtype=out_dtype or x.dtype)

    class OnCard(torch.Tensor):          # the port's device branch without a card
        is_cuda = property(lambda self: True)

    x = torch.zeros(rows, 16, dtype=torch.float16).as_subclass(OnCard)
    y = StoredHead(NS(L=lambda w: lin)).product(NS(x=x, weight=NS(fmt="exl3", name="h")))
    assert asked == [((rows, 16), torch.float32)] and y.shape == (rows, 12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
@pytest.mark.parametrize("bits", [2, 3, 4, 5])
def test_one_row_in_fp32_has_the_precision_of_fp16_activations(bits):
    """a hidden row with a few massive values, as real ones have: the fp32 result of one row is within the rounding of fp16 activations (eleven bits) and of the
    fp16 weight, for every trellis the int8 kernel takes"""
    from collections import defaultdict
    nout, kin = 4096, 2048
    g = torch.Generator().manual_seed(bits)
    parts = {"trellis": torch.randint(-30000, 30000, (kin // 16, nout // 16, 16 * bits), generator=g, dtype=torch.int16).cuda(),
             "suh": torch.where(torch.rand(kin, generator=g) < 0.5, -1.0, 1.0).half().cuda(), "svh": torch.where(torch.rand(nout, generator=g) < 0.5, -1.0, 1.0).half().cuda(),
             "mul1": torch.zeros(1, dtype=torch.int32)}
    op = K.Exl3Op(parts, nout, kin, "h", torch.device("cuda"))
    assert op.inner is not None, op.err
    x = torch.randn(1, kin, generator=g)
    x[0, ::500] *= 60
    x = x.half().cuda()
    y = op(x, defaultdict(int), True)
    want = x.double() @ op.dense().double().T
    assert y.dtype == torch.float32
    assert float((y.double() - want).norm() / want.norm()) < 4 * 2.0 ** -11


@pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")
@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6])
def test_hip_3inst_siblings_share_one_dec_launch(bits):
    """3inst linears of one input: alone on exl3_gemv, as a group one exl3_dec_gemv launch that gives the reconstructed products"""
    from kyojin_core.backends import linear_merge as LM
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import linear_merge_plan as LP
    ext = XL.load_ext()
    if getattr(ext, "dec_gemv_books", 2) < 3:
        pytest.skip("ext without the 3inst dense decode")
    inn = [_exl3_lin(XL, bits, 2048, n, bits + i)[0] for i, n in enumerate((4096, 512, 512))]
    if not inn[0].dec_group:
        pytest.skip("no dense decode GEMV on this card")
    assert not any(i.dec_ok for i in inn)
    ops = [type("Op", (), {"inner": i})() for i in inn]
    (group, hint), = LP.plan_groups([(o, LP.desc_of_op(o)) for o in ops])
    assert group == ops
    x = torch.randn(1, 2048, generator=torch.Generator("cuda").manual_seed(bits), device="cuda").half()
    for i, y in zip(inn, LM.DecLaunch(inn, hint).launch(x, 1)):
        ref = i.decoded(x, 1, torch.float32)
        assert ((y.float() - ref).abs().max() / ref.abs().max()).item() < 1e-3
