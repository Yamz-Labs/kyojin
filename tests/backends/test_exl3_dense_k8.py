"""EXL3 K = 8 (mul1) dense linears on the gfx11.5 decode GEMV: one row runs exl3_dec_gemv (kb2 16), 2..8 rows run exl3_dec_gemv_r
(4-row chunks). K = 8 used to fall to reconstruct + hgemm (a full fp16 weight written and re-read per call)."""
import pytest

torch = pytest.importorskip("torch")


def _hip_gpu():
    return torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))


pytestmark = pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")

SHAPES = ((2048, 8192), (4096, 2048), (2048, 512), (512, 2048), (2048, 640))


def _lin(XL, kin, nout, seed, cb="mul1", bits=8):
    g = torch.Generator().manual_seed(seed)
    tr = torch.randint(-32768, 32767, (kin // 16, nout // 16, 16 * bits), generator=g, dtype=torch.int16).cuda()
    suh = torch.where(torch.rand(kin, generator=g) < 0.5, -1.0, 1.0).half().cuda()
    svh = (torch.rand(nout, generator=g) * 0.02 + 0.01).half().cuda()
    kw = {cb: torch.zeros(1, dtype=torch.int32).cuda()}
    return XL.LinearEXL3(None, kin, nout, suh=suh, svh=svh, trellis=tr, **kw), g


def _xl():
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    return XL


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("kin,nout", SHAPES)
def test_k8_one_row_takes_dec_and_matches_reconstruct(kin, nout):
    XL = _xl()
    lin, g = _lin(XL, kin, nout, kin + nout)
    assert lin.dec_ok
    for r in range(3):
        x = (torch.randn(1, kin, generator=g) * 0.5).half().cuda()
        calls = []
        orig = lin.dec_gemv
        lin.dec_gemv = lambda *a, _o=orig: calls.append(1) or _o(*a)
        got = lin.forward(x, out_dtype=torch.float16)
        lin.dec_gemv = orig
        assert calls == [1]
        ref = lin.decoded(x, 1, torch.float16)
        assert _rel(got, ref) < 3e-3, (kin, nout, _rel(got, ref))


def test_k8_matches_cpu_oracle():
    """independent of the reconstruct kernel: the CPU dequant oracle (kyojin_core.ref.exl3)"""
    from kyojin_core.ref.exl3 import CB_MUL1, dequant
    XL = _xl()
    lin, g = _lin(XL, 1024, 512, 5)
    w = dequant(lin.trellis.cpu(), lin.suh.cpu(), lin.svh.cpu(), CB_MUL1).float()          # [kin, nout]
    x = (torch.randn(1, 1024, generator=g) * 0.5).half()
    got = lin.forward(x.cuda(), out_dtype=torch.float32).cpu()
    assert _rel(got, x.float() @ w) < 3e-3


def test_k8_mutant_wrong_weights_fail_the_tolerance():
    """the tolerance is not vacuous: the same product against a reference built from a sign-flipped suh is far outside it"""
    XL = _xl()
    lin, g = _lin(XL, 2048, 512, 9)
    x = (torch.randn(1, 2048, generator=g) * 0.5).half().cuda()
    got = lin.forward(x, out_dtype=torch.float16)
    bad, _ = _lin(XL, 2048, 512, 9)
    bad.suh = bad.suh.clone()
    bad.suh[::2] *= -1
    assert _rel(got, bad.decoded(x, 1, torch.float16)) > 0.1


@pytest.mark.parametrize("rows", [2, 4, 5, 6, 8, 9, 12, 16, 32])
def test_k8_rows_take_dec_gemv_r_bitwise_r_invariant(rows):
    """rows 2..8 are served by exl3_dec_gemv_r (more rows: the few-row product); at every count up to 32 it matches reconstruct, and every row is bit-identical to the 2-row
    launch of the same x rows (the verify window must not change a row's logits with its length); rows are independent"""
    XL = _xl()
    lin, g = _lin(XL, 2048, 512, 11)
    x = (torch.randn(rows, 2048, generator=g) * 0.5).half().cuda()
    calls = []
    orig = lin.dec_gemv_r
    lin.dec_gemv_r = lambda *a, _o=orig: calls.append(a[1]) or _o(*a)
    got = lin.forward(x, out_dtype=torch.float32)
    lin.dec_gemv_r = orig
    assert calls == ([rows] if rows <= 8 else [])
    if rows > 8:
        assert lin.route(rows, None, x.device) == "few" and _rel(got, orig(x, rows, torch.float32)) < 3e-3
        got = orig(x, rows, torch.float32)
    assert _rel(got, lin.decoded(x, rows, torch.float32)) < 3e-3
    two = orig(x[:2].contiguous(), 2, torch.float32)
    assert torch.equal(got[:2], two)
    assert torch.equal(orig(x.flip(0).contiguous(), rows, torch.float32), got.flip(0))       # a row mixed with another one fails here


@pytest.mark.parametrize("nout", [512, 640, 1024, 2048, 4096, 8192])
@pytest.mark.parametrize("rows", [2, 5, 8, 16])
def test_k8_row_launch_matches_the_one_row_launch_bitwise(nout, rows):
    """a verify row must equal the token decoded alone: the one-row GEMV and the row kernels take the same K8 launch split (k blocks per strip),
    on shapes that split differently (1..2 strips split along k, wide ones keep the default)"""
    XL = _xl()
    lin, g = _lin(XL, 2048, nout, 30 + nout // 128)
    x = (torch.randn(rows, 2048, generator=g) * 0.5).half().cuda()
    got = lin.forward(x, out_dtype=torch.float16) if rows <= 8 else lin.dec_gemv_r(x, rows, torch.float16)
    for r in (0, rows - 1):
        assert torch.equal(got[r:r + 1], lin.forward(x[r:r + 1].contiguous(), out_dtype=torch.float16))


def test_k8_rows_mutant_wrong_weights_fail_the_tolerance():
    XL = _xl()
    lin, g = _lin(XL, 2048, 512, 9)
    x = (torch.randn(5, 2048, generator=g) * 0.5).half().cuda()
    got = lin.forward(x, out_dtype=torch.float16)
    bad, _ = _lin(XL, 2048, 512, 9)
    bad.suh = bad.suh.clone()
    bad.suh[::2] *= -1
    assert _rel(got, bad.decoded(x, 5, torch.float16)) > 0.1


def test_k8_other_codebooks_stay_off_dec():
    XL = _xl()
    lin, _ = _lin(XL, 2048, 512, 13, cb="mcg")
    assert not lin.dec_ok


def test_k8_merged_launch_is_bitwise_the_single_calls():
    """backends/linear_merge groups K8 siblings (shared gate/up, q/k/v ...) with the planner (hint and no-hint): every group must give the single dec_gemv bits.
    The N = 640 member splits its k axis differently from the N = 512 ones (K8 launch split), so the planner must not group it with them."""
    from types import SimpleNamespace as NS
    from kyojin_core.backends import linear_merge as LM
    from kyojin_core.graph import linear_merge_plan as LP
    XL = _xl()
    lins = [_lin(XL, 2048, n, 20 + i)[0] for i, n in enumerate((512, 512, 512, 640))]
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(1, 2048, generator=g) * 0.5).half().cuda()
    ref = {id(l): l.forward(x, out_dtype=torch.float16) for l in lins}
    ops = [NS(inner=l) for l in lins]
    descs = [LP.Desc(2048, l.out_features, 16, False, True) for l in lins]
    for hint in (True, False):
        groups = LP.plan_groups(list(zip(ops, descs)), exact_mode=True, hint=hint)
        assert groups or not hint, "the N = 512 siblings must group when the ext takes strips_hint (without it their summed strips pick another split: kept alone)"
        for objs, h in groups:
            assert lins[3] not in [o.inner for o in objs]
            for o, out in zip(objs, LM.DecLaunch([o.inner for o in objs], h).launch(x, 1)):
                assert torch.equal(out, ref[id(o.inner)])
