"""Q8_0 prefill in NN layout: the transposed Triton dequant gives the ext's weight values exactly (GPU), linear() takes it exactly when the
build's caps say so and the GEMM is in the measured win range, and NN and TN give the same result on the single and row-tiled paths (CPU)."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import caps as C  # noqa: E402
from kyojin_core.backends import foreign_quant_kernels as FQ  # noqa: E402


def _q8_raw(n, k, seed):
    r = np.random.default_rng(seed).integers(-127, 127, size=(n, k // 32, 34)).astype(np.int8).view(np.uint8)
    r[:, :, :2] = np.frombuffer(np.float16(0.0123).tobytes(), np.uint8)
    return r


def _deq(packed):
    """reference Q8_0 dequant [N, K/32, 34] -> [N, K] fp16 (fp32 scale x int8, one rounding)"""
    s = packed[..., :2].contiguous().view(torch.float16).float()
    q = packed[..., 2:].contiguous().view(torch.int8).float()
    return (s * q).half().reshape(packed.shape[0], -1)


class W:
    fmt = "q8_0"

    def __init__(self, n, k, seed=0):
        self.shape, self.raw = (n, k), _q8_raw(n, k, seed).reshape(-1)

    def view(self):
        return self.raw


class FakeExt:
    def fq_dequant_q8_0(self, sub, w16):
        w16.copy_(_deq(sub))

    def hgemm_recon(self, a, b, c):
        c.copy_((a.float() @ b.float()).to(c.dtype))


def _fake_t(packed, out):
    out.copy_(_deq(packed).t())
    return out


def _caps(nn):
    return lambda dev, torch_mod=None: SimpleNamespace(nn_prefill_gemm=nn, matrix_unit="")


def test_route_needs_caps_q8_size_and_untuned(monkeypatch):
    pytest.importorskip("triton")
    from kyojin_core.backends import gemm_tune as GT
    monkeypatch.setattr(C, "of", _caps(True))
    tuned = set()
    monkeypatch.setattr(GT, "tuned_tn", lambda n, m, k: (n, m, k) in tuned)
    dev, m, n, k = torch.device("cpu"), FQ.NN_Q8_MIN_M, FQ.NN_Q8_MIN_N, FQ.NN_Q8_MIN_K
    assert FQ._dequant_t_route("q8_0", dev, m, n, k) is not None
    assert FQ._dequant_t_route("q8_0", dev, m - 1, n, k) is None
    assert FQ._dequant_t_route("q8_0", dev, m, n - 1, k) is None
    assert FQ._dequant_t_route("q8_0", dev, m, n, k - 32) is None
    assert FQ._dequant_t_route("q4_k", dev, m, n, k) is None
    tuned.add((n, m, k))                                         # the TunableOp file holds this exact TN shape: it keeps TN
    assert FQ._dequant_t_route("q8_0", dev, m, n, k) is None
    assert FQ._dequant_t_route("q8_0", dev, m + 128, n, k) is not None
    big = FQ.DEQUANT_TILE_N * 2                                   # row-tiled weight: the TN GEMMs run at N = DEQUANT_TILE_N
    tuned.add((FQ.DEQUANT_TILE_N, m, k))
    assert FQ._dequant_t_route("q8_0", dev, m, big, k) is None
    monkeypatch.setattr(C, "of", _caps(False))
    assert FQ._dequant_t_route("q8_0", dev, m + 128, n, k) is None


def test_tuned_shapes_parse(tmp_path, monkeypatch):
    from kyojin_core.backends import gemm_tune as GT
    f = tmp_path / "t.csv"
    f.write_text("Validator,PT_VERSION,2.12.0\nGemmTunableOp_Half_TN,tn_3072_2048_8192_ld_8192_8192_3072,Gemm_Hipblaslt_1,2.6\n"
                 "GemmTunableOp_Half_NN,nn_512_2048_512_ld_512_512_512,Gemm_Hipblaslt_2,0.1\nGemmTunableOp_Float_TN,tn_1_2_3_ld_3_3_1,x,1\n")
    assert GT._tuned_shapes(str(f)) == frozenset({(3072, 2048, 8192)})
    assert GT._tuned_shapes(str(tmp_path / "missing.csv")) == frozenset()
    monkeypatch.setitem(GT._state, "on", True)
    monkeypatch.setitem(GT._state, "shapes", None)
    monkeypatch.setattr(GT, "cache_path", lambda: str(f))
    assert GT.tuned_tn(3072, 2048, 8192) and not GT.tuned_tn(3072, 3712, 8192)
    monkeypatch.setenv("KYOJIN_TUNABLEOP", "0")                   # lookup off -> nothing is tuned
    assert not GT.tuned_tn(3072, 2048, 8192)


def test_rocm_profile_only():
    assert C._TORCH_GPU_AMD.nn_prefill_gemm
    assert not (C._TORCH_GPU_NV.nn_prefill_gemm or C._TORCH_CPU.nn_prefill_gemm or C._TORCH_CPU_AMD.nn_prefill_gemm)


@pytest.mark.parametrize("n,tile", [(96, None), (160, 64)])
def test_linear_nn_equals_tn(monkeypatch, n, tile):
    monkeypatch.setattr(FQ, "_ext", lambda: FakeExt())
    if tile:
        monkeypatch.setattr(FQ, "DEQUANT_TILE_N", tile)          # row-tiled path: 64 + 64 + 32 rows
    lin = {"n": 0}
    real = FQ._tn_gemm
    monkeypatch.setattr(FQ, "_tn_gemm", lambda *a, **kw: lin.__setitem__("n", lin["n"] + 1) or real(*a, **kw))
    k, m = 256, 40
    x = (torch.randn(m, k, generator=torch.Generator().manual_seed(1)) * 0.1).half()
    monkeypatch.setattr(FQ, "_dequant_t_route", lambda fmt, dev, M, N, K: None)
    tn = FQ.linear(SimpleNamespace(), x, W(n, k))
    n_tn = lin["n"]
    monkeypatch.setattr(FQ, "_dequant_t_route", lambda fmt, dev, M, N, K: _fake_t)
    nn = FQ.linear(SimpleNamespace(), x, W(n, k))
    assert n_tn >= 1 and lin["n"] == n_tn                        # the NN route makes no F.linear (TN) call
    assert nn.shape == tn.shape == (m, n)
    torch.testing.assert_close(nn.float(), tn.float(), rtol=2e-3, atol=2e-3)


def test_measured_pick_wins_over_the_static_rule(monkeypatch):
    from kyojin_core import tune
    monkeypatch.setattr(C, "of", _caps(True))
    monkeypatch.setattr(FQ, "_dequant_t_kernel", lambda fmt: _fake_t if fmt == "q8_0" else None)
    monkeypatch.setattr(FQ, "_dequant_t_route", lambda fmt, dev, M, N, K: _fake_t if fmt == "q8_0" else None)   # static rule: NN
    seen = []
    pick = {"v": None}
    monkeypatch.setattr(tune, "lookup", lambda dev, op, key: seen.append(key) or pick["v"])
    dev = torch.device("cpu")
    assert FQ._gemm_route("q8_0", dev, 600, 2048, 8192) == ("nn", _fake_t)               # unmeasured: static rule
    for v, want in (("tn", ("tn", None)), ("pad", ("pad", None)), ("nn", ("nn", _fake_t))):
        pick["v"] = v
        assert FQ._gemm_route("q8_0", dev, 600, 2048, 8192) == want
    assert seen[-1] == ("q8_0", 2048, 8192, 640)
    pick["v"] = "dt"
    monkeypatch.setattr(FQ, "_has_dense_hgemm", lambda: True)
    assert FQ._gemm_route("q8_0", dev, 600, 2048, 8192) == ("dt", _fake_t)
    monkeypatch.setattr(FQ, "_has_dense_hgemm", lambda: False)                          # measured elsewhere, no ext GEMM here: torch NN
    assert FQ._gemm_route("q8_0", dev, 600, 2048, 8192) == ("nn", _fake_t)
    FQ._gemm_route("q8_0", dev, 600, FQ.DEQUANT_TILE_N * 2, 8192)
    assert seen[-1] == ("q8_0", FQ.DEQUANT_TILE_N, 8192, 640)                            # keyed on the GEMM's N tile
    n0 = len(seen)
    assert FQ._gemm_route("q4_k", dev, 600, 2048, 8192) == ("tn", None) and len(seen) == n0   # q4_k: static rule, tuner not asked
    monkeypatch.setattr(C, "of", _caps(False))
    pick["v"] = "pad"
    assert FQ._gemm_route("q8_0", dev, 600, 2048, 8192) == ("nn", _fake_t) and len(seen) == n0   # caps off: tuner never asked


def test_tunableop_tuned_row_count_has_its_own_key(monkeypatch):
    """a row count whose TN shape the TunableOp file holds never takes the bucket's pick (timed against the untuned TN of the mid M):
    it looks up its exact-M 'tuned' key, and keeps the tuned TN while that key is unmeasured"""
    from kyojin_core import tune
    from kyojin_core.backends import gemm_tune as GT
    monkeypatch.setattr(C, "of", _caps(True))
    monkeypatch.setattr(FQ, "_dequant_t_kernel", lambda fmt: _fake_t if fmt == "q8_0" else None)
    monkeypatch.setattr(FQ, "_has_dense_hgemm", lambda: True)
    monkeypatch.setattr(GT, "tuned_tn", lambda n, m, k: (n, m, k) == (2048, 4096, 8192))
    store: dict = {("q8_0", 2048, 8192, 4096): "dt"}                                    # the bucket key measured 'dt'
    seen = []
    monkeypatch.setattr(tune, "lookup", lambda dev, op, key: seen.append(key) or store.get(key))
    dev = torch.device("cpu")
    assert FQ._gemm_route("q8_0", dev, 4096, 2048, 8192) == ("tn", None)                 # tuned shape, unmeasured: the tuned TN
    assert seen[-1] == ("q8_0", 2048, 8192, 4096, "tuned")
    store[("q8_0", 2048, 8192, 4096, "tuned")] = "dt"                                   # measured at its exact M against the tuned TN
    assert FQ._gemm_route("q8_0", dev, 4096, 2048, 8192) == ("dt", _fake_t)
    assert FQ._gemm_route("q8_0", dev, 4000, 2048, 8192) == ("dt", _fake_t)              # same bucket, untuned row count: bucket key
    assert seen[-1] == ("q8_0", 2048, 8192, 4096)


def test_route_op_times_a_tuned_key_at_its_exact_rows():
    op = FQ._route_op(torch.device("cpu"))
    assert op.make_inputs(("q8_0", 64, 64, 4096, "tuned"))[1].shape[0] == 4096
    assert op.make_inputs(("q8_0", 64, 64, 4096))[1].shape[0] == 4096 - FQ.ROUTE_BUCKET // 2


def test_route_op_variants_include_their_dequant_and_agree(monkeypatch, tmp_path):
    from kyojin_core.tune import Store, Tuner
    from kyojin_core.backends.torch_tune_hooks import TorchBackend
    monkeypatch.setattr(FQ, "_ext", lambda: FakeExt())
    calls = []
    monkeypatch.setattr(FQ, "_dequant_t_kernel", lambda fmt: (lambda p, out: calls.append(out.shape) or _fake_t(p, out)))
    monkeypatch.setattr(FQ, "_ROUTE_OPS", {})
    monkeypatch.setattr(FQ, "_has_dense_hgemm", lambda: True)
    dev = torch.device("cpu")
    op = FQ._route_op(dev)
    packed, x, mb = op.make_inputs(("q8_0", 96, 256, 128))
    assert packed.shape == (96, 8, 34) and x.shape == (64, 256) and mb == 128
    ref = op.variants["tn"](packed, x, mb)
    torch.testing.assert_close(ref.float(), (x.float() @ _deq(packed).float().t()), rtol=2e-2, atol=2e-2)
    be = TorchBackend("cpu")
    ent = Tuner(be, Store(be.validators(), dir=str(tmp_path), seed_dir=""), mode="first", reps=1, warm=0).tune(op, ("q8_0", 96, 256, 128))
    assert set(ent["ms"]) == {"tn", "pad", "nn", "dt"} and not ent["invalid"] and (256, 96) in calls   # nn / dt timed with the [K, N] dequant
    assert op.margin > 0 and "pad" not in op.applicable(("q8_0", 96, 256, 64))
    monkeypatch.setattr(FQ, "_has_dense_hgemm", lambda: False)
    assert "dt" not in op.applicable(("q8_0", 96, 256, 128))


@pytest.mark.parametrize("n,tile", [(96, None), (160, 64)])
def test_linear_pad_equals_tn_and_runs_at_the_bucket(monkeypatch, n, tile):
    monkeypatch.setattr(FQ, "_ext", lambda: FakeExt())
    if tile:
        monkeypatch.setattr(FQ, "DEQUANT_TILE_N", tile)
    rows = []
    real = FQ._tn_gemm
    monkeypatch.setattr(FQ, "_tn_gemm", lambda a, *r, **kw: rows.append(a.shape[0]) or real(a, *r, **kw))
    k, m = 256, 40
    x = (torch.randn(m, k, generator=torch.Generator().manual_seed(2)) * 0.1).half()
    monkeypatch.setattr(FQ, "_gemm_route", lambda fmt, dev, M, N, K: ("tn", None))
    tn = FQ.linear(SimpleNamespace(), x, W(n, k))
    assert set(rows) == {m}
    rows.clear()
    monkeypatch.setattr(FQ, "_gemm_route", lambda fmt, dev, M, N, K: ("pad", None))
    pad = FQ.linear(SimpleNamespace(), x, W(n, k))
    assert set(rows) == {128} and pad.shape == tn.shape == (m, n)
    torch.testing.assert_close(pad.float(), tn.float(), rtol=1e-3, atol=1e-3)


gpu = pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)), reason="ROCm GPU")


@gpu
@pytest.mark.parametrize("n,k", [(3072, 8192), (1000, 3072), (64, 96 * 32)])
def test_triton_dequant_t_exact(n, k):
    from kyojin_core.backends import fastops_triton as FT
    packed = torch.from_numpy(_q8_raw(n, k, n)).cuda().contiguous()
    ref = torch.empty((n, k), dtype=torch.float16, device="cuda")
    FQ._ext().fq_dequant_q8_0(packed, ref)
    got = FT.fq_dequant_q8_0_t(packed, torch.empty((k, n), dtype=torch.float16, device="cuda"))
    assert torch.equal(got, ref.t().contiguous())


@gpu
def test_linear_gpu_nn_matches_tn(monkeypatch):
    w, x = W(2048, 8192, 3), (torch.randn(600, 8192, device="cuda") * 0.1).half()
    monkeypatch.setattr(FQ, "_dequant_t_route", lambda fmt, dev, M, N, K: None)
    tn = FQ.linear(SimpleNamespace(), x, w)
    monkeypatch.undo()
    assert FQ._dequant_t_route("q8_0", x.device, 600, 2048, 8192) is not None
    nn = FQ.linear(SimpleNamespace(), x, w)
    torch.testing.assert_close(nn.float(), tn.float(), rtol=1e-2, atol=3e-2)


@pytest.mark.parametrize("n,tile", [(96, None), (160, 64)])
def test_linear_dt_equals_tn(monkeypatch, n, tile):
    monkeypatch.setattr(FQ, "_ext", lambda: FakeExt())
    if tile:
        monkeypatch.setattr(FQ, "DEQUANT_TILE_N", tile)
    k, m = 256, 40
    x = (torch.randn(m, k, generator=torch.Generator().manual_seed(4)) * 0.1).half()
    monkeypatch.setattr(FQ, "_gemm_route", lambda fmt, dev, M, N, K: ("tn", None))
    tn = FQ.linear(SimpleNamespace(), x, W(n, k))
    used = []
    monkeypatch.setattr(FakeExt, "hgemm_recon", lambda self, a, b, c: used.append(b.shape) or c.copy_((a.float() @ b.float()).half()))
    monkeypatch.setattr(FQ, "_gemm_route", lambda fmt, dev, M, N, K: ("dt", _fake_t))
    dt = FQ.linear(SimpleNamespace(), x, W(n, k))
    assert used and all(s[0] == k for s in used) and dt.shape == (m, n)
    torch.testing.assert_close(dt.float(), tn.float(), rtol=2e-3, atol=2e-3)


def test_request_path_never_times_and_idle_tunes_only_when_no_request(monkeypatch, tmp_path):
    import threading
    from kyojin_core import tune
    from kyojin_core.server import gemm_idle
    from kyojin_core.tune import core
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("KYOJIN_DETERMINISTIC", raising=False)
    monkeypatch.setattr(tune, "_PROC", {})
    monkeypatch.setattr(tune, "_TUNERS", [])
    monkeypatch.setattr(FQ, "_ROUTE_OPS", {})
    monkeypatch.setattr(C, "of", _caps(True))
    monkeypatch.setattr(FQ, "_ext", lambda: FakeExt())
    monkeypatch.setattr(FQ, "_dequant_t_kernel", lambda fmt: _fake_t)
    monkeypatch.setattr(FQ, "_dequant_t_route", lambda fmt, dev, M, N, K: None)
    import kyojin_core.ext as kext
    monkeypatch.setattr(kext, "_EXT", None, raising=False)
    timed, built = [], []
    real_measure, real_synth = core.measure, FQ._q8_synth
    monkeypatch.setattr(core, "measure", lambda *a, **k: timed.append(1) or real_measure(*a, **k))
    monkeypatch.setattr(FQ, "_q8_synth", lambda *a, **k: built.append(1) or real_synth(*a, **k))
    dev = torch.device("cpu")
    x = (torch.randn(40, 256, generator=torch.Generator().manual_seed(3)) * 0.1).half()
    y = FQ.linear(SimpleNamespace(), x, W(96, 256))                       # request path: unknown key -> static route, queued
    assert y.shape == (40, 96) and timed == [] and built == [] and gemm_idle.pending() == 1
    cv = threading.Condition()
    with cv:
        gemm_idle.idle_wait(cv, lambda: True, 0.01)                         # a request in flight: the idle step tunes nothing
    assert timed == [] and gemm_idle.pending() == 1
    tune.process_tuner(dev).reps, tune.process_tuner(dev).warm = 1, 0
    with cv:
        gemm_idle.idle_wait(cv, lambda: False, 0.01)                        # idle: one key tuned
    assert timed and gemm_idle.pending() == 0
    n = len(timed)
    FQ.linear(SimpleNamespace(), x, W(96, 256))                             # measured now: the pick applies, still no timing
    assert len(timed) == n and FQ._gemm_route("q8_0", dev, 40, 96, 256)[0] in ("tn", "pad", "nn", "dt")
    assert os.path.isfile(tmp_path / "kyojin" / "tune" / "fq_q8_0_prefill_b128.json")
