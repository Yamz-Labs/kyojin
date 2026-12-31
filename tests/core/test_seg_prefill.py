"""Many-row prefill kernel of the shared-KV row attention (backends/triton_seg_prefill.py, hooked in triton_attn_rows.attn_rows for T >= 64 rows of
one key set): fp64 reference parity. CPU through the numpy Triton shim (kernel logic:
masks, union key range, sink start, ragged row tiles, output strides), plus a GPU run at absorbed-MLA shapes when a real Triton device exists."""
import contextlib
import math
import sys
import types

import pytest

torch = pytest.importorskip("torch")
from tests.tq import triton_shim

pytestmark = pytest.mark.filterwarnings("ignore")


_SHIMMED = triton_shim.SHIMMED_ROWS
_is_shim = triton_shim.is_shim
shim_rows = triton_shim.shim_rows                                     # moved to tests/tq/triton_shim.py (shared with the ernie55 tests)


@pytest.fixture(scope="module")
def ta():
    with shim_rows() as m:
        real = m._seg_pf.device_ok
        m.real_device_ok = real
        m._seg_pf.device_ok = lambda q, K: True             # CPU tensors through the numpy shim (ok() requires a GPU in production)
        yield m
        m._seg_pf.device_ok = real


def ref(q, K, lo, hi, scale, sink, da, mask=None):
    T, H, _ = q.shape
    out = torch.zeros(T, H, da, dtype=torch.float64)
    for t in range(T):
        keys = torch.arange(int(lo[t]), int(hi[t]))
        if mask is not None:
            keys = keys[mask[t, keys].bool()]
        if len(keys) == 0:                                  # no visible key: zeros (the sink alone weighs no value)
            continue
        Kt = K[keys].double()
        s = q[t].double() @ Kt.T * scale
        if sink is not None:
            s = torch.cat([s, sink.double().view(H, 1)], -1)
        p = torch.softmax(s, -1)
        out[t] = (p[:, :-1] if sink is not None else p) @ Kt[:, :da]
    return out


def case(T, n, H, da, dr, W, seed=0, qdt=torch.float16):
    g = torch.Generator().manual_seed(seed)
    q = (torch.randn(T, H, da + dr, generator=g) * 0.5).to(qdt)
    K = (torch.randn(n + T, da + dr, generator=g) * 0.5).half()
    sink = torch.randn(H, generator=g)
    ar = torch.arange(T, dtype=torch.int32)
    hi = n + 1 + ar
    lo = (n + ar - W + 1).clamp_min(0) if W else torch.zeros_like(hi)
    return q, K, lo.int(), hi.int(), sink, 1.0 / math.sqrt(da + dr)


def run(ta, monkeypatch, q, K, lo, hi, scale, sink, da, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    mx = int((hi - lo).max())
    return ta.attn_rows(q, [(K, lo, hi, mx)], scale, sink, da, BH=16, BN=32, BD=32)


@pytest.mark.parametrize("T,n,W,sinks", [(64, 0, 24, True), (67, 40, 24, True), (64, 0, 0, False), (80, 17, 0, True)])
def test_shim_matches_reference(ta, monkeypatch, T, n, W, sinks):
    """window / causal, with and without sink, after cached keys, T not a multiple of the row tile"""
    q, K, lo, hi, sink, scale = case(T, n, 16, 32, 16, W, seed=T + n)
    sink = sink if sinks else None
    r = ref(q, K, lo, hi, scale, sink, 32)
    new = run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32).double()
    assert (new - r).abs().max() < 2e-3


def test_shim_fp32_q_keeps_dtype_and_heads_fallback(ta, monkeypatch):
    """fp32 q is cast in the kernel and the output stays fp32; BH = 16 does not divide 12 heads -> halved to 4"""
    q, K, lo, hi, sink, scale = case(64, 8, 12, 32, 0, 20, seed=5, qdt=torch.float32)
    out = run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32)
    assert out.dtype == torch.float32 and out.shape == (64, 12, 32)
    assert (out.double() - ref(q.half(), K, lo, hi, scale, sink, 32)).abs().max() < 2e-3


def test_shim_threshold(ta, monkeypatch):
    """T < 64 never reaches the kernel"""
    pf = ta._seg_pf
    calls = []
    orig = pf.seg_prefill
    monkeypatch.setattr(pf, "seg_prefill", lambda *a, **k: calls.append(1) or orig(*a, **k))
    q, K, lo, hi, sink, scale = case(64, 0, 16, 32, 16, 24)
    run(ta, monkeypatch, q[:8], K[:8], lo[:8], hi[:8], scale, sink, 32)
    assert calls == []
    run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32)
    assert calls == [1]


def test_shim_row_mask(ta, monkeypatch):
    """per-row key mask (sparse indexer allow) AND-ed with the causal range; one row with no visible key (sink only), one without sink"""
    q, K, lo, hi, sink, scale = case(64, 30, 16, 32, 16, 0, seed=11)
    g = torch.Generator().manual_seed(3)
    mask = torch.rand(64, 94, generator=g) < 0.4
    mask[5] = False
    pf = ta._seg_pf
    for s in (sink, None):
        out = pf.seg_prefill(q, K, lo, hi, scale, s, 32, mask=mask).double()
        r = ref(q, K, lo, hi, scale, s, 32, mask)
        assert (out - r).abs().max() < 2e-3
        assert out[5].abs().max() == 0.0


def _gpu_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _gpu_triton(), reason="needs a GPU with Triton")
@pytest.mark.parametrize("T,n,W", [(2048, 0, 512), (2048, 6144, 512), (2048, 0, 0), (333, 100, 512)])
def test_gpu_mla_shapes(monkeypatch, T, n, W):
    """absorbed MLA latent 512 + rope 64, 64 heads, window 512 / causal: new vs fp64 reference on a row sample"""
    import importlib
    import sys
    import kyojin_core.backends as pkg
    for name in ("triton_attn_rows", "triton_seg_prefill"):        # the shim fixture left numpy-shim modules (a `triton` without __file__) on the package
        m = getattr(pkg, name, None)
        if m is not None and getattr(getattr(m, "triton", None), "__file__", None) is None:
            delattr(pkg, name)
            sys.modules.pop("kyojin_core.backends." + name, None)
    tar = importlib.import_module("kyojin_core.backends.triton_attn_rows")
    assert getattr(tar.triton, "__file__", None) is not None and getattr(tar._seg_pf.triton, "__file__", None) is not None
    q, K, lo, hi, sink, scale = case(T, n, 64, 512, 64, W, seed=T + n + W)
    q, K, lo, hi, sink = q.cuda(), K.cuda(), lo.cuda(), hi.cuda(), sink.cuda()
    segs = [(lo, hi, int((hi - lo).max()))]
    new = tar.attn_rows(q, [(K,) + s for s in segs], scale, sink, 512)
    rows = torch.linspace(0, T - 1, 24).long()
    r = ref(q[rows].cpu(), K.cpu(), lo[rows].cpu(), hi[rows].cpu(), scale, sink.cpu(), 512)
    e_new = float((new[rows].double().cpu() - r).abs().max() / r.abs().max())
    print(f"T={T} n={n} W={W}: max err / max|ref| {e_new:.2e}")
    assert e_new < 2e-3


@pytest.mark.skipif(not _gpu_triton(), reason="needs a GPU with Triton")
def test_gpu_row_mask_mla_shapes():
    """dense masked MLA (32 heads, latent 512 + rope 64, 2048 rows after 2048 cached keys, ~50 % keys allowed) vs fp64 on a row sample"""
    import importlib
    tsp = importlib.import_module("kyojin_core.backends.triton_seg_prefill")
    if getattr(tsp.triton, "__file__", None) is None:
        import sys
        sys.modules.pop("kyojin_core.backends.triton_seg_prefill", None)
        import kyojin_core.backends as pkg
        delattr(pkg, "triton_seg_prefill")
        tsp = importlib.import_module("kyojin_core.backends.triton_seg_prefill")
    q, K, lo, hi, sink, scale = case(2048, 2048, 32, 512, 64, 0, seed=9)
    g = torch.Generator().manual_seed(4)
    mask = torch.rand(2048, 4096, generator=g) < 0.5
    out = tsp.seg_prefill(q.cuda(), K.cuda(), lo.cuda(), hi.cuda(), scale, sink.cuda(), 512, mask=mask.cuda())
    rows = torch.linspace(0, 2047, 16).long()
    r = ref(q[rows], K, lo[rows], hi[rows], scale, sink, 512, mask[rows])
    e = float((out[rows].double().cpu() - r).abs().max() / r.abs().max())
    print(f"masked MLA max err / max|ref| {e:.2e}")
    assert e < 2e-3


def test_cfg_powers_of_two_and_min_tile_rows(ta, monkeypatch):
    """TT * BH >= 16 (tl.dot rows) on few / odd heads"""
    pf = ta._seg_pf
    assert pf.cfg(64)[:2] == (8, 8)
    assert pf.cfg(4)[:2] == (8, 4)
    assert pf.cfg(1)[:2] == (16, 1)
    assert pf.cfg(3)[:2] == (16, 1)
    tt, bh, bn, _ = pf.cfg(64)
    assert (tt, bh, bn) == (8, 8, 32) and tt * bh >= 16
    assert pf.bd_of(512) == 128 and pf.bd_of(32) == 32


def test_ok_rejects_uncovered_inputs(ta, monkeypatch):
    """the caller keeps its path for: CPU tensors, K columns != dv + dr, q width != dv + dr, non-power-of-two dv, short / strided masks"""
    pf = ta._seg_pf
    q, K, lo, hi, sink, scale = case(64, 30, 16, 32, 16, 0)
    assert pf.ok(q, K, 32, 16)
    assert not pf.ok(q, K[:, :40], 32, 16)
    assert not pf.ok(q[..., :40], K, 32, 16)
    assert not pf.ok(torch.zeros(64, 16, 48 + 16), torch.zeros(94, 64), 48, 16)
    assert pf.ok(q, K, 32, 16, mask=torch.ones(64, 94, dtype=torch.bool))
    assert not pf.ok(q, K, 32, 16, mask=torch.ones(64, 93, dtype=torch.bool))
    assert not pf.ok(q, K, 32, 16, mask=torch.ones(94, 64, dtype=torch.bool).T)
    assert not pf.ok(q, K, 32, 16, mask=torch.ones(64, 94))
    monkeypatch.setattr(pf, "device_ok", lambda q, K: False)
    assert not pf.ok(q, K, 32, 16)


def test_real_device_ok_requires_gpu(ta):
    assert not ta.real_device_ok(torch.zeros(2, 2, 2), torch.zeros(2, 2))


def test_shim_neg_inf_sink_and_empty_rows_no_nan(ta, monkeypatch):
    """-inf sinks on some heads, rows with no visible key (mask) with finite and -inf sinks: zeros there, the other rows as the reference"""
    q, K, lo, hi, sink, scale = case(64, 30, 16, 32, 16, 0, seed=13)
    sink[::3] = float("-inf")
    g = torch.Generator().manual_seed(5)
    mask = torch.rand(64, 94, generator=g) < 0.5
    mask[[0, 7, 40]] = False
    out = ta._seg_pf.seg_prefill(q, K, lo, hi, scale, sink, 32, mask=mask).double()
    assert not torch.isnan(out).any()
    assert out[[0, 7, 40]].abs().max() == 0.0
    assert (out - ref(q, K, lo, hi, scale, sink, 32, mask)).abs().max() < 2e-3


def _big_gpu(gib):
    if not _gpu_triton():
        return False
    free, _ = torch.cuda.mem_get_info()
    return free >= gib * (1 << 30)


@pytest.mark.skipif(not _big_gpu(12), reason="needs a GPU with Triton and >= 12 GiB free")
def test_gpu_int64_key_offsets_past_2g_elements():
    """keys whose element offset (row x row stride) passes 2^31: the int64 offsets read the right rows (int32 wrapped before)"""
    import importlib
    tsp = importlib.import_module("kyojin_core.backends.triton_seg_prefill")
    da, dr, T, H = 512, 64, 64, 16
    N = (1 << 31) // (da + dr) + 4096
    K = torch.empty(N, da + dr, dtype=torch.float16, device="cuda")
    g = torch.Generator(device="cpu").manual_seed(2)
    tail = (torch.randn(4096 + T, da + dr, generator=g) * 0.5).half()
    K[N - tail.shape[0]:] = tail.cuda()
    q = (torch.randn(T, H, da + dr, generator=g) * 0.5).half()
    hi = (N - T + 1 + torch.arange(T)).to(torch.int32)
    lo = (hi - 512).to(torch.int32)
    out = tsp.seg_prefill(q.cuda(), K, lo.cuda(), hi.cuda(), 1.0 / math.sqrt(da + dr), None, da)
    base = N - tail.shape[0]
    r = ref(q, tail, lo - base, hi - base, 1.0 / math.sqrt(da + dr), None, da)
    e = float((out.double().cpu() - r).abs().max() / r.abs().max())
    del K
    assert e < 2e-3, e


class OutOfResources(Exception):
    """stand-in with the name of triton.runtime.errors.OutOfResources (matched by name)"""


def _limited_kernel(monkeypatch, sp, fits):
    """wrap the shim kernel: a launch whose tiles fail `fits(TT, BH, BN, BD)` raises OutOfResources; records every attempt"""
    real, tried = sp._seg_pf_kernel, []

    class Limited:
        def __getitem__(self, grid):
            launch = real[grid]

            def go(*a, **k):
                t = (k["TT"], k["BH"], k["BN"], k["BD"])
                tried.append(t)
                if not fits(*t):
                    raise OutOfResources(f"out of resource: shared memory, Required: 110592, Hardware limit: 101376 {t}")
                return launch(*a, **k)
            return go
    monkeypatch.setattr(sp, "_seg_pf_kernel", Limited())
    monkeypatch.setattr(sp, "_FIT", {})
    return tried


class _RealTritonHost(types.ModuleType):
    """a module of a real-Triton host: its `triton` has a __file__ and every other attribute is a kernel entry point that, like real
    Triton, refuses CPU tensors (the rocm-apu ROCm error) and records the call"""
    calls: list = []

    def __init__(self, name):
        super().__init__(name)
        self.triton = types.ModuleType("triton")
        self.triton.__file__ = "/site-packages/triton/__init__.py"

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)

        def kernel(*a, **k):
            _RealTritonHost.calls.append(attr)
            if attr == "device_ok":
                return True                                       # what the old fixture forced on the real module
            if attr == "enabled":
                return True
            raise RuntimeError("Pointer argument (at 8) cannot be accessed from Triton (cpu tensor?)")
        return kernel


@contextlib.contextmanager
def _real_triton_host():
    """rocm-apu ROCm on any host: a real `triton` and real triton_attn_rows / triton_seg_prefill already imported (package attributes AND
    sys.modules), as attn_kernels leaves them; restored afterwards"""
    import kyojin_core.backends as pkg
    names = {n: "kyojin_core.backends." + n for n in _SHIMMED}
    fakes = {n: _RealTritonHost(f) for n, f in names.items()}
    real_tr = fakes["triton_seg_prefill"].triton
    keys = list(names.values()) + ["triton"]
    saved_mod = {k: sys.modules.get(k) for k in keys}
    saved_attr = {n: pkg.__dict__.get(n) for n in _SHIMMED}
    try:
        for n, f in fakes.items():
            setattr(pkg, n, f)
            sys.modules[names[n]] = f
        sys.modules["triton"] = real_tr
        _RealTritonHost.calls = []
        yield fakes, real_tr
    finally:
        for k, v in saved_mod.items():
            sys.modules.pop(k, None) if v is None else sys.modules.__setitem__(k, v)
        for n, a in saved_attr.items():
            pkg.__dict__.pop(n, None) if a is None else setattr(pkg, n, a)


def test_shim_tests_pass_on_a_simulated_real_triton_host(monkeypatch):
    """the shim harness on a host with real Triton: shim_rows binds the shim, a seg_prefill run through it matches the reference and never
    reaches the "real" kernels (which raise on CPU tensors), and the real modules / triton are put back"""
    import kyojin_core.backends as pkg
    q, K, lo, hi, sink, scale = case(64, 8, 16, 32, 16, 0, seed=5)
    want = ref(q, K, lo, hi, scale, sink, 32)
    with _real_triton_host() as (fakes, real_tr):
        with shim_rows() as m:
            assert _is_shim(m) and _is_shim(m._seg_pf) and m._seg_pf is not fakes["triton_seg_prefill"]
            monkeypatch.setattr(m._seg_pf, "device_ok", lambda q, K: True)
            out = run(m, monkeypatch, q, K, lo, hi, scale, sink, 32).double()
            assert (out - want).abs().max() < 2e-3
        assert _RealTritonHost.calls == []
        assert all(getattr(pkg, n) is fakes[n] and sys.modules["kyojin_core.backends." + n] is fakes[n] for n in _SHIMMED)
        assert sys.modules["triton"] is real_tr


def test_simulated_host_reproduces_the_rocm_apu_failure(monkeypatch):
    """the simulation is faithful: a shim triton_attn_rows loaded the OLD way (sys.modules only) binds the "real" seg_prefill, and the same
    run raises the rocm-apu error"""
    with _real_triton_host() as (fakes, _):
        m = triton_shim.load_module("triton_attn_rows")
        try:
            assert m._seg_pf is fakes["triton_seg_prefill"]
            q, K, lo, hi, sink, scale = case(64, 8, 16, 32, 16, 0, seed=5)
            with pytest.raises(RuntimeError, match="cannot be accessed from Triton"):
                run(m, monkeypatch, q, K, lo, hi, scale, sink, 32)
        finally:
            import kyojin_core.backends as pkg
            pkg.__dict__.pop("triton_attn_rows", None)                  # the import set the shim on the package: the context restores the rest


def test_fit_ladder_steps(ta):
    sp = ta._seg_pf
    assert sp.fit_ladder(8, 8, 32, 128, 512) == (8, 8, 16, 128)
    assert sp.fit_ladder(8, 8, 16, 128, 512) == (8, 8, 16, 64)
    assert sp.fit_ladder(8, 8, 16, 16, 512) == (4, 8, 16, 16)
    assert sp.fit_ladder(4, 8, 16, 16, 512) == (2, 8, 16, 16) and sp.fit_ladder(2, 8, 16, 16, 512) is None    # 16 tile rows: the floor
    assert sp.fit_ladder(1, 32, 16, 16, 512) == (1, 16, 16, 16) and sp.fit_ladder(16, 1, 16, 16, 16) is None
    assert sp.fit_ladder(8, 8, 16, 32, 32) == (8, 8, 16, 16)


def test_out_of_resources_steps_down_once_and_remembers(ta, monkeypatch):
    """sm_86-like limit (BN <= 16 fits): the first call retries with BN 16 and matches the reference; the second call launches the fitted
    tiles directly; another error type is not caught"""
    sp = ta._seg_pf
    tried = _limited_kernel(monkeypatch, sp, lambda tt, bh, bn, bd: bn <= 16)
    q, K, lo, hi, sink, scale = case(64, 8, 16, 32, 16, 0, seed=3)
    r = ref(q, K, lo, hi, scale, sink, 32)
    out = run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32).double()
    assert tried == [(8, 8, 32, 32), (8, 8, 16, 32)] and (out - r).abs().max() < 2e-3
    assert list(sp._FIT.values()) == [(8, 8, 16, 32)]
    run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32)
    assert tried[2:] == [(8, 8, 16, 32)]


def test_fitting_config_unchanged_and_exhaustion_reraises(ta, monkeypatch):
    sp = ta._seg_pf
    q, K, lo, hi, sink, scale = case(64, 8, 16, 32, 16, 0, seed=4)
    tried = _limited_kernel(monkeypatch, sp, lambda *t: True)                # gfx1151-like: the requested tiles launch, no step down
    run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32)
    assert tried == [(8, 8, 32, 32)]
    tried = _limited_kernel(monkeypatch, sp, lambda *t: False)               # nothing fits: the last OutOfResources propagates
    with pytest.raises(OutOfResources):
        run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32)
    assert tried[-1] == (2, 8, 16, 16) and not sp._FIT

    def boom(*a, **k):
        raise ValueError("not a resource error")

    class Boom:
        def __getitem__(self, grid):
            return boom
    monkeypatch.setattr(sp, "_seg_pf_kernel", Boom())
    with pytest.raises(ValueError):
        run(ta, monkeypatch, q, K, lo, hi, scale, sink, 32)
