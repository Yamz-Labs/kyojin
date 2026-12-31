"""attn_kernels.attn_mla `allow` rows through graph/mla_forward.select_prefill and triton_seg_prefill (default on): the real attn_mla code
path on CPU (KYOJIN_ATTN_IMPL=triton) with the real kernel source run by the numpy Triton shim, against the dense masked branch (KYOJIN_SEG_PF=0).
Two prefill chunks (n = 0, then n = T cached rows), allow masks [T, N] / [1, N] / [N], rope dims 16 and 0, with and without sinks; the kill
switches and the row threshold keep the dense path; uncovered masks fall back; projections run in the latent cache's dtype when fp16 / bf16."""
import sys

import pytest

torch = pytest.importorskip("torch")
import kyojin_core.backends.attn_kernels  # noqa: E402,F401  (before the shim: triton_attn_rows keeps the triton_seg_prefill it was imported with)
from kyojin_core.graph import mla_forward as F  # noqa: E402
from tests.tools.fixtures.mla_step import masked_rows, static_step  # noqa: E402
from tests.tq import triton_shim  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")

T, H, R, NOPE, VD = 64, 16, 128, 16, 16


@pytest.fixture
def seg(monkeypatch):
    import kyojin_core.backends as pkg
    name, full = "triton_seg_prefill", "kyojin_core.backends.triton_seg_prefill"
    had_attr, prev_attr = hasattr(pkg, name), getattr(pkg, name, None)
    had_mod, prev_mod = full in sys.modules, sys.modules.get(full)
    m = triton_shim.load_module(name)                        # (the import also sets the package attribute: restored below)
    m.device_ok = lambda q, K: True                          # CPU tensors through the shim (production requires a GPU)
    setattr(pkg, name, m)
    sys.modules[full] = m
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "triton")
    yield m
    if had_attr:
        setattr(pkg, name, prev_attr)
    elif hasattr(pkg, name):
        delattr(pkg, name)
    if had_mod:
        sys.modules[full] = prev_mod
    else:
        sys.modules.pop(full, None)


def backend():
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef

    class Fast(AttnKernels, TorchRef):
        pass
    return Fast()


def inputs(P, seed=0):
    g = torch.Generator().manual_seed(seed)
    k_b = torch.randn(H, R, NOPE, generator=g) * 0.2
    v_b = torch.randn(H, VD, R, generator=g) * 0.2
    sinks = torch.randn(H, generator=g)
    chunks = []
    for c in range(2):
        q = torch.randn(T, H * (NOPE + P), generator=g)
        kva = torch.randn(T, R + P, generator=g)
        pos = torch.arange(c * T, (c + 1) * T)
        chunks.append((q, kva, pos))
    return k_b, v_b, sinks, chunks


def mask(kind, N, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "rows":
        return torch.rand(T, N, generator=g) < 0.5
    v = torch.rand(N, generator=g) < 0.6
    v[:2] = True
    return v[None] if kind == "row1" else v


def run(B, P, kind, sinks_on, flash, monkeypatch):
    k_b, v_b, sinks, chunks = inputs(P)
    st, outs = {}, []
    with monkeypatch.context() as mp:
        if not flash:
            import kyojin_core.backends.triton_seg_prefill as S
            mp.setattr(S, "device_ok", lambda q, K: False)       # the dense masked branch
        for c, (q, kva, pos) in enumerate(chunks):
            allow = mask(kind, (c + 1) * T, seed=10 + c)
            outs.append(B.attn_mla(q, kva, pos, allow, n_head=H, kv_lora=R, rope_dim=P, window=0, k_b=k_b, v_b=v_b,
                                   sinks=sinks if sinks_on else None, state=st))
    return outs


@pytest.mark.parametrize("P,kind,sinks_on", [(16, "rows", True), (16, "row1", True), (16, "vec", False), (0, "rows", True), (0, "row1", False)])
def test_flash_matches_dense_branch(seg, monkeypatch, P, kind, sinks_on):
    """fp32 inputs: fp16 projections, within 3e-3 of the dense fp32 branch"""
    B = backend()
    calls = []
    orig = seg.seg_prefill
    monkeypatch.setattr(seg, "seg_prefill", lambda *a, **k: calls.append(1) or orig(*a, **k))
    dense = run(B, P, kind, sinks_on, False, monkeypatch)
    assert calls == []
    flash = run(B, P, kind, sinks_on, True, monkeypatch)
    assert calls == [1, 1]
    for d, f in zip(dense, flash):
        assert f.shape == d.shape == (T, H * VD) and f.dtype == d.dtype
        assert float((f - d).abs().max() / d.abs().max()) < 3e-3


def test_kill_switch_keeps_dense(seg, monkeypatch):
    B = backend()
    pf_calls = []
    monkeypatch.setattr(seg, "seg_prefill", lambda *a, **k: pf_calls.append(1))
    out_dense = run(B, 16, "rows", True, False, monkeypatch)     # device_ok=False: select_ok refuses -> dense branch
    assert pf_calls == [] and all(o is not None and o.shape == (T, H * VD) for o in out_dense)
    calls = []
    monkeypatch.setattr(F, "select_prefill", lambda *a, **k: calls.append(1))
    out = run(B, 16, "rows", True, True, monkeypatch)            # helper stubbed to None: the dense branch still answers
    assert calls == [1, 1] and all(o is not None and o.shape == (T, H * VD) for o in out)


def test_uncovered_masks_fall_back(seg):
    k_b, v_b, sinks, chunks = inputs(16)
    q = chunks[0][0].reshape(T, H, -1)
    ck = torch.randn(2 * T, R + 16)
    n = T
    f = masked_rows
    assert f(q, ck, k_b, v_b, torch.ones(T, 2 * T), sinks, n, R, 16) is None                            # float mask
    assert f(q, ck, k_b, v_b, torch.ones(3, 2 * T, dtype=torch.bool), sinks, n, R, 16) is None          # neither 1 nor T rows
    assert f(q, ck[:T], k_b, v_b, torch.ones(T, 2 * T, dtype=torch.bool), sinks, n, R, 16) is None      # cache shorter than n + T
    assert f(q, ck, k_b, None, torch.ones(T, 2 * T, dtype=torch.bool), sinks, n, R, 16) is None         # no v_b
    wide = f(q, ck, k_b, v_b, torch.ones(T, 2 * T + 40, dtype=torch.bool), sinks, n, R, 16)            # wider mask: cut to n + T
    exact = f(q, ck, k_b, v_b, torch.ones(T, 2 * T, dtype=torch.bool), sinks, n, R, 16)
    assert wide is not None and torch.equal(wide, exact)
    cut = torch.ones(T, 2 * T, dtype=torch.bool)
    cut[:, -1] = False
    assert torch.equal(f(q, ck, k_b, v_b, cut[:, :-1], sinks, n, R, 16), f(q, ck, k_b, v_b, cut, sinks, n, R, 16))   # keys past the mask: invisible
    assert torch.equal(f(q, ck, k_b, v_b, cut.t().contiguous().t(), sinks, n, R, 16), f(q, ck, k_b, v_b, cut, sinks, n, R, 16))   # any stride


F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32


@pytest.mark.parametrize("ckdt,qdt", [(F16, F32), (BF16, F32), (F32, F32), (F32, F16), (BF16, F16)])
def test_projection_dtype_follows_cache_then_absorb_f16_rule(seg, monkeypatch, ckdt, qdt):
    """fp16 / bf16 cache: its own dtype; fp32 cache: fp16 (the attn_kernels._absorb_weights rule); the output always in q's dtype"""
    want = ckdt if ckdt in (F16, BF16) else F16
    k_b, v_b, sinks, chunks = inputs(16)
    q = chunks[0][0].reshape(T, H, -1).to(qdt)
    ck = torch.randn(T, R + 16).to(ckdt)
    seen = {}

    def spy(qq, K, lo, hi, scale, s, da, mask=None):
        seen["q"], seen["K"] = qq.dtype, K.dtype
        return torch.zeros(qq.shape[0], qq.shape[1], da, dtype=qq.dtype)
    monkeypatch.setattr(seg, "seg_prefill", spy)
    out = masked_rows(q, ck, k_b, v_b, torch.ones(T, T, dtype=torch.bool), sinks, 0, R, 16)
    assert seen == {"q": want, "K": ckdt} and out.dtype == qdt


def test_projection_reads_the_weight_in_place(monkeypatch):
    """the weight already in the kernel's dtype is read as it is (a view of attn_mla's single copy); nothing is retained on the table"""
    k_b, v_b, _, chunks = inputs(16)
    q, k16 = chunks[0][0].reshape(T, H, -1), k_b.half()
    o, s = static_step(q, torch.randn(T, R + 16), k16, v_b.half(), 0, R, 16)
    seen, real, held = [], torch.einsum, set(vars(o))
    monkeypatch.setattr(torch, "einsum", lambda eq, *a: seen.append(a[0]) or real(eq, *a))
    o.absorb16(s.q_nope.half(), k16)
    assert seen[0] is k16 and set(vars(o)) == held
