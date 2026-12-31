"""DraftView (backends/exl3_kernels): the reduced draft head reads the full head's device tiles in place. CPU checks of the routing:
- the view is a strided view of the full trellis (same storage, no copy), svh a prefix view, out_features = n;
- 1-2 rows run the view; more rows, or a kernel refusal (RuntimeError), run the full head (remembered per row count);
- _op builds a DraftView for a "draft_of" weight on a CUDA owner (and only there), sharing the full head's op."""
import collections
import functools
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as EK  # noqa: E402

N_FULL, N, KIN, K = 1024, 512, 256, 5


class FakeLin:
    def __init__(self):
        self.trellis = torch.arange(KIN // 16 * N_FULL // 16 * 16 * K, dtype=torch.int16).view(KIN // 16, N_FULL // 16, 16 * K)
        self.svh = torch.arange(N_FULL, dtype=torch.float16)
        self.out_features = N_FULL
        self.calls = []
        self.refuse = False

    def forward(self, x, params, out_dtype):
        self.calls.append((self.out_features, x.shape[0], self.trellis.is_contiguous()))
        if self.refuse and not self.trellis.is_contiguous():
            raise RuntimeError("exl3_gemm: strided trellis view not taken by the int8 sq path")
        return torch.full((x.shape[0], self.out_features), float(self.out_features), dtype=torch.float16)


class FakeFull:
    def __init__(self):
        self.inner, self.kin, self.dev, self.key, self.n_calls = FakeLin(), KIN, "cuda:0", "head", 0

    def __call__(self, x, st):
        self.n_calls += 1
        return torch.full((x.shape[0], N_FULL), -1.0, dtype=torch.float16)


def st():
    return collections.Counter()


def test_view_is_zero_copy():
    f = FakeFull()
    v = EK.DraftView(f, N)
    t, tv = f.inner.trellis, v.inner.trellis
    assert tv.shape == (KIN // 16, N // 16, 16 * K) and tv.data_ptr() == t.data_ptr() and tv.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
    assert tv.stride() == t.stride() and not tv.is_contiguous()               # the full head's row stride (b_n = stride(0) / K = N_FULL)
    assert tv.stride(0) // K == N_FULL
    assert v.inner.svh.data_ptr() == f.inner.svh.data_ptr() and v.inner.svh.numel() == N
    assert v.inner.out_features == N and f.inner.out_features == N_FULL and f.inner.trellis is t    # the full head's op is untouched


def test_the_view_finds_its_own_launches():
    """what the full head has cached about its weight (the row counts its kernels serve) is not true of a strided view of it"""
    class Lin(FakeLin):
        @functools.cached_property
        def rows(self):
            return frozenset({1, 2}) if self.trellis.is_contiguous() else frozenset()
    f = FakeFull()
    f.inner = Lin()
    assert f.inner.rows == {1, 2}
    v = EK.DraftView(f, N)
    assert v.inner.rows == frozenset() and f.inner.rows == {1, 2}


@pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="needs a CUDA card")
@pytest.mark.parametrize("bits", [3, 4, 5, 6])
def test_the_view_of_a_served_head_gives_the_first_columns_of_the_head(bits):
    """a vocab head whose launches were chosen before the view was made: a kernel without a row stride read the tiles of other columns"""
    from kyojin_core.ext.exl3_linear import LinearEXL3
    k, n, g = 2048, 131072, torch.Generator("cuda").manual_seed(bits)
    sign = lambda m: (torch.randint(0, 2, (m,), device="cuda", generator=g) * 2 - 1).half()
    tr = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * bits), dtype=torch.int16, device="cuda", generator=g)
    full = LinearEXL3(None, k, n, suh=sign(k), svh=sign(n), trellis=tr, mul1=torch.ones((), dtype=torch.int32, device="cuda"), key="head")
    x = torch.randn(2, k, device="cuda", generator=g).half()
    for rows in (1, 2):
        want = full.forward(x[:rows], {}, torch.float16)[:, :n // 2].double()
        got, ran = EK.DraftView(types.SimpleNamespace(inner=full), n // 2).run(x[:rows], lambda: None)
        assert not ran or float((got.double() - want).norm() / want.norm()) < 1e-2, (bits, rows)


@pytest.mark.parametrize("rows", [1, 2])
def test_one_two_rows_run_the_view(rows):
    f = FakeFull()
    v = EK.DraftView(f, N)
    y = v(torch.zeros(rows, KIN), st())
    assert y.shape == (rows, N) and f.n_calls == 0 and v.inner.calls == [(N, rows, False)]


def test_more_rows_run_the_full_head():
    f = FakeFull()
    v = EK.DraftView(f, N)
    y = v(torch.zeros(4, KIN), st())
    assert y.shape == (4, N_FULL) and f.n_calls == 1 and v.inner.calls == []


def test_refusal_falls_back_and_is_remembered():
    f = FakeFull()
    v = EK.DraftView(f, N)
    v.inner.refuse = True
    for _ in range(3):
        y = v(torch.zeros(1, KIN), st())
        assert y.shape == (1, N_FULL)
    assert len(v.inner.calls) == 1 and f.n_calls == 3 and v._ok[1] is False and "strided" in v.err


def _owner(dev):
    o = types.SimpleNamespace(dev=dev)
    return o


@pytest.mark.parametrize("dev,want", [("cuda:0", True), ("cpu", False)])
def test_op_routes_draft_of_weights(monkeypatch, dev, want):
    monkeypatch.setattr(EK.torch.version, "hip", None, raising=False)
    full = FakeFull()
    par = types.SimpleNamespace(name="head", meta={}, shape=(N_FULL, KIN))
    sub = types.SimpleNamespace(name="head#draft512", meta={"draft_of": par}, shape=(N, KIN))
    built = []

    class FakeOp:
        def __init__(self, parts, nout, kin, key, dev):
            built.append(key)
            self.inner, self.kin, self.dev, self.key = (full.inner if key == "head" else None), kin, dev, key

    monkeypatch.setattr(EK, "Exl3Op", FakeOp)
    monkeypatch.setattr(EK, "_parts", lambda w, dev, e=None: {})
    owner = _owner(dev)
    o = EK._op(owner, sub)
    if want:
        assert isinstance(o, EK.DraftView) and built == ["head"] and o.full is EK._op(owner, par)    # the trunk's head op, shared
        assert EK._op(owner, sub) is o
    else:
        assert not isinstance(o, EK.DraftView) and built == ["head#draft512"]


def test_draft_head_points_at_the_full_head(monkeypatch):
    from kyojin_core.spec.heads import draft_vocab as DV
    from kyojin_core.weights.tensor import Tensor
    import numpy as np
    tr = np.zeros((KIN // 16, N_FULL // 16, 16 * K * 2), np.uint8)
    sv = np.zeros((N_FULL, 2), np.uint8)
    tT = Tensor("h.trellis", "", "u8", (KIN // 16, N_FULL // 16, 16 * K), tr.nbytes, lambda: tr)
    sT = Tensor("h.svh", "", "u8", (N_FULL,), sv.nbytes, lambda: sv)
    head = Tensor("head", "", "exl3", (N_FULL, KIN), tr.nbytes + sv.nbytes, parts={"trellis": tT, "svh": sT})
    monkeypatch.setattr(DV, "_default_n", lambda: N)
    sub, n = DV.draft_head(head, N_FULL)
    assert n == N and sub.meta["draft_of"] is head and sub.meta["draft_rows"] == N and tuple(sub.shape) == (N, KIN)


def test_glm_qwen_backend_L_reads_the_full_head_in_place(monkeypatch):
    """cuda-glm-qwen (Q27 / GLM on CUDA) binds EXL3 weights through Backend.L, not _op: the same view there"""
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as BQ
    monkeypatch.setattr(EK.torch.version, "hip", None, raising=False)
    built = []

    class FakeExl3Linear:
        def __init__(self, w, dev="cuda", key=None):
            built.append(w.name)
            self.inner, self.in_features, self.calls = FakeLin(), KIN, []

        def __call__(self, x, out_dtype=None, params=None):
            self.calls.append(x.shape[0])
            return torch.full((x.shape[0], N_FULL), -1.0, dtype=torch.float16)

    monkeypatch.setattr(BQ, "Exl3Linear", FakeExl3Linear)
    be = BQ.Backend.__new__(BQ.Backend)
    be.dev, be._lin, be._t = "cuda:0", {}, {}
    par = types.SimpleNamespace(name="head", meta={}, shape=(N_FULL, KIN))
    sub = types.SimpleNamespace(name="head#draft512", meta={"draft_of": par}, shape=(N, KIN))
    o = be.L(sub)
    assert isinstance(o, EK.DraftViewLin) and built == ["head"] and o.full is be.L(par) and be.L(sub) is o
    assert o(torch.zeros(1, KIN)).shape == (1, N) and o.full.calls == []
    assert o(torch.zeros(4, KIN)).shape == (4, N_FULL) and o.full.calls == [4]
