"""fq_linear_merge (CPU, fake fq ext): the sibling stack equals the single calls row for row, one launch per set, views share the stacked bytes, fallbacks."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import foreign_quant_kernels as FQ  # noqa: E402
from kyojin_core.backends import fq_linear_merge as FM  # noqa: E402

K = 64


class W:
    fmt = "q8_0"

    def __init__(self, n, seed):
        self.shape = (n, K)
        self.raw = np.random.default_rng(seed).integers(0, 255, size=n * (K // 32) * 34, dtype=np.uint8)

    def view(self):
        return self.raw


class FakeExt:
    def __init__(self):
        self.calls = []

    def fq_gemv_q8_0(self, xh, packed, out):
        self.calls.append(tuple(packed.shape))
        out.copy_((packed.float().sum((1, 2))[None, :] * xh.float().sum(1)[:, None]).to(out.dtype))      # a function of the row alone: row n of a stack = the single call's row n


class Owner(SimpleNamespace):
    pass


def _graph(sets):
    nodes = [SimpleNamespace(block="linear", ins=[x], weights={"weight": nm}) for x, names in sets for nm in names]
    return SimpleNamespace(nodes=nodes)


@pytest.fixture
def env(monkeypatch):
    ext = FakeExt()
    monkeypatch.setattr(FQ, "_ext", lambda: ext)
    return ext


def _single(ws, x):
    o = Owner()
    return [FQ.linear(o, x, w) for w in ws]


def test_stack_equals_single_calls_one_launch(env):
    ws = {n: W(n_out, i) for i, (n, n_out) in enumerate((("q", 512), ("k", 256), ("v", 256)))}
    x = torch.randn(1, K).half()
    ref = _single(list(ws.values()), x)
    env.calls.clear()
    o = Owner()
    g = FM.plan(o, _graph([("h", ["q", "k", "v"])]), lambda nm: ws[nm], torch.device("cpu"))
    assert len(g) == 1 and g[0].widths == [512, 256, 256]
    env.calls.clear()
    out = [FQ.linear(o, x, ws[n]) for n in "qkv"]
    assert env.calls == [(1024, K // 32, 34)]                                   # ONE launch over the stacked rows
    for a, b in zip(out, ref):
        assert torch.equal(a, b)
    out2 = [FQ.linear(o, x, ws[n]) for n in "qkv"]                              # the next token: again one launch
    assert len(env.calls) == 2 and all(torch.equal(a, b) for a, b in zip(out2, ref))
    assert FM.STATS["launches"] >= 2


def test_members_are_views_of_the_stack(env):
    ws = {"a": W(256, 1), "b": W(256, 2)}
    o = Owner()
    g = FM.plan(o, _graph([("h", ["a", "b"])]), lambda nm: ws[nm], torch.device("cpu"))[0]
    pa, pb = (FQ._upload_dense(o, ws[n], torch.device("cpu")).qs for n in "ab")
    big = g.entry.qs
    assert pa.data_ptr() == big.data_ptr() and pb.data_ptr() == big.data_ptr() + pa.numel()


def test_other_input_runs_alone_and_small_or_mixed_sets_are_left_alone(env):
    ws = {"a": W(256, 1), "b": W(256, 2)}
    a4, s4 = W(256, 4), W(128, 5)
    for w in (a4, s4):
        w.fmt, w.shape = "q4_k", (w.shape[0], 256)
    o = Owner()
    assert FM.plan(o, _graph([("h", ["a4", "s4"])]), {"a4": a4, "s4": s4}.__getitem__, torch.device("cpu")) == []   # non-Q8_0 member under 256 rows: left alone
    FM.plan(o, _graph([("h", ["a", "b"])]), lambda nm: ws[nm], torch.device("cpu"))
    x1, x2 = torch.randn(1, K).half(), torch.randn(1, K).half()
    FQ.linear(o, x1, ws["a"])
    env.calls.clear()
    y = FQ.linear(o, x2, ws["b"])                                               # parked for x1, called on x2: b alone (its 256 rows), not the stack
    assert env.calls == [(256, K // 32, 34)] and torch.equal(y, _single([ws["b"]], x2)[0])


def test_small_q8_0_members_join_the_stack(env):
    """Q8_0 one-row GEMV = one block per output row: a 24-row / 32-row member (Inkling 2 Mini sink / conv projections) stacks row-exact"""
    ws = {"q": W(512, 1), "s": W(24, 2), "d": W(32, 3)}
    x = torch.randn(1, K).half()
    ref = _single(list(ws.values()), x)
    o = Owner()
    g = FM.plan(o, _graph([("h", ["q", "s", "d"])]), lambda nm: ws[nm], torch.device("cpu"))
    assert len(g) == 1 and g[0].widths == [512, 24, 32]
    env.calls.clear()
    out = [FQ.linear(o, x, ws[n]) for n in "qsd"]
    assert env.calls == [(568, K // 32, 34)] and all(torch.equal(a, b) for a, b in zip(out, ref))


def _looped(ws, o):
    """Inkling 2 Mini attention, two passes of one layer: pass 0 q k v r g on one x; pass 1 q r g on xq, k on xk, v on xv"""
    return FM.plan(o, _graph([("x0", ["q", "k", "v", "r", "g"]), ("xq", ["q"]), ("xk", ["k"]), ("xv", ["v"]), ("xq", ["r", "g"])]),
                   lambda nm: ws[nm], torch.device("cpu"))


def _step(o, ws, xs):
    x0, xq, xk, xv = xs
    return [FQ.linear(o, x0, ws[n]) for n in "qkvrg"] + [FQ.linear(o, xq, ws["q"]), FQ.linear(o, xk, ws["k"]), FQ.linear(o, xv, ws["v"]),
                                                       FQ.linear(o, xq, ws["r"]), FQ.linear(o, xq, ws["g"])]


def test_looped_applications_launch_only_their_prefix(env):
    ws = {"q": W(512, 1), "k": W(256, 2), "v": W(256, 3), "r": W(384, 4), "g": W(512, 5)}
    xs = [torch.randn(1, K).half() for _ in range(4)]
    o = Owner()
    g = _looped(ws, o)[0]
    assert [g.widths, g.rounds] == [[512, 384, 512, 256, 256], [5, 3]]        # q r g first: pass 1's set {q, r, g} is a prefix of the stack
    x0, xq, xk, xv = xs
    ref = _single([ws[n] for n in "qkvrg"], x0) + _single([ws["q"]], xq) + _single([ws["k"]], xk) + _single([ws["v"]], xv) + _single([ws["r"], ws["g"]], xq)
    for _ in range(3):                                                          # three tokens: the rounds cycle
        env.calls.clear()
        got = _step(o, ws, xs)
        assert env.calls == [(1920, K // 32, 34), (1408, K // 32, 34), (256, K // 32, 34), (256, K // 32, 34)]   # stack; q+r+g prefix; k; v alone
        assert all(torch.equal(a, b) for a, b in zip(got, ref))


def test_unplanned_calls_stay_exact_and_the_rounds_realign(env):
    ws = {"q": W(512, 1), "k": W(256, 2), "v": W(256, 3), "r": W(384, 4), "g": W(512, 5)}
    xs = [torch.randn(1, K).half() for _ in range(4)]
    o = Owner()
    _looped(ws, o)
    x0, xq, xk, xv = xs
    FQ.linear(o, x0, ws["q"])                                                   # an aborted step: one round opened, nothing else
    ref = _single([ws[n] for n in "qkvrg"], x0) + _single([ws["q"]], xq) + _single([ws["k"]], xk) + _single([ws["v"]], xv) + _single([ws["r"], ws["g"]], xq)
    env.calls.clear()
    got = _step(o, ws, xs)                                                      # out of phase: pass 0 gets the short round, k and v of x0 run alone
    assert all(torch.equal(a, b) for a, b in zip(got, ref))
    env.calls.clear()
    got = _step(o, ws, xs)                                                      # realigned: the planned launches again
    assert env.calls == [(1920, K // 32, 34), (1408, K // 32, 34), (256, K // 32, 34), (256, K // 32, 34)]
    assert all(torch.equal(a, b) for a, b in zip(got, ref))


def test_reused_weights_on_other_inputs_never_relaunch_the_stack_for_one_slice(env):
    """the same weights applied by a reused / looped block: the full round on one x, then a and c on xb, b on xc (Inkling 2 Mini decode pattern)"""
    ws = {n: W(256, i) for i, n in enumerate("abc")}
    o = Owner()
    FM.plan(o, _graph([("h", ["a", "b", "c"])]), lambda nm: ws[nm], torch.device("cpu"))
    xa, xb, xc = (torch.randn(1, K).half() for _ in range(3))
    for _ in range(2):                                                          # two tokens
        env.calls.clear()
        got = [FQ.linear(o, xa, ws[n]) for n in "abc"] + [FQ.linear(o, xb, ws["a"]), FQ.linear(o, xb, ws["c"]), FQ.linear(o, xc, ws["b"])]
        assert env.calls == [(768, K // 32, 34), (768, K // 32, 34), (256, K // 32, 34)]     # round xa, round xb (a + c), b alone on xc
        ref = _single([ws[n] for n in "abc"], xa) + _single([ws["a"], ws["c"]], xb) + _single([ws["b"]], xc)
        assert all(torch.equal(g, r) for g, r in zip(got, ref))


def test_bf16_input_is_one_launch_per_set(env):
    ws = {n: W(256, i) for i, n in enumerate("abc")}
    x = torch.randn(1, K).bfloat16()                                            # a bf16 stream: each sibling used to cast to a NEW fp16 address -> every call a miss
    o = Owner()
    FM.plan(o, _graph([("h", ["a", "b", "c"])]), lambda nm: ws[nm], torch.device("cpu"))
    env.calls.clear()
    out = [FQ.linear(o, x, ws[n]) for n in "abc"]
    assert len(env.calls) == 1 and all(y.shape == (1, 256) for y in out)
    ref = _single(list(ws.values()), x)
    assert all(torch.equal(a, b) for a, b in zip(out, ref))


def test_planned_members_are_not_planned_twice(env):
    ws = {"a": W(256, 1), "b": W(256, 2)}
    o = Owner()
    g1 = FM.plan(o, _graph([("h", ["a", "b"])]), lambda nm: ws[nm], torch.device("cpu"))
    g2 = FM.plan(o, _graph([("h", ["a", "b"])]), lambda nm: ws[nm], torch.device("cpu"))
    assert len(g1) == 1 and g2 == []


def test_plan_backend_plans_on_the_current_accelerator_device(monkeypatch):
    """both CUDA and HIP backends plan through plan_backend: the device is torch's current accelerator device (index from torch.cuda)"""
    o = Owner(); seen = {}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(FM, "plan", lambda owner, g, w, dev: seen.update(owner=owner, g=g, w=w, dev=dev) or ["G"])
    g = _graph([]); wf = lambda nm: None
    FQ.plan_merge_backend(o, g, wf)
    assert o._fq_groups == ["G"] and seen["dev"] == torch.device("cuda", 3) and seen["g"] is g and seen["w"] is wf


def test_plan_backend_never_raises_and_no_accelerator_plans_nothing(monkeypatch):
    o = Owner()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(FM, "plan", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    FQ.plan_merge_backend(o, _graph([]), lambda nm: None)
    assert o._fq_groups == []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    FQ.plan_merge_backend(o, _graph([]), lambda nm: None)
    assert o._fq_groups == []


def test_roc_backend_plan_weights_reaches_the_fq_merge_planner(monkeypatch):
    """TorchRocmBackend.plan_weights plans the foreign-quant sibling stacks like CudaBackend (glimmer15 q|k|v and gate|up on ROCm = 2 launches
    instead of 5 per layer: the plan was CUDA-only, the ROCm decode ran every member alone)"""
    from types import SimpleNamespace
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    b = TorchRocmBackend("cpu")
    called = {}
    monkeypatch.setattr(FQ, "plan_merge_backend", lambda owner, g, w: called.update(owner=owner, g=g, w=w))
    g = SimpleNamespace(nodes=[])
    b.plan_weights(g, lambda nm: None)
    assert called["owner"] is b and called["g"] is g


def test_multi_row_calls_take_the_stack_launch(env):
    """2..16-row calls (a verify pass, a multi-user batch) also run the sibling set as ONE launch: every output row is its own dot, so the
    stacked Output rows equal the single calls' rows row for row (glimmer15 verify pass at rows 2: 417 -> 105 gemv launches)"""
    ws = {n: W(n_out, i) for i, (n, n_out) in enumerate((("q", 512), ("k", 256), ("v", 256)))}
    o = Owner()
    FM.plan(o, _graph([("h", ["q", "k", "v"])]), lambda nm: ws[nm], torch.device("cpu"))
    for rows in (2, 4, 8):
        x = torch.randn(rows, K).half()
        ref = _single(list(ws.values()), x)
        env.calls.clear()
        out = [FQ.linear(o, x, ws[n]) for n in "qkv"]
        assert env.calls == [(1024, K // 32, 34)] and all(a.shape == (rows, w.shape[0]) for a, w in zip(out, ws.values()))
        assert all(torch.equal(a, b) for a, b in zip(out, ref))


@pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs a CUDA card")
def test_prompt_rows_of_a_decoded_set_are_one_product(monkeypatch, k=2048, rows=2048):
    """NVFP4 siblings of equal global scale on prompt rows: decoded one under the other, one vendor GEMM; the single calls' values up to a rounding"""
    dev, r = torch.device("cuda", 0), np.random.default_rng(5)
    monkeypatch.setitem(FQ._UPLOAD, "nvfp4", lambda w, fmt, d: FQ.FqMatrix.of(fmt, *w.shape, gs=0.0137, qs=w.parts["weight"].to(d), meta=w.parts["scale"].to(d)))
    ws = {}
    for nm, n in (("q", 1024), ("k", 256), ("v", 256), ("g", 1024)):
        ws[nm] = w = W(n, 0)
        w.fmt, w.shape = "nvfp4", (n, k)
        w.parts = {a: torch.from_numpy(r.integers(lo, hi, (n, k // d), dtype=np.uint8)) for a, lo, hi, d in (("weight", 0, 256, 2), ("scale", 0x20, 0x40, 16))}
    x = torch.randn(rows, k, device=dev).half()
    ref, o, calls, gemm = _single(list(ws.values()), x), Owner(), [], FQ._tn_gemm
    assert len(FM.plan(o, _graph([("h", list(ws))]), lambda nm: ws[nm], dev)) == 1
    monkeypatch.setattr(FQ, "_tn_gemm", lambda a, b, out=None: calls.append(int(b.shape[0])) or gemm(a, b, out))
    out = [FQ.linear(o, x, w) for w in ws.values()]
    assert calls == [2560]
    for a, b in zip(out, ref):
        assert a.dtype == b.dtype and a.shape == b.shape and float((a.float() - b.float()).norm() / b.float().norm()) < 1e-3
