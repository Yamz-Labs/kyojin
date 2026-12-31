"""A failed CUDA graph capture never fails the step: graph_decode_ops.capture_into unwinds it (capture ended, stream restored, pool routing ended),
the step reruns eagerly with the same outputs, that key stays eager-only, and later captures / allocations on the device are fine. CUDA only."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA graph capture needs a GPU", allow_module_level=True)

import kyojin_core.backends.cuda.graph_decode as gd  # noqa: E402
from kyojin_core.engine import graph_decode_ops as R  # noqa: E402


def _healthy_after():
    assert not torch.cuda.is_current_stream_capturing()
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    x = torch.randn(1 << 20, device="cuda")                              # allocations and kernels work again (no stuck pool routing / capture)
    torch.cuda.synchronize()
    assert float((x * 0).sum()) == 0.0


def test_graphfn_injected_failure_falls_back(monkeypatch):
    monkeypatch.setitem(R.INJECT, ("GraphFn", R.INJECT_SEEN["GraphFn"] + 1), "head")
    w = torch.randn(64, 64, device="cuda"); x = torch.randn(64, device="cuda")
    fn = lambda: w @ x                                                   # noqa: E731
    ref = fn().clone()
    before = gd.CAPTURE_FALLBACKS["GraphFn"]
    g = gd.GraphFn(fn, warmups=1)
    outs = [g.run().clone() for _ in range(4)]                           # eager, failed capture -> eager, then eager-only
    assert gd.CAPTURE_FALLBACKS["GraphFn"] == before + 1
    assert g.n_capture == 1 and g.n_replay == 0
    for o in outs:
        assert torch.equal(o, ref)
    assert gd.capture_fallbacks()["count"] >= 1 and "GraphFn" in gd.capture_fallbacks()["last_error"]
    _healthy_after()
    R.INJECT.clear()
    g2 = gd.GraphFn(fn, warmups=1)                                       # a later capture on the same device still works
    outs2 = [g2.run().clone() for _ in range(3)]
    assert g2.n_capture == 1 and g2.n_replay == 2
    for o in outs2:
        assert torch.allclose(o, ref)


def test_python_error_inside_capture_is_unwound():
    def bad():
        raise ValueError("boom inside capture")
    g = torch.cuda.CUDAGraph()
    assert R.capture_into(gd.TorchDecodeOps, g, bad, None, "unit") is None
    _healthy_after()


@pytest.mark.parametrize("dies", ["on the side queue", "behind leave", "behind join"])
def test_error_on_the_side_queue_is_unwound(dies):
    """graph/side_queue: the body dies between enter() and leave(), and a pass over two queues captured afterwards gives the values of the serial one"""
    from kyojin_core.backends.torch_side_queue import queue

    def bad():
        q = queue()
        q.enter()
        torch.ones(3, device="cuda").add_(1)
        if dies != "on the side queue":
            q.leave()
            torch.ones(3, device="cuda").add_(1)
        if dies == "behind join":
            q.join()
        raise ValueError("boom " + dies)
    assert R.capture_into(gd.TorchDecodeOps, torch.cuda.CUDAGraph(), bad, None, "unit") is None
    _healthy_after()
    assert queue() is None                                                # outside a capture
    a, b = torch.randn(256, 256, device="cuda"), torch.randn(256, 256, device="cuda")
    a @ b                                                                 # hipBLASLt ends the process when its first product is a captured one

    def both():
        q = queue()
        q.enter()
        x = a @ b
        q.leave()
        y = b @ a
        q.join()
        return x + y
    g = torch.cuda.CUDAGraph()
    out = R.capture_into(gd.TorchDecodeOps, g, both, None, "unit")
    for _ in range(3):
        a.normal_(), b.normal_()
        g.replay()
        assert torch.equal(out, a @ b + b @ a)
    _healthy_after()


def _fail_if_capturing():
    if torch.cuda.is_current_stream_capturing():
        torch.cuda.synchronize()                                          # not permitted while capturing: invalidates the capture HERE, mid-body


def test_failure_after_host_mutation_is_applied_once(monkeypatch):
    """the body mutates host state (counters, a nested dict kept by reference elsewhere, a new key) and THEN the capture fails:
    the snapshot puts it back, the eager rerun applies it once, nested dict identity is kept"""
    monkeypatch.setattr(R.Round, "_may_warm", lambda self: False)                      # capture on the first call, so the failure is the very first application
    inner = {"n": 0}
    st = {"n": 0, "kv": inner}

    def fn():
        st["n"] += 1; inner["n"] += 1; st["tmp"] = 1
        st["kv"] = {"n": -1}                                             # a body that even rebinds a nested dict
        st["kv"] = inner
        _fail_if_capturing()
        return torch.ones(3, device="cuda") * st["n"]

    before = gd.CAPTURE_FALLBACKS["GraphFn"]
    g = gd.GraphFn(fn, warmups=0, states=lambda: [st])
    out = g.run()                                                        # capture fails after the mutation -> restore -> eager once
    assert gd.CAPTURE_FALLBACKS["GraphFn"] == before + 1
    assert st["n"] == 1 and inner["n"] == 1 and st["kv"] is inner
    assert torch.equal(out, torch.ones(3, device="cuda"))
    g.run()                                                              # eager-only key: one more application, not two
    assert st["n"] == 2 and inner["n"] == 2
    _healthy_after()


def test_failure_after_rng_draw_keeps_the_rng_sequence(monkeypatch):
    """sampled spec: a capture that drew random numbers and failed must leave the CUDA generator where it was, so the eager rerun draws
    exactly what an eager run would have (eager-identical, not only distribution-valid)"""
    monkeypatch.setattr(R.Round, "_may_warm", lambda self: False)
    torch.manual_seed(123)
    ref = [torch.rand(5, device="cuda").clone() for _ in range(3)]

    def fn():
        x = torch.rand(5, device="cuda")
        _fail_if_capturing()
        return x

    before = gd.CAPTURE_FALLBACKS["GraphFn"]
    torch.manual_seed(123)
    g = gd.GraphFn(fn, warmups=0)
    got = [g.run().clone() for _ in range(2)] + [torch.rand(5, device="cuda").clone()]
    assert gd.CAPTURE_FALLBACKS["GraphFn"] == before + 1
    for a, b in zip(got, ref):
        assert torch.equal(a, b)
    _healthy_after()


def _lazy_body(cache, x, y, fail=False):
    def fn():
        if "w" not in cache:                                             # a lazy derived device tensor, first built on the first call
            cache["built_while_capturing"] = torch.cuda.is_current_stream_capturing()
            cache["w"] = x * 2
        if fail:
            _fail_if_capturing()
        return cache["w"] + y
    return fn


def test_lazy_cache_with_capture_warm_is_built_eagerly(monkeypatch):
    """warm-up (always on): a new capture key runs eagerly once first, so a lazy cache is built by a real kernel, never inside a capture;
    the replays then match eager on every step"""
    x = torch.randn(256, device="cuda"); y = torch.zeros(256, device="cuda"); cache = {}
    w0 = gd.CAPTURE_WARMUPS["GraphFn"]
    g = gd.GraphFn(_lazy_body(cache, x, y), warmups=0)
    for step in range(4):
        y.fill_(float(step))                                             # inputs written in place before run(), as the engine does
        out = g.run().clone()
        assert torch.equal(out, x * 2 + step)
    assert cache["built_while_capturing"] is False
    assert gd.CAPTURE_WARMUPS["GraphFn"] == w0 + 1 and g.n_capture == 1 and g.n_replay == 3
    h = gd.capture_warmups()
    assert h["enabled"] and h["count"] >= 1 and h["ms_mean"] is not None


def test_lazy_cache_with_capture_warm_survives_a_failed_capture(monkeypatch):
    x = torch.randn(256, device="cuda"); y = torch.zeros(256, device="cuda"); cache = {}
    g = gd.GraphFn(_lazy_body(cache, x, y, fail=True), warmups=0)
    for step in range(3):
        y.fill_(float(step))
        assert torch.equal(g.run(), x * 2 + step)                        # warm-up builds the cache; the failed capture falls back on a computed cache
    assert cache["built_while_capturing"] is False


@pytest.mark.xfail(strict=False, reason="documents the hazard the capture warm-up removes: without it a lazy cache first built INSIDE a capture "
                                        "holds memory no kernel ever wrote when that capture fails; the eager rerun then reads garbage")
def test_lazy_cache_without_capture_warm_after_failed_capture(monkeypatch):
    monkeypatch.setattr(R.Round, "_may_warm", lambda self: False)
    x = torch.randn(256, device="cuda"); y = torch.zeros(256, device="cuda"); cache = {}
    g = gd.GraphFn(_lazy_body(cache, x, y, fail=True), warmups=0)
    out = g.run()
    assert cache["built_while_capturing"] is True
    assert torch.equal(out, x * 2)


def test_batch_graph_decode_injected_failure(monkeypatch):
    """BatchGraphDecode (the batched spec verify of the 4u cascade): same logits as eager on every step, state ints fixed, next requests fine"""
    import types
    import kyojin_core.graph.batch as gb
    W = torch.randn(8, 32, device="cuda")

    def fake_run_batch(execs, rows=1, tokens=None, pos=None, **kw):
        lg = W[tokens % 8] + pos[:, None].float()
        return {"logits": lg}
    monkeypatch.setattr(gb, "run_batch", fake_run_batch)
    execs = [types.SimpleNamespace(state={}) for _ in range(2)]
    monkeypatch.setitem(R.INJECT, ("BatchGraphDecode", R.INJECT_SEEN["BatchGraphDecode"] + 1), "head")
    before = gd.CAPTURE_FALLBACKS["BatchGraphDecode"]
    bv = gd.BatchGraphDecode(execs, warmups=1, rows=3)
    for step in range(4):
        toks = torch.arange(6, device="cuda") + step
        poss = [10 + step, 20 + step]
        out = bv.run(toks, poss).clone()
        exp = W[toks % 8] + torch.tensor([p + j for p in poss for j in range(3)], device="cuda")[:, None].float()
        assert torch.equal(out, exp)
    assert gd.CAPTURE_FALLBACKS["BatchGraphDecode"] == before + 1
    assert bv.n_replay == 0
    _healthy_after()
    R.INJECT.clear()
    bv2 = gd.BatchGraphDecode(execs, warmups=1, rows=3)                  # the next engine graph captures and replays normally
    for step in range(3):
        toks = torch.arange(6, device="cuda") + step
        poss = [10 + step, 20 + step]
        out = bv2.run(toks, poss).clone()
        exp = W[toks % 8] + torch.tensor([p + j for p in poss for j in range(3)], device="cuda")[:, None].float()
        assert torch.equal(out, exp)
    assert bv2.n_replay == 2


def test_warmup_loop_terminates_on_eager_only_key(monkeypatch):
    """the MTP warm-ups loop 'until the graph replayed'; a failed capture makes the key eager-only (never replays): settled() must end the loop
    (the inject drill hung the server in warm-up on exactly this)"""
    monkeypatch.setitem(R.INJECT, ("GraphFn", R.INJECT_SEEN["GraphFn"] + 1), "head")
    x = torch.randn(16, device="cuda")
    g = gd.GraphFn(lambda: x * 3, warmups=2)
    n = 0
    while not g.settled():
        g.run(); n += 1
        assert n < 10, "warm-up loop did not terminate"
    assert g.n_replay == 0 and g.n_capture == 1
    R.INJECT.clear()
    g2 = gd.GraphFn(lambda: x * 3, warmups=2)
    n = 0
    while not g2.settled():
        g2.run(); n += 1
        assert n < 10
    assert g2.n_replay == 1


def test_inject_parser(monkeypatch):
    monkeypatch.setitem(R.INJECT, ("GraphFn", 2), "head")
    monkeypatch.setitem(R.INJECT, ("BatchGraphDecode", 1), "head")
    monkeypatch.setitem(R.INJECT, ("GraphDecode", 3), "body")
    assert R.inject_fault("GraphFn", 2) == "head" and R.inject_fault("GraphFn", 1) is None
    assert R.inject_fault("BatchGraphDecode", 1) == "head" and R.inject_fault("MixGraphDecode", 1) is None
    assert R.inject_fault("GraphDecode", 3) == "body" and R.inject_fault("GraphDecode", 2) is None


_NATIVE_DRILL = r'''
import os, torch
import kyojin_core.backends.cuda.graph_decode as gd
from kyojin_core.engine import graph_decode_ops as R  # noqa: E402
from kyojin_core.ext import load_ext
E = load_ext()
x = torch.randn(8, 256, device="cuda", dtype=torch.half); y = torch.empty_like(x)
def fn():
    E.had_r_128(x, y, None, None, 1.0)                              # native launch + cuda_check(cudaPeekAtLastError())
    return y
ref = fn().clone()
R.INJECT[("GraphFn", R.INJECT_SEEN["GraphFn"] + 1)] = "body"
g = gd.GraphFn(fn, warmups=1)
outs = [g.run().clone() for _ in range(3)]
assert gd.CAPTURE_FALLBACKS["GraphFn"] == 1, gd.capture_fallbacks()
assert all(torch.equal(o, ref) for o in outs)
R.INJECT.clear()
g2 = gd.GraphFn(fn, warmups=1)
outs2 = [g2.run().clone() for _ in range(3)]
assert g2.n_replay == 2 and all(torch.equal(o, ref) for o in outs2)
torch.cuda.synchronize()
print("DRILL_OK", gd.capture_fallbacks()["last_error"])
'''


def test_native_launch_error_inside_a_capture_falls_back_instead_of_exiting():
    """the capture is invalidated, then the FIRST launch that sees it is a native one (cuda_check after the kernel): gpu_assert must throw a
    Python RuntimeError the fallback unwinds, never exit() the process (4c F1: exit 133 = cudaErrorStreamCaptureInvalidated 901 & 0xff).
    Subprocess, so a pre-fix exit() is a clean test failure."""
    import os, subprocess, sys
    from kyojin_core.ext import has_native_ext
    if not has_native_ext():
        pytest.skip("needs the native kyojin_ext build")
    r = subprocess.run([sys.executable, "-c", _NATIVE_DRILL], capture_output=True, text=True, timeout=300, env=dict(os.environ))
    assert r.returncode == 0 and "DRILL_OK" in r.stdout, (r.returncode, r.stdout[-400:], r.stderr[-1500:])
    assert "GPU assert" in r.stderr                                          # the native check saw the invalidated capture, and the process lived
