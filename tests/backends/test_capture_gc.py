"""graph_decode_ops.capture_into keeps the Python gc off for the whole capture (ctx.__enter__ .. capture_end) and restores the caller's gc state after it,
on success and on every failure path. A gc pass inside a capture can free a cycle that holds an older CUDAGraph, whose CUDAGraph::reset then
invalidates the capture in progress ('operation not permitted when stream is capturing (function reset)'). CPU: the CUDA calls are faked."""
import gc

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_graph_decode_ops import TorchDecodeOps as T  # noqa: E402
from kyojin_core.engine import graph_decode_ops as R  # noqa: E402


class _Ctx:
    def __init__(self, g, pool=None):
        self.stream_ctx = self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _G:
    def __init__(self, fail=False):
        self.fail = fail

    def capture_end(self):
        if self.fail:
            raise RuntimeError("capture invalidated")

    def pool(self):
        return 0


@pytest.fixture
def fake_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "graph", _Ctx)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: None)
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda s: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(T, "reset_generator_capture", lambda: None)
    monkeypatch.setattr(torch._C, "_cuda_endAllocateToPool", lambda *a: None, raising=False)
    was = gc.isenabled()
    yield
    gc.enable() if was else gc.disable()


def _capture(g, body):
    seen = []

    def fn():
        seen.append(gc.isenabled())
        return body()
    return R.capture_into(T, g, fn, None, "unit"), seen


def test_gc_is_off_during_the_capture_and_back_on_after(fake_cuda):
    gc.enable()
    out, seen = _capture(_G(), lambda: "out")
    assert out == "out" and seen == [False] and gc.isenabled()


@pytest.mark.parametrize("where", ["body", "capture_end"])
def test_gc_is_restored_when_the_capture_fails(fake_cuda, where):
    gc.enable()

    def boom():
        raise RuntimeError("op not permitted while capturing")
    out, seen = _capture(_G(fail=where == "capture_end"), boom if where == "body" else (lambda: "out"))
    assert out is None and seen == [False] and gc.isenabled()


def test_a_caller_disabled_gc_stays_disabled(fake_cuda):
    gc.disable()
    out, seen = _capture(_G(), lambda: "out")
    assert out == "out" and seen == [False] and not gc.isenabled()


def test_gc_check_catches_a_capture_without_gc_off(fake_cuda, monkeypatch):
    class _NoOffGc:                                                          # mutation: the pre-fix capture_into (gc left on)
        isenabled = staticmethod(gc.isenabled)
        enable = staticmethod(gc.enable)

        @staticmethod
        def disable():
            pass
    monkeypatch.setattr(R, "gc", _NoOffGc)
    gc.enable()
    _, seen = _capture(_G(), lambda: "out")
    assert seen == [True]

