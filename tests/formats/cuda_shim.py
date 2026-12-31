"""The CUDA serving path on a machine without a card: the real loader, binder and CUDA backend, with every torch call asked for device `cuda` run on the
CPU, and a native extension of one kernel (the EXL3 GEMM, by the reference decoder). What it proves is the Python between the pack and the kernels:
routes, constructors, signatures, dtypes, shapes. The kernels themselves are proved on the card."""
from __future__ import annotations

import contextlib
import io
from types import SimpleNamespace

import torch
from torch.overrides import TorchFunctionMode


def _cpu(v):
    if isinstance(v, str) and v.startswith("cuda"):
        return "cpu"
    return torch.device("cpu") if isinstance(v, torch.device) and v.type == "cuda" else v


class CudaOnCpu(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        return func(*[_cpu(a) for a in args], **{k: _cpu(v) for k, v in (kwargs or {}).items()})


class Ext:
    """the native extension's exl3_gemm; any other kernel is absent, as in a build without it"""

    @staticmethod
    def exl3_gemm(x, trellis, y, suh, a_had, svh, _a, mcg, mul1, _b):
        from kyojin_core.ref import exl3
        w = exl3.dequant(trellis, suh, svh, 1 if mcg else 2 if mul1 else 0, "float32")          # [in, out]
        y.copy_(x.float() @ w)


def install(monkeypatch):
    from kyojin_core import ext
    from kyojin_core.backends import torch_static_store
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as row
    from kyojin_core.ext.exl3_linear import LinearEXL3
    monkeypatch.setattr(torch_static_store.StaticKern, "early", lambda *a: None)          # the triton split-K prompt attention: the SDPA route instead
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(ext, "_EXT", Ext())
    monkeypatch.setattr(ext, "_EXT_NATIVE", True)
    monkeypatch.setattr(ext, "_find_native_so", lambda: "shim")
    monkeypatch.setattr(row, "_SERVED", {"native": True, "obj": SimpleNamespace(ext=ext._EXT, LinearEXL3=LinearEXL3)})       # the recurrent kernels need triton


def logits(path: str, ids: list):
    """([len(ids), vocab] logits, backend name) of the pack loaded by the server's load_pack for device `cuda`"""
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.graph_engine import load_pack
    with CudaOnCpu(), contextlib.redirect_stderr(io.StringIO()):
        pk = load_pack(path, "cuda")
        ex = Executor(pk.graph, pk.backend, pk.weights, pk.new_state)
        lg = ex.run(tokens=torch.tensor(ids), pos=torch.arange(len(ids)), head_rows="all")["logits"].float()
    return lg, type(pk.backend).__name__
