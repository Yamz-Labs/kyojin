# SPDX-License-Identifier: MIT
"""Backend registry: the ONE table from a backend kind to its class. This is the backend selection entry, the only common place where a
device name selects code; every caller (add/wire.load_backend, add/wire.implemented_features, kyojin-fastpath) reads it.

Entry fields: the class (module + name, imported on demand), the extension and fused-pattern modules of its chain (paths under kyojin_core/,
read statically by kyojin-fastpath), and which tools the kind is wired into (`wire`: add/wire.load_backend builds it; `features`: its methods
declare the implemented catalog features; `fastpath`: kyojin-fastpath analyses it). Importing this module imports nothing heavy."""
from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    module: str
    cls: str
    exts: tuple = ()
    patterns: tuple = ()
    wire: bool = False
    features: bool = False
    fastpath: bool = False
    compiles: bool = False          # kyojin-fastpath --compiled: generic ops of this backend run inside one compiled program

    @property
    def path(self) -> str:
        """the class's file under kyojin_core/"""
        return self.module.split(".", 1)[1].replace(".", "/") + ".py"


_TORCH_PATTERNS = ("backends/torch_patterns.py",)
REGISTRY = dict(
    torch_ref=Entry("kyojin_core.backends.torch_ref", "TorchRef", wire=True),
    mlx=Entry("kyojin_core.backends.mlx", "MLXBackend", ("backends/mlx_ext.py",), ("backends/mlx_patterns.py",), fastpath=True,
              compiles=True),
    cuda=Entry("kyojin_core.backends.cuda.backend", "CudaBackend", ("backends/exl3_kernels.py",),
               _TORCH_PATTERNS, wire=True, features=True, fastpath=True),
    rocm=Entry("kyojin_core.backends.torch_rocm", "TorchRocmBackend", ("backends/exl3_kernels.py",),
               _TORCH_PATTERNS, wire=True, features=True, fastpath=True),
)


# array framework -> (graph op table: module + class, server runtime adapter module); graph/ops.get_ops and engine/runtime_iface.get_runtime
# import them on demand, a new framework adds a row here
FRAMEWORKS = dict(
    mlx=dict(traces=True, ops=("kyojin_core.backends.mlx_graph_ops", "MlxOps"), runtime="kyojin_core.backends.mlx_server_runtime"),
    torch=dict(traces=False, ops=("kyojin_core.backends.torch_graph_ops", "TorchOps"), runtime="kyojin_core.backends.torch_server_runtime"),
)


# framework calls kyojin-fastpath reads statically: fused / vendor kernel calls (a name, or a prefix ending in '.') and host syncs
KERNEL_CALLS = ("mx.fast.", "mx.quantized_matmul", "mx.gather_qmm", "mx.gather_mm", "mx.compile", "mx.qqmm")
SYNC_CALLS = ("mx.eval", "torch.cuda.synchronize", "torch.cuda.current_stream().synchronize")


def kinds(tool: str) -> list:
    """the kinds wired into `tool` ('wire' | 'features' | 'fastpath')"""
    return sorted(k for k, e in REGISTRY.items() if getattr(e, tool))


def backend_class(kind: str, tool: str | None = "wire"):
    """the class of `kind`; KeyError when the kind is not wired into `tool` (tool=None: any kind)"""
    e = REGISTRY.get(kind)
    if e is None or (tool is not None and not getattr(e, tool)):
        raise KeyError(kind)
    return getattr(importlib.import_module(e.module), e.cls)


# array-framework tag (the KV file skeleton's array kind: TAG of a codec module) -> the module coding its state arrays to / from bytes for the disk
# KV tier (engine/kv_disk: TYPES = class names of the framework's arrays, to_bytes / from_bytes / dtype). The common tier asks the codec by tag;
# a new framework adds a row here, never a branch in engine/.
ARRAY_CODECS = dict(torch="kyojin_core.backends.torch_codec", mx="kyojin_core.backends.mlx_codec")


def array_codec(tag: str):
    """the disk KV array codec of `tag` (None: not a framework array)"""
    name = ARRAY_CODECS.get(tag)
    return None if name is None else importlib.import_module(name)


# top-level module of the array framework -> its codec tag (the module is not the tag: mlx.core.array is tag "mx")
ARRAY_MODULES = dict(torch="torch", mlx="mx")


def array_tag(x) -> str | None:
    """the disk KV array tag of a state array `x` (None: not a framework array)"""
    t = type(x)
    c = array_codec(ARRAY_MODULES.get((t.__module__ or "").split(".")[0]))
    return c.TAG if (c is not None and t.__name__ in c.TYPES) else None


# array framework -> the module naming the env variables only its serving engine reads (ENGINE: label, ONLY: {name: what}); the server
# names the set ones at load on a backend of another framework (server/env_scope) instead of a silent no-op
ENGINE_ENV = dict(mlx="kyojin_core.backends.mlx_env")


def engine_env(framework: str):
    """the engine-only env table of `framework`"""
    return importlib.import_module(ENGINE_ENV[framework])


# backend kind -> the module declaring its KV store formats (KV_FORMATS: the formats it stores, smallest first; kv_format_env(bits, sink,
# window): the env selecting one), read by engine/ctx_plan. A kind without one stores fp16 only. Importing them imports nothing heavy.
KV_CAPS = dict(mlx="kyojin_core.backends.mlx_kv_caps", cuda="kyojin_core.backends.torch_kv_caps", rocm="kyojin_core.backends.torch_kv_caps")


def kv_caps(device):
    """the KV store capabilities of the serving engine of `device`; None = fp16 only"""
    name = KV_CAPS.get(device_kind(device))
    return None if name is None else importlib.import_module(name)


# --device string -> backend kind (prefix match, first row wins); any other device is the torch reference on the host
DEVICES = (("mlx", "mlx"), ("cuda", "cuda"), ("rocm", "rocm"), ("hip", "rocm"))
# serving-engine features of a backend kind that a CLI knob depends on (server/v1_flags): ced_prefill = CED prefill (KYOJIN_CED*),
# native_engine = the backend ships its own serving engine (no torch server path), draft_conf = the draft head's confidence cut (KYOJIN_DSPARK_CONF),
# tq_kv = the TurboQuant KV pool (KYOJIN_TQ), kvwin = fp16 sink + window ring on the packed KV cache (KYOJIN_KVWIN)
ENGINE_FEATURES = dict(
    mlx=frozenset({"native_engine", "ced_prefill", "draft_conf", "tq_kv"}),
    cuda=frozenset({"draft_conf", "tq_kv", "kvwin"}),
    rocm=frozenset({"draft_conf", "tq_kv", "kvwin"}),
    torch_ref=frozenset({"draft_conf", "kvwin"}),
)


def device_kind(device) -> str:
    """the backend kind a --device string selects"""
    d = str(device).strip().lower()
    return next((k for p, k in DEVICES if d.startswith(p)), "torch_ref")


def has(device, feature: str) -> bool:
    """the serving engine of `device` has `feature` (ENGINE_FEATURES)"""
    return feature in ENGINE_FEATURES.get(device_kind(device), ())


def devices_with(feature: str) -> list:
    """the --device names whose serving engine has `feature`, for messages"""
    return [p for p, k in DEVICES if feature in ENGINE_FEATURES.get(k, ())]


def graph_backend(device):
    """the Runtime that serves `device` on the graph path (server/graph_engine asks it, never names a runtime)"""
    from kyojin_core.backends.torch_serve import RUNTIMES
    return next(r for r in RUNTIMES if r.claims(device))
