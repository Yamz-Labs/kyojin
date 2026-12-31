"""Persisted per-arch GEMM selection (torch TunableOp results) applied to PREFILL only.

Offline `tools/gemm_tune.py PACK` benchmarks the prefill GEMM shapes of a model once and writes ~/.cache/kyojin/tunableop_<arch>.csv
(override: KYOJIN_TUNABLE_FILE; with no user file, the validated per-arch file shipped in backends/tunable/ is used). At run time the file is read lazily on the first multi-token prefill chunk and TunableOp is enabled
(lookup only, no tuning) for the duration of that chunk; decode/graph-captured steps never see it. No file, a non-HIP device, or
KYOJIN_TUNABLEOP=0 -> nothing happens. Of the user and shipped files, the first whose validators equal the running torch/ROCm/arch is
used (kyojin_core.tune.tunableop.choose): a stale user tune no longer hides a valid shipped file; none valid -> default kernels."""
from __future__ import annotations

import contextlib
import os

_state = {"on": None}


def cache_path() -> str:
    p = os.environ.get("KYOJIN_TUNABLE_FILE")
    if p:
        return p
    import torch
    from kyojin_core.tune import tunableop
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    return resolve(arch, tunableop.runtime_validators())


def resolve(arch: str, runtime: dict | None = None) -> str:
    """the user's own tune (~/.cache/kyojin) wins; else the validated file shipped in the package (backends/tunable/), if any. With the
    running stack's validators (runtime), a file whose validators differ is passed over"""
    from kyojin_core.tune.tunableop import resolve_tunable_path
    return resolve_tunable_path(arch, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tunable"), runtime)


def _init() -> bool:
    try:
        import torch
        from kyojin_core.backends import caps
        if not caps.current(torch).blas_tuning_file:
            return False
        path = cache_path()
        if not os.path.isfile(path):
            return False
        import torch.cuda.tunable as tu
        tu.set_filename(path, insert_device_ordinal=False)
        tu.tuning_enable(False)
        return bool(tu.read_file()) and len(tu.get_results()) > 0
    except Exception:
        return False


def active() -> bool:
    if os.environ.get("KYOJIN_TUNABLEOP", "1") == "0":          # kill switch read live (per chunk); only the file load is cached
        return False
    if _state["on"] is None:
        _state["on"] = _init()
    return _state["on"]


@contextlib.contextmanager
def prefill_scope(n_tokens: int, device=None):
    """TunableOp lookup on for a multi-token chunk, off again after (decode keeps the default kernels). A run on the CPU
    (device) never asks: the lookup itself opens the card"""
    if n_tokens < 2 or getattr(device, "type", None) == "cpu" or not active():
        yield
        return
    import torch.cuda.tunable as tu
    tu.enable(True)
    try:
        yield
    finally:
        tu.enable(False)


def _tuned_shapes(path: str) -> frozenset:
    """(n, m, k) of the fp16 TN GEMMs the file holds a selection for (rows `GemmTunableOp_Half_TN,tn_<n>_<m>_<k>_ld_...`)"""
    from kyojin_core.tune.tunableop import tuned_half_tn_shapes
    return tuned_half_tn_shapes(path)


def tuned_tn(n: int, m: int, k: int) -> bool:
    """True when a prefill F.linear(x [m, k], w [n, k]) in fp16 runs the file's tuned kernel (TunableOp active and the exact shape
    in the file); False -> the BLAS default kernel. TunableOp keys on the exact m, so a prompt's last chunk (any length) is not tuned."""
    if not active():
        return False
    sh = _state.get("shapes")
    if sh is None:
        try:
            sh = _tuned_shapes(cache_path())
        except Exception:
            sh = frozenset()
        _state["shapes"] = sh
    return (int(n), int(m), int(k)) in sh
