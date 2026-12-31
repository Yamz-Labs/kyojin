# SPDX-License-Identifier: MIT
"""Backend-neutral helpers and shared contracts for `kyojin_core/backends/`.

MUST remain free of `torch`, `mlx`, `triton`, `pycuda`, `cupy`, and `Metal` imports.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any



def make_env_flag(env_name: str, default: str = "0", *, exact: str | None = None) -> Callable[[], bool]:
    """Build a zero-arg flag function reading `os.environ.get(env_name, default)`."""
    if exact is not None:

        def flag() -> bool:
            return os.environ.get(env_name, default) == exact

        return flag

    def flag() -> bool:
        return os.environ.get(env_name, default) not in ("0", "")

    return flag


def make_const_flag(value: bool, doc: str = "") -> Callable[[], bool]:
    """Build a zero-arg constant boolean flag function."""

    def flag() -> bool:
        return value

    if doc:
        flag.__doc__ = doc
    return flag


def make_flag_eq(reader: Callable[[str], Any], key: str, expected: str = "1") -> Callable[[], bool]:
    """Build a zero-arg predicate checking `reader(key) == expected`."""

    def flag() -> bool:
        return reader(key) == expected

    return flag


def make_cap_flag(getter: Callable[[], Any], attr: str, doc: str = "") -> Callable[[], bool]:
    """Build a zero-arg predicate reading `bool(getattr(getter(), attr))`."""

    def flag() -> bool:
        return bool(getattr(getter(), attr))

    if doc:
        flag.__doc__ = doc
    return flag


def make_device_cap_flag(getter: Callable[[Any], Any], attr: str) -> Callable[[Any], bool]:
    """Build a single-arg device predicate reading `bool(getattr(getter(device), attr))`."""

    def flag(device: Any) -> bool:
        return bool(getattr(getter(device), attr))

    return flag


def make_min_rows_flag(min_rows: int) -> Callable[[int], bool]:
    """Build a single-arg predicate checking `T >= min_rows`."""

    def flag(T: int) -> bool:
        return T >= min_rows

    return flag


def make_metal_gpu_flag(get_mx: Callable[[], Any]) -> Callable[[], bool]:
    """Build a zero-arg predicate that is True when MLX is on GPU and Metal is available."""

    def flag() -> bool:
        mx = get_mx()
        return mx.default_device() == mx.gpu and mx.metal.is_available()

    return flag


def group_gemv_f32acc_supported(x: Any, weight: Any, groups: int) -> bool:
    """Backend-neutral shape/dtype eligibility for fp32-accumulated grouped GEMV."""
    return (
        dtype_name(x) == "float32"
        and dtype_name(weight) in ("bfloat16", "float16", "float32")
        and x.ndim == 2
        and weight.ndim == 2
        and weight.shape[0] % groups == 0
        and x.shape[1] == groups * weight.shape[1]
        and x.shape[0] >= 1
    )


def swa_comp_supported(hd: int, T: int, ratio: int) -> bool:
    """Backend-neutral shape eligibility for fused SWA compressor updates."""
    return hd % 32 == 0 and hd <= 1024 and 1 <= T <= ratio


def tq_kv_eligible(spec: dict, cfg: dict | None) -> bool:
    """A graph state spec that takes the TQ cache under `cfg` (shapes only)."""
    from kyojin_core.kv.tq_format import gqa_spec_ok, supported

    if cfg is None or not isinstance(spec, dict) or spec.get("kind") != "kv" or not gqa_spec_ok(spec):
        return False
    hd = int(spec["head_dim"])
    return supported(hd, cfg["kbits"]) and supported(hd, cfg["vbits"])


def make_state_factory(factory_fn: Callable[[Any, dict], Any]) -> Callable[[Any, dict], Any]:
    """Bind a backend `new_state(slot, spec)` dispatch function."""

    def new_state(slot: Any, spec: dict):
        return factory_fn(slot, spec)

    return new_state


def make_fused_patterns(entries: Sequence[tuple[str, Sequence[str], Callable[..., Any]]]) -> Callable[[], list[tuple[str, tuple[str, ...], Callable[..., Any]]]]:
    """Build a zero-arg `fused_patterns()` returning `[(name, tuple(blocks), fn), ...]`."""
    normalized = [(name, tuple(blocks), fn) for name, blocks, fn in entries]

    def fused_patterns():
        return list(normalized)

    return fused_patterns


def is_pow2(n: int) -> bool:
    """True when `n` is a positive integer power of two."""
    return n > 0 and (n & (n - 1)) == 0


def dtype_name(x: Any) -> str:
    """Short dtype name of a framework array/tensor (e.g. 'float16', 'bfloat16', 'uint8')."""
    return str(x.dtype).split(".")[-1]


def zero_bytes():
    """Empty flat uint8 numpy array."""
    import numpy as np

    return np.zeros(0, np.uint8)


def make_to_bytes(convert: Callable[[Any], tuple[Any, str, list[int]]]):
    """Build a codec `to_bytes(x)` function delegating framework byte extraction to `convert`."""

    def to_bytes(x: Any):
        """(flat uint8 numpy view of the array bytes, dtype name, shape)"""
        return convert(x)

    return to_bytes


def make_from_bytes(convert: Callable[[Any, str, Sequence[int], Any], Any]):
    """Build a codec `from_bytes(raw, dt, shape, device=None)` function delegating to `convert`."""

    def from_bytes(raw: Any, dt: str, shape: Sequence[int], device: Any = None):
        """the array back from its bytes on `device` (None / 'cpu': the host)"""
        return convert(raw, dt, shape, device)

    return from_bytes


def make_project_out(
    *,
    key_fn: Callable[[Any], Any],
    convert_r: Callable[[Any, Any], Any],
    fused_fn: Callable[[Any, Any, float], Any] | None = None,
    to_f32: Callable[[Any], Any],
    cast_to: Callable[[Any, Any], Any],
):
    """Build an ablation `project_out(y, R, w, cache)` sharing caching, fused dispatch, and fallback math.
    fused_fn(y2 [rows, D], R, w): the one-launch portable kernel (ext/csrc portable_project_out_core), None outside its contract."""

    def project_out(y: Any, R: Any, w: float, cache: dict[Any, Any]):
        k = key_fn(y)
        rd = cache.get(k)
        if rd is None:
            rd = cache[k] = convert_r(R, y)
        if fused_fn is not None:
            out = fused_fn(y.reshape(-1, y.shape[-1]), rd, w)
            if out is not None:
                return out.reshape(y.shape)
        z = to_f32(y)
        return cast_to(z - w * ((z @ rd.T) @ rd), y.dtype)

    return project_out


def resolve_stream_dtype_name(
    raw: str | None,
    *,
    mapping: Mapping[str, str],
    default: str | None = None,
    auto_fn: Callable[[Any], str] | None = None,
    dev: Any = None,
    strict: bool = False,
    flag_label: str = "",
) -> str:
    """Resolve a stream-dtype flag string to a framework dtype attribute name."""
    v = (raw or default or "").strip().lower()
    if v == "auto" and auto_fn is not None:
        v = auto_fn(dev)
    if v in mapping:
        return mapping[v]
    if strict:
        raise ValueError(f"{flag_label}={v!r}: one of {sorted(mapping)}")
    if default is None:
        raise ValueError(f"Unsupported stream dtype {v!r}")
    return default


def make_stream_dtype(
    *,
    read_flag: Callable[[], str | None],
    resolve_attr: Callable[[str], Any],
    mapping: Mapping[str, str],
    default: str,
    auto_fn: Callable[[Any], str] | None = None,
    strict: bool = False,
    flag_label: str = "",
    doc: str = "",
):
    """Build a backend `stream_dtype` function backed by `resolve_stream_dtype_name`."""
    if auto_fn is not None:

        def stream_dtype(dev: Any = None):
            name = resolve_stream_dtype_name(
                read_flag(),
                mapping=mapping,
                default=default,
                auto_fn=auto_fn,
                dev=dev,
                strict=strict,
                flag_label=flag_label,
            )
            return resolve_attr(name)

    else:

        def stream_dtype():
            name = resolve_stream_dtype_name(
                read_flag(),
                mapping=mapping,
                default=default,
                strict=strict,
                flag_label=flag_label,
            )
            return resolve_attr(name)

    if doc:
        stream_dtype.__doc__ = doc
    return stream_dtype
