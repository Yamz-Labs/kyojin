# SPDX-License-Identifier: MIT
"""Unified Op registry for GEMM and decode-attention tuning/dispatch targets.

Registers the four existing runtime modules as `kyojin_core.tune.core.Op` entries without
altering their existing control flow, defaults, or picks:
  - dense_gemm_idle    -> kyojin_core.server.gemm_idle
  - tunableop_gemm     -> kyojin_core.backends.gemm_tune
  - dense_prefill_gemm -> kyojin_core.ext.dense_tune
  - decode_attn        -> kyojin_core.attn_dispatch
"""
from __future__ import annotations

from typing import Any, Callable

from kyojin_core import attn_dispatch
from kyojin_core.backends import gemm_tune, kpool_mla_op, triton_dsa_ops, triton_qsa_op
from kyojin_core.ext import dense_tune
from kyojin_core.server import gemm_idle

from .core import Close, Exact, Op


class _ExactValue:
    """Exact equality check for discrete dispatch values (e.g. kernel family identifiers)."""

    def __call__(self, be, ref, out) -> bool:
        return ref == out

    def __repr__(self) -> str:
        return "exact_value"


def _quiet_log(_msg: str) -> None:
    return None


# ------------------------------------------------------------------------------------------------ dense_gemm_idle
def _dense_gemm_idle_make_inputs(key) -> tuple:
    if callable(key):
        return (key,)
    if isinstance(key, (tuple, list)) and key and callable(key[-1]):
        return (key[-1],)
    return (None,)


def _dense_gemm_idle_run(log=None) -> int:
    return gemm_idle.tune_one(log=log)


def _dense_gemm_idle_passthrough(log=None) -> int:
    return 0


def dense_gemm_idle_pending() -> int:
    return gemm_idle.pending()


def dense_gemm_idle_wait(cv, busy, timeout: float = 1.0, log=None) -> None:
    gemm_idle.idle_wait(cv, busy, timeout=timeout, log=log)


DENSE_GEMM_IDLE_OP = Op(
    name="dense_gemm_idle",
    version=1,
    variants={
        "idle": _dense_gemm_idle_run,
        "passthrough": _dense_gemm_idle_passthrough,
    },
    reference="idle",
    check=Exact(),
    make_inputs=_dense_gemm_idle_make_inputs,
)


# ------------------------------------------------------------------------------------------------ tunableop_gemm
def _tunableop_extract_tokens(key) -> int:
    if isinstance(key, (tuple, list)):
        if not key:
            return 1
        head = key[0] if callable(key[-1]) else key[-1]
        return int(head)
    return int(key) if key is not None else 1


def _tunableop_make_inputs(key) -> tuple[int, Callable[[], Any]]:
    n_tokens = _tunableop_extract_tokens(key)
    if isinstance(key, (tuple, list)) and len(key) >= 2 and callable(key[-1]):
        return (n_tokens, key[-1])
    val = float(n_tokens)
    return (n_tokens, lambda: [val])


def _tunableop_prefill_scope(n_tokens: int, fn: Callable[[], Any]):
    with gemm_tune.prefill_scope(n_tokens):
        return fn()


def _tunableop_default_kernel(n_tokens: int, fn: Callable[[], Any]):
    return fn()


def tunableop_active() -> bool:
    return gemm_tune.active()


def tunableop_resolve(arch: str) -> str:
    return gemm_tune.resolve(arch)


TUNABLEOP_GEMM_OP = Op(
    name="tunableop_gemm",
    version=1,
    variants={
        "prefill_scope": _tunableop_prefill_scope,
        "default_kernel": _tunableop_default_kernel,
    },
    reference="prefill_scope",
    check=Close(0.0, 1e-2),
    make_inputs=_tunableop_make_inputs,
)


# ------------------------------------------------------------------------------------------------ dense_prefill_gemm
def _dense_prefill_make_inputs(key) -> tuple[float, int, Callable]:
    if key is None or key == ():
        return (30.0, 4096, _quiet_log)
    if isinstance(key, (int, float)):
        return (30.0, int(key), _quiet_log)
    if isinstance(key, (tuple, list)):
        if len(key) == 1:
            return (30.0, int(key[0]), _quiet_log)
        if len(key) == 2:
            return (float(key[0]), int(key[1]), _quiet_log)
        return (float(key[0]), int(key[1]), key[2] if callable(key[2]) else _quiet_log)
    return (30.0, 4096, _quiet_log)


def _dense_prefill_seeded_prime(budget_s: float, max_class: int, log: Callable) -> int:
    done, _elapsed = dense_tune.prime(budget_s=budget_s, max_class=max_class, log=log)
    return int(done)


def _dense_prefill_seed_only(budget_s: float, max_class: int, log: Callable) -> int:
    return int(dense_tune.seed_if_rocm())


def dense_prefill_seed(seed_file=None, path=None) -> int:
    return dense_tune.seed(seed_file=seed_file, path=path)


def dense_prefill_prime(budget_s: float = 30.0, max_class: int = 4096, log=print) -> tuple[int, float]:
    return dense_tune.prime(budget_s=budget_s, max_class=max_class, log=log)


def dense_prefill_tune_path():
    return dense_tune.tune_path()


def dense_prefill_seed_path():
    return dense_tune.seed_path()


DENSE_PREFILL_GEMM_OP = Op(
    name="dense_prefill_gemm",
    version=1,
    variants={
        "seeded_prime": _dense_prefill_seeded_prime,
        "seed_only": _dense_prefill_seed_only,
    },
    reference="seeded_prime",
    check=Exact(),
    make_inputs=_dense_prefill_make_inputs,
)


# ------------------------------------------------------------------------------------------------ decode_attn
_DECODE_ATTN_DEFAULTS = ("mla_decode", 64, 512, 0, True, "cpu", False)


def _decode_attn_parse_key(key) -> tuple[str, int, int, int, bool, str, bool]:
    if isinstance(key, dict):
        return (
            str(key.get("op", _DECODE_ATTN_DEFAULTS[0])),
            int(key.get("heads", _DECODE_ATTN_DEFAULTS[1])),
            int(key.get("dim", _DECODE_ATTN_DEFAULTS[2])),
            int(key.get("n_pool", _DECODE_ATTN_DEFAULTS[3])),
            bool(key.get("post_between", _DECODE_ATTN_DEFAULTS[4])),
            str(key.get("device", _DECODE_ATTN_DEFAULTS[5])),
            bool(key.get("pool_dec_ext", _DECODE_ATTN_DEFAULTS[6])),
        )
    if isinstance(key, str):
        return (key, *_DECODE_ATTN_DEFAULTS[1:])
    if isinstance(key, (tuple, list)):
        padded = list(key[:7]) + list(_DECODE_ATTN_DEFAULTS[len(key):])
        return (
            str(padded[0]),
            int(padded[1]),
            int(padded[2]),
            int(padded[3]),
            bool(padded[4]),
            str(padded[5]),
            bool(padded[6]),
        )
    return _DECODE_ATTN_DEFAULTS


def _decode_attn_auto(
    op_kind: str,
    heads: int,
    dim: int,
    n_pool: int,
    post_between: bool,
    device: str,
    pool_dec_ext: bool,
) -> str:
    return attn_dispatch.attn_impl(
        op_kind,
        heads=heads,
        dim=dim,
        n_pool=n_pool,
        post_between=post_between,
        device=device,
        pool_dec_ext=pool_dec_ext,
    )


def _decode_attn_triton(
    op_kind: str,
    heads: int,
    dim: int,
    n_pool: int,
    post_between: bool,
    device: str,
    pool_dec_ext: bool,
) -> str:
    return "triton"


def _decode_attn_torch(
    op_kind: str,
    heads: int,
    dim: int,
    n_pool: int,
    post_between: bool,
    device: str,
    pool_dec_ext: bool,
) -> str:
    return "torch"


def _decode_attn_fused_pool(
    op_kind: str,
    heads: int,
    dim: int,
    n_pool: int,
    post_between: bool,
    device: str,
    pool_dec_ext: bool,
) -> str:
    return attn_dispatch.attn_impl(
        op_kind,
        heads=heads,
        dim=dim,
        n_pool=n_pool,
        post_between=post_between,
        device=device,
        pool_dec_ext=True,
    )


def _decode_attn_supports(variant: str, key) -> bool:
    op_kind, heads, dim, n_pool, post_between, device, pool_dec_ext = _decode_attn_parse_key(key)
    is_cpu = str(device).startswith("cpu")
    if variant == "torch":
        return True
    if variant == "triton":
        return not is_cpu
    if variant == "fused_pool":
        return (
            not is_cpu
            and bool(pool_dec_ext)
            and op_kind == "swa_pool_decode"
            and heads == 64
            and dim == 512
            and n_pool <= 1024
            and not post_between
        )
    return True


def decode_attn_impl(
    op: str,
    *,
    heads: int = 64,
    dim: int = 512,
    n_pool: int = 0,
    post_between: bool = True,
    device: str = "cpu",
    pool_dec_ext: bool = False,
) -> str:
    return attn_dispatch.attn_impl(
        op,
        heads=heads,
        dim=dim,
        n_pool=n_pool,
        post_between=post_between,
        device=device,
        pool_dec_ext=pool_dec_ext,
    )


def decode_attn_prefill_flash(t_rows: int) -> bool:
    return attn_dispatch.prefill_flash(t_rows)


def decode_attn_coverage() -> dict:
    return attn_dispatch.COVERAGE


DECODE_ATTN_OP = Op(
    name="decode_attn",
    version=1,
    variants={
        "auto": _decode_attn_auto,
        "triton": _decode_attn_triton,
        "torch": _decode_attn_torch,
        "fused_pool": _decode_attn_fused_pool,
    },
    reference="auto",
    check=_ExactValue(),
    make_inputs=_decode_attn_parse_key,
    supports=_decode_attn_supports,
)


# ------------------------------------------------------------------------------------------------ registry
OP_REGISTRY: dict[str, Op] = {}
_OP_META: dict[str, dict[str, str]] = {}


def register_op(op: Op, *, source: str = "", summary: str = "") -> Op:
    """Register an Op in OP_REGISTRY with optional provenance metadata."""
    OP_REGISTRY[op.name] = op
    _OP_META[op.name] = {"source": source, "summary": summary}
    return op


def list_ops() -> list[str]:
    """Return the registered op names in deterministic registration order."""
    return list(OP_REGISTRY.keys())


def get_op(name: str) -> Op:
    """Look up a registered Op by name, raising KeyError if unknown."""
    if name not in OP_REGISTRY:
        raise KeyError(f"unknown tune op {name!r}; registered: {sorted(OP_REGISTRY)}")
    return OP_REGISTRY[name]


def describe_ops() -> dict[str, dict[str, Any]]:
    """Return a JSON-serializable summary of all registered ops and their variants."""
    out: dict[str, dict[str, Any]] = {}
    for name, op in OP_REGISTRY.items():
        meta = _OP_META.get(name, {})
        out[name] = {
            "name": op.name,
            "version": op.version,
            "source": meta.get("source", ""),
            "summary": meta.get("summary", ""),
            "reference": op.reference,
            "variants": list(op.variants.keys()),
            "check": repr(op.check),
            "margin": op.margin,
        }
    return out


register_op(
    DENSE_GEMM_IDLE_OP,
    source="kyojin_core.server.gemm_idle",
    summary="Deferred dense-GEMM tuning executed during idle serving steps.",
)
register_op(
    TUNABLEOP_GEMM_OP,
    source="kyojin_core.backends.gemm_tune",
    summary="Persisted per-arch GEMM solution lookup scoped to multi-token prefill.",
)
register_op(
    DENSE_PREFILL_GEMM_OP,
    source="kyojin_core.ext.dense_tune",
    summary="Seeded and pre-primed dense prefill GEMM cache shapes.",
)
register_op(
    DECODE_ATTN_OP,
    source="kyojin_core.attn_dispatch",
    summary="Unified decode-attention kernel family dispatch by op and shape attrs.",
)
QSA_PREFILL_OP = triton_qsa_op.op_for()
register_op(
    QSA_PREFILL_OP,
    source="kyojin_core.backends.triton_qsa_op",
    summary="Gathered block-sparse QSA prefill attention dispatch.",
)
MLA_FULL_DECODE_OP = kpool_mla_op.MLA_FULL_DECODE_OP
register_op(
    MLA_FULL_DECODE_OP,
    source="kyojin_core.backends.kpool_mla_op",
    summary="Full-context MLA decode (16-bit and Q8 KV) kernel dispatch.",
)
DSA_LAT_GATHER_PF_OP = triton_dsa_ops.DSA_LAT_GATHER_PF_OP
register_op(
    DSA_LAT_GATHER_PF_OP,
    source="kyojin_core.backends.triton_dsa_ops",
    summary="Gathered DSA latent prefill attention dispatch.",
)
SWA_PREFILL_OP = triton_dsa_ops.SWA_PREFILL_OP
register_op(
    SWA_PREFILL_OP,
    source="kyojin_core.backends.triton_dsa_ops",
    summary="Sliding-window and pooled prefill attention dispatch.",
)
