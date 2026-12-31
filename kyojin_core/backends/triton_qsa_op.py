# SPDX-License-Identifier: MIT
"""Self-tuned op descriptor and variant dispatch for gathered sparse QSA prefill attention.

Variants:
  triton  Gathered block-sparse Triton flash kernel (`triton_qsa_prefill`, CUDA + ROCm, general QSA shapes)
  hip     gfx11 WMMA 4-row-union kernel (`rocm/kernels/qsa_pf_wmma.hip`, n_kv=2, hd=256, r=4, block_topk<=512, 4<=n_head<=24 even)

Pure-Python module (no top-level torch/triton import) so shape contracts, op registration, and tuner
dispatch are unit-testable on CPU hosts without GPU runtimes.
"""
from __future__ import annotations

from typing import Callable

from kyojin_core.tune.attn_op_specs import (  # noqa: F401
    QSA_DEFAULT_ATOL as DEFAULT_ATOL,
    QSA_DEFAULT_MARGIN as DEFAULT_MARGIN,
    QSA_DEFAULT_RTOL as DEFAULT_RTOL,
    QSA_KPAD as KPAD,
    QSA_MAX_HIP_BLOCK_TOPK as MAX_HIP_BLOCK_TOPK,
    QSA_OP_NAME as OP_NAME,
    QSA_OP_VERSION as OP_VERSION,
    QSA_VARIANTS as VARIANTS,
    qsa_bucket_len as bucket_len,
    qsa_hip_shape_ok as hip_shape_ok,
    qsa_key_of as key_of,
    qsa_triton_shape_ok as triton_shape_ok,
    qsa_validate_inputs as validate_inputs,
)
from kyojin_core.engine.kernel_select import cached_op, select_variant, tuner_lookup
from kyojin_core.tune.core import Close, Op

_OPS: dict[str, Op] = {}


def _default_triton(q, K, V, allow, scale):
    from kyojin_core.backends import triton_qsa_prefill as qpf
    return qpf.prefill(q, K, V, allow, scale)


def _default_hip(q, K, V, allow, scale):
    from kyojin_core.backends.rocm.kernels import qsa_pf_wmma as hq
    from kyojin_core.graph.qsa_allow import RowIndexAllow, rows_from_topk
    # Build RowIndexAllow freshly on each call so Tuner timing is apples-to-apples with Triton union_blocks
    if hasattr(allow, "top_b"):
        row_allow = RowIndexAllow(rows_from_topk(allow.top_b, allow.q_ends, allow.r, allow.block_topk))
    else:
        row_allow = allow
    return hq.prefill(q.half().contiguous(), K, V, row_allow, scale)


def _default_triton_available() -> bool:
    try:
        from kyojin_core.backends import triton_qsa_prefill as _qpf  # noqa: F401
        return True
    except Exception:
        return False


def _default_hip_available() -> bool:
    try:
        import torch
        if not getattr(torch.version, "hip", None):
            return False
        from kyojin_core.backends.rocm.kernels import qsa_pf_wmma as hq
        return hq._lib() is not None
    except Exception:
        return False


def _default_make_inputs(device):
    def inputs(key):
        import math
        import torch
        from kyojin_core.backends.torch_topk import top_ids
        from kyojin_core.backends.torch_block_ops import TorchBlockOps
        from kyojin_core.graph.qsa_allow import BlockRows

        tb, nb, nh, nkv, hd, r, btk = (int(x) for x in key)
        T = tb
        need = max(tb, nb)
        n0 = need - T
        P = max(1, need // r)
        g = torch.Generator(device="cpu").manual_seed(nh * 131 + nkv * 17 + hd + T + need + r + btk)
        q = (torch.randn(T, nh, hd, generator=g) * 0.5).to(device=device, dtype=torch.float16)
        K = (torch.randn(nkv, need, hd, generator=g) * 0.5).to(device=device, dtype=torch.float16)
        V = (torch.randn(nkv, need, hd, generator=g) * 0.5).to(device=device, dtype=torch.float16)
        q_ends = torch.arange(n0 + 1, need + 1, device=device, dtype=torch.long)
        # Neighbouring rows share most selected blocks (realistic indexer locality)
        base = torch.rand(P, generator=g)
        sc = (base[None, :] + 0.05 * torch.rand(T, P, generator=g)).to(device=device)
        cc = ((q_ends - 1) // r)[:, None]
        sc = sc.masked_fill(torch.arange(P, device=device)[None, :] >= cc, -math.inf)
        top_b = top_ids(sc, min(btk, P))
        allow = BlockRows(TorchBlockOps(device), top_b, q_ends, P, r, btk)
        return (q, K, V, allow, hd ** -0.5)
    return inputs


def make_op(
    device="cuda",
    *,
    triton_fn: Callable | None = None,
    hip_fn: Callable | None = None,
    triton_available: Callable[[], bool] | None = None,
    hip_available: Callable[[], bool] | None = None,
    make_inputs_fn: Callable | None = None,
    margin: float = DEFAULT_MARGIN,
) -> Op:
    """Create the `qsa_prefill` tuning `Op` with `triton` (reference) and `hip` variants."""
    tri_avail = triton_available if triton_available is not None else _default_triton_available
    hip_avail = hip_available if hip_available is not None else _default_hip_available

    def supports(variant: str, key) -> bool:
        tb, _, nh, nkv, hd, r, btk = key
        if variant == "triton":
            return triton_shape_ok(nh, nkv, hd, r) and bool(tri_avail())
        if variant == "hip":
            return hip_shape_ok(tb, nh, nkv, hd, r, btk) and bool(hip_avail())
        return False

    return Op(
        name=OP_NAME,
        version=OP_VERSION,
        variants={"triton": triton_fn or _default_triton, "hip": hip_fn or _default_hip},
        reference="triton",
        check=Close(DEFAULT_ATOL, DEFAULT_RTOL),
        make_inputs=make_inputs_fn or _default_make_inputs(device),
        supports=supports,
        margin=margin,
    )


def op_for(device="cuda") -> Op:
    """Return the cached `qsa_prefill` `Op` instance for `device`."""
    return cached_op(_OPS, device, make_op)


def choose_variant(
    device,
    T: int,
    need: int,
    n_head: int,
    n_kv: int,
    head_dim: int,
    r: int,
    block_topk: int,
    *,
    triton_ok: bool,
    hip_ok: bool,
    tuner=None,
    op: Op | None = None,
) -> str | None:
    """Pick `'hip'`, `'triton'`, or `None` (dense fallback) via `kyojin_core.tune`.

    - When only one variant covers the shape/runtime, returns it directly with zero tuner overhead.
    - When both cover (ROCm gfx1151 on HIP-covered shapes), queries `tune.lookup`; an unmeasured
      key (`None`, queued for idle) preserves existing default `'hip'` (0 perf regression).
    """
    tri_en = bool(triton_ok) and triton_shape_ok(n_head, n_kv, head_dim, r)
    hip_en = bool(hip_ok) and hip_shape_ok(T, n_head, n_kv, head_dim, r, block_topk)
    return select_variant(
        {"triton": tri_en, "hip": hip_en},
        variants=VARIANTS,
        key_of=lambda: key_of(T, need, n_head, n_kv, head_dim, r, block_topk),
        lookup=lambda key: tuner_lookup(device, op or op_for(device), key, tuner),
        fallback="hip",
        none=None,
    )
