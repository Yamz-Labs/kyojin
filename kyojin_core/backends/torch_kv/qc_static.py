# SPDX-License-Identifier: MIT
"""The device kernels of the packed static KV store; the store itself is written once in kyojin_core.kv.qc_static."""
from __future__ import annotations

from kyojin_core.kv.live import page_ceil as page_cap                                                    # noqa: F401
from kyojin_core.kv.qc_static import _BT, _paged, alloc, attend, attend_arena, gqa_static, write        # noqa: F401

_K = None


def kernels():
    """Return (quant_writer, triton_paged) — unified pure-Triton `qwrite_triton` on BOTH CUDA and ROCm."""
    global _K
    if _K is not None:
        return _K
    from kyojin_core.ext.attn_fn import qwrite_triton as qw, triton_paged as tp

    _K = (qw, tp)
    return _K


def ring_write(ctx, kq, vq, seq, T) -> None:
    from kyojin_core.ext.attn_fn import kvwin_triton as KW
    KW.ov_write(ctx, kq, vq, seq, T)
