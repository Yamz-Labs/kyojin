# SPDX-License-Identifier: MIT
"""Self-tuned Op registration and Q8 layout/math contract for full-context MLA decode.

Registers `mla_full_decode` (`hip_wmma` vs `triton`) via `kyojin_core.tune.core.Op`
without requiring torch or triton at import time, so CPU contract tests work on any host
while GPU runs can tune and select between `rocm/kernels/mla_dec_wmma` and the portable
Triton split-K kernels (both 16-bit and Q8 KV stores).
"""
from __future__ import annotations

from kyojin_core.kv.mla_q8 import G as Q8_GROUP_SIZE, CODE_MAX as Q8_CODE_MAX, group_index as q8_group_index, n_groups as q8_num_groups  # the ONE q8 layout (kv/mla_q8)
from kyojin_core.engine.kernel_select import cached_op, stored_pick
from kyojin_core.tune.core import Close, Op

MLA_FULL_DECODE_VERSION = 2
MLA_FULL_DECODE_VARIANTS = ("hip_wmma", "triton")
_VALID_DR_16 = (0, 16, 32, 64, 128)
_VALID_DR_Q8 = (0, 64, 128)


def q8_shape_supported(H: int, da: int, dr: int) -> bool:
    """Whether (H, da, dr) satisfies the Q8 MLA full-decode layout and Triton/WMMA tile contract."""
    return triton_shape_supported(H, da, dr, "q8")


def triton_shape_supported(H: int, da: int, dr: int, kv_fmt: str = "bfloat16") -> bool:
    """Whether the portable Triton split-K full-decode kernel supports (H, da, dr, kv_fmt)."""
    return (
        int(H) > 0
        and int(H) % 16 == 0
        and int(da) >= Q8_GROUP_SIZE
        and int(da) % Q8_GROUP_SIZE == 0
        and (int(da) & (int(da) - 1)) == 0
        and int(dr) in (_VALID_DR_Q8 if str(kv_fmt) == "q8" else _VALID_DR_16)
    )


def hip_wmma_shape_supported(H: int, da: int, dr: int, kv_fmt: str = "bfloat16") -> bool:
    """Whether the gfx11 WMMA full-decode kernel covers (H, da, dr, kv_fmt) at the shape level."""
    dr_ok = int(dr) in (_VALID_DR_Q8 if str(kv_fmt) == "q8" else _VALID_DR_16)
    return int(H) > 0 and int(H) % 16 == 0 and int(da) in (256, 512) and dr_ok


def mla_full_decode_key(T: int, H: int, da: int, dr: int, q_dtype, kv_fmt: str) -> tuple:
    """Host-only shape/format key for `mla_full_decode` (never inspects device `pos`, capture-safe)."""
    dt = str(q_dtype).replace("torch.", "")
    return (int(T), int(H), int(da), int(dr), dt, str(kv_fmt))


def _hip_wmma_runtime_available() -> bool:
    try:
        import torch
        if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
            return False
        from kyojin_core.backends.rocm.kernels import mla_dec_wmma
        return mla_dec_wmma._lib() is not None
    except Exception:  # noqa: BLE001
        return False


def _run_hip_wmma(qc, k_buf, pos, scale: float, sinks, da: int, out_dtype, ks=None):
    from kyojin_core.backends import kpool_triton as KP
    o = KP._mla_dec_hip(qc, k_buf, pos, scale, sinks, da, out_dtype, ks=ks)
    if o is None:
        raise RuntimeError("hip_wmma unavailable for mla_full_decode key")
    return o


def _run_triton(qc, k_buf, pos, scale: float, sinks, da: int, out_dtype, ks=None):
    from kyojin_core.backends import kpool_triton as KP
    return KP._mla_full_triton(qc, k_buf, pos, scale, sinks, da, out_dtype, ks=ks)


def make_mla_full_decode_op(device="cuda", kv_len: int = 4096) -> Op:
    """Build the `mla_full_decode` tune.core.Op (`hip_wmma` vs `triton`, reference=`triton`)."""
    def make_inputs(key):
        import torch
        from kyojin_core.kv import mla_q8 as MQ

        T, H, da, dr, q_dt, kv_fmt = key
        dt = getattr(torch, q_dt)
        D = int(da) + int(dr)
        n_rows = max(int(kv_len), int(T) + 16)
        g = torch.Generator(device="cpu").manual_seed(int(T) * 97 + int(H) * 31 + D)
        qc = (torch.randn(int(T), int(H), D, generator=g) * 0.5).to(device=device, dtype=dt).contiguous()
        k_raw = (torch.randn(n_rows, D, generator=g) * 0.5).to(device=device, dtype=dt)
        if kv_fmt == "q8":
            k_buf, ks = MQ.quant(k_raw, int(da), int(dr))
        else:
            k_buf = k_raw.to(getattr(torch, kv_fmt)).contiguous()
            ks = None
        pos = torch.tensor([n_rows - 1 - t for t in range(int(T))], dtype=torch.int64, device=device)
        scale = float(D) ** -0.5
        return (qc, k_buf, pos, scale, None, int(da), dt, ks)

    def supports(variant: str, key) -> bool:
        _, H, da, dr, q_dt, kv_fmt = key
        if q_dt not in ("float16", "bfloat16"):
            return False
        if variant == "triton":
            return triton_shape_supported(H, da, dr, kv_fmt)
        if variant == "hip_wmma":
            return hip_wmma_shape_supported(H, da, dr, kv_fmt) and _hip_wmma_runtime_available()
        return False

    return Op(
        name="mla_full_decode",
        version=MLA_FULL_DECODE_VERSION,
        variants={"hip_wmma": _run_hip_wmma, "triton": _run_triton},
        reference="triton",
        check=Close(2e-3, 1e-2),
        make_inputs=make_inputs,
        supports=supports,
        margin=0.03,
    )


MLA_FULL_DECODE_OP = make_mla_full_decode_op()
_OPS: dict[str, Op] = {}


def mla_full_decode_op(device="cuda") -> Op:
    """Cached per-device `Op` instance for `mla_full_decode`."""
    return cached_op(_OPS, device, make_mla_full_decode_op)


def mla_full_decode_stored(device, T: int, H: int, da: int, dr: int, q_dtype, kv_fmt: str) -> str | None:
    """Measured pick for `mla_full_decode`, or None (unmeasured -> caller keeps default route; capture-safe)."""
    return stored_pick(_OPS, device, make_mla_full_decode_op, mla_full_decode_key(T, H, da, dr, q_dtype, kv_fmt))
