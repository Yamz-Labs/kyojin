# SPDX-License-Identifier: MIT
"""Step 9a/9b/9c: GDN dead-code retirement structural checks + Wave 2 parity & 1-hold ABBA harnesses.

CPU tests (always run, no GPU required):
  - Verify all live GDN/KDA/conv1d C++ symbols & pybind11 bindings are intact.
  - Verify all retired 0-caller C++ kernels/helpers and default-OFF `gdn_fused` files are removed.
  - Verify the 1-hold ABBA scheduler and summary math.

GPU parity + 1-hold ABBA benchmark helpers (run via pytest on GPU or directly as a CLI):
  - `abba_bench_conv1d_triton_vs_cuda(...)` (Step 9b, sm_86 / CUDA):
      `causal_conv1d_update_slotted_triton` vs `cuda_causal_conv1d_update` across
      T = (1, 4, 8, 16, 32), bf16, eager AND CUDA-graph capture.
  - `abba_bench_fla_hip_vs_triton(...)` (Step 9c, gfx1151 / ROCm):
      `linattn_delta.hip` vs `ext/fla` Triton chain (`_gdn_chain`) and
      `kda_fused_h.hip` vs `ext/fla` Triton fused KDA (`kda_fused_state`).
  - `abba_bench_gdn_gates_proj(...)` (Wave 2, gfx1151 / CUDA):
      fused `kda_triton.gdn_gates_proj` vs 2-step `kda_triton.gdn_gates` over rounded projections
      across `(H, D) in [(32, 2048), (48, 4096), (48, 5120)]` and `T in [1, 4, 8]`.

CLI examples:
  python tests/backends/test_gdn_fla_abba.py --suite conv1d --T 1,4,8,16,32 --dim 8192
  python tests/backends/test_gdn_fla_abba.py --suite fla_hip --T 512,2048,4096
  python tests/backends/test_gdn_fla_abba.py --suite gates_proj --T 1,4,8
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Callable

import pytest

ROOT = Path(__file__).resolve().parents[2]
CSRC = ROOT / "kyojin_core" / "ext" / "csrc"
FLA = ROOT / "kyojin_core" / "ext" / "fla"
GDN_FN = ROOT / "kyojin_core" / "ext" / "gdn_fn"

LIVE_GDN_SYMBOLS = (
    "gated_delta_net_fused_op_2",
    "cuda_recurrent_gated_delta_rule",
    "cuda_causal_conv1d_update",
)

RETIRED_GDN_SYMBOLS = (
    "gated_delta_net_fused_op",
    "gated_delta_net_fused_op_3_gr",
    "gdn_ba_gemv",
    "gdn_ba_gemv_gr",
    "gdn_lowrank_gemv_f_gr",
    "kda_gate_op_gr",
    "mamba2_dt_op",
    "mamba2_fused_op_gr",
    "cuda_recurrent_mamba2",
    "cuda_recurrent_mamba2_gr",
    "batched_conv_rewind",
    "batched_state_rewind",
    "ConvRewindJob",
    "StateRewindJob",
    "cuda_recurrent_gated_delta_rule_gr",
    "cuda_causal_conv1d_update_gr",
)

RETIRED_FLA_FILES = (
    FLA / "hip" / "gdn_fused_h.hip",
    FLA / "hip" / "gdn_fused_h_hip.py",
    FLA / "gdn_fused.py",
    FLA / "gdn_kkt_shared.py",
)


# ---------------------------------------------------------------------------
# 1-hold ABBA timing engine (generic, CPU-testable + CUDA-event GPU runner)
# ---------------------------------------------------------------------------

def _abba_order(blocks: int) -> list[str]:
    """Return balanced ABBA / BAAB sequence: 2 measurements per arm per block."""
    if blocks < 1:
        raise ValueError(f"blocks must be >= 1, got {blocks}")
    seq: list[str] = []
    for b in range(blocks):
        seq.extend(("A", "B", "B", "A") if (b % 2 == 0) else ("B", "A", "A", "B"))
    return seq


def _abba_measure(
    time_a: Callable[[], float],
    time_b: Callable[[], float],
    *,
    blocks: int = 4,
    hold_warmup: int = 1,
    name_a: str = "A",
    name_b: str = "B",
) -> dict:
    """Run 1-hold ABBA measurement: `hold_warmup` unrecorded hold-out passes per arm,
    followed by `blocks` alternating ABBA/BAAB blocks. Returns raw samples and summary."""
    for _ in range(hold_warmup):
        time_a()
        time_b()
    order = _abba_order(blocks)
    samples_a: list[float] = []
    samples_b: list[float] = []
    for arm in order:
        if arm == "A":
            samples_a.append(float(time_a()))
        else:
            samples_b.append(float(time_b()))
    med_a = statistics.median(samples_a)
    med_b = statistics.median(samples_b)
    return {
        "order": "".join(order),
        "blocks": blocks,
        "hold_warmup": hold_warmup,
        "name_a": name_a,
        "name_b": name_b,
        "samples_a": samples_a,
        "samples_b": samples_b,
        "median_a_ms": med_a,
        "median_b_ms": med_b,
        "min_a_ms": min(samples_a),
        "min_b_ms": min(samples_b),
        "ratio_b_over_a": (med_b / med_a) if med_a > 0.0 else float("inf"),
    }


def _make_cuda_event_timer(fn: Callable[[], None], inner: int):
    import torch

    def _run() -> float:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev0.record()
        for _ in range(inner):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / float(inner)

    return _run


def _rel_err(a, b) -> float:
    import torch

    ad = a.detach().to(torch.float64)
    bd = b.detach().to(torch.float64)
    denom = bd.norm().item()
    if denom == 0.0:
        return (ad - bd).abs().max().item()
    return ((ad - bd).norm() / denom).item()


# ---------------------------------------------------------------------------
# Step 9b: conv1d Triton vs CUDA parity + 1-hold ABBA (eager & CUDA-graph)
# ---------------------------------------------------------------------------

def abba_bench_conv1d_triton_vs_cuda(
    seq_lens: tuple[int, ...] = (1, 4, 8, 16, 32),
    *,
    dim: int = 8192,
    kernel_size: int = 4,
    bsz: int = 1,
    history: bool = False,
    with_bias: bool = True,
    blocks: int = 4,
    inner: int = 50,
    graph_capture: bool = True,
    seed: int = 0,
) -> list[dict]:
    """Parity + 1-hold ABBA benchmark: `causal_conv1d_update_slotted_triton` (arm B)
    vs `cuda_causal_conv1d_update` (arm A) in bf16, both eager and CUDA-graph captured.

    Arm A = native CUDA/HIP `cuda_causal_conv1d_update`.
    Arm B = Triton `causal_conv1d_update_slotted_triton`.
    `ratio_b_over_a > 1.0` means CUDA (A) is faster than Triton (B); `< 1.0` means Triton (B) is faster.
    """
    import torch
    from kyojin_core.ext import load_ext
    from kyojin_core.ext.gdn_fn.conv1d import causal_conv1d_update_slotted_triton

    if not torch.cuda.is_available():
        raise RuntimeError("abba_bench_conv1d_triton_vs_cuda requires a CUDA/ROCm GPU")

    ext = load_ext()
    dev = torch.device("cuda")
    results: list[dict] = []

    for T in seq_lens:
        gen = torch.Generator(device=dev).manual_seed(seed + T)
        state_size = (kernel_size + T) if history else kernel_size
        x = torch.randn(bsz, dim, T, device=dev, generator=gen, dtype=torch.bfloat16) * 0.5
        weight = torch.randn(dim, kernel_size, device=dev, generator=gen, dtype=torch.bfloat16) * 0.25
        bias = (
            torch.randn(dim, device=dev, generator=gen, dtype=torch.bfloat16) * 0.1
            if with_bias
            else None
        )
        state_init = torch.randn(bsz, dim, state_size, device=dev, generator=gen, dtype=torch.bfloat16) * 0.5
        slots = torch.arange(bsz, device=dev, dtype=torch.int32)

        # ---- Parity check (identical initial conv_state for both arms) ----
        st_cuda = state_init.clone()
        out_cuda = torch.empty((bsz, T, dim), device=dev, dtype=torch.bfloat16)
        ext.cuda_causal_conv1d_update(x, st_cuda, slots, weight, bias, out_cuda, True, history)

        st_triton = state_init.clone()
        out_triton = causal_conv1d_update_slotted_triton(
            x, st_triton, slots, weight, bias, history=history
        )
        torch.cuda.synchronize()

        max_abs_out = (out_cuda.float() - out_triton.float()).abs().max().item()
        rel_out = _rel_err(out_triton, out_cuda)
        max_abs_state = (st_cuda.float() - st_triton.float()).abs().max().item()
        state_exact = bool(torch.equal(st_cuda, st_triton))

        # ---- Eager 1-hold ABBA ----
        st_a = state_init.clone()
        st_b = state_init.clone()
        out_a = torch.empty((bsz, T, dim), device=dev, dtype=torch.bfloat16)

        def _eager_a():
            ext.cuda_causal_conv1d_update(x, st_a, slots, weight, bias, out_a, True, history)

        def _eager_b():
            causal_conv1d_update_slotted_triton(
                x, st_b, slots, weight, bias, history=history
            )

        # Pre-compile Triton kernel before hold-out warmup so JIT compile time is excluded
        _eager_a()
        _eager_b()
        torch.cuda.synchronize()

        eager_res = _abba_measure(
            _make_cuda_event_timer(_eager_a, inner),
            _make_cuda_event_timer(_eager_b, inner),
            blocks=blocks,
            hold_warmup=1,
            name_a="cuda_causal_conv1d_update",
            name_b="causal_conv1d_update_slotted_triton",
        )

        # ---- CUDA-graph captured 1-hold ABBA ----
        graph_res = None
        if graph_capture:
            g_a = torch.cuda.CUDAGraph()
            g_b = torch.cuda.CUDAGraph()
            side = torch.cuda.Stream(device=dev)
            side.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side):
                for _ in range(3):
                    _eager_a()
                    _eager_b()
            torch.cuda.current_stream(dev).wait_stream(side)
            torch.cuda.synchronize()

            with torch.cuda.graph(g_a):
                for _ in range(inner):
                    ext.cuda_causal_conv1d_update(x, st_a, slots, weight, bias, out_a, True, history)
            with torch.cuda.graph(g_b):
                for _ in range(inner):
                    causal_conv1d_update_slotted_triton(
                        x, st_b, slots, weight, bias, history=history
                    )
            torch.cuda.synchronize()

            def _replay_a() -> float:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                ev0.record()
                g_a.replay()
                ev1.record()
                torch.cuda.synchronize()
                return ev0.elapsed_time(ev1) / float(inner)

            def _replay_b() -> float:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                ev0.record()
                g_b.replay()
                ev1.record()
                torch.cuda.synchronize()
                return ev0.elapsed_time(ev1) / float(inner)

            graph_res = _abba_measure(
                _replay_a,
                _replay_b,
                blocks=blocks,
                hold_warmup=1,
                name_a="cuda_causal_conv1d_update[graph]",
                name_b="causal_conv1d_update_slotted_triton[graph]",
            )

        results.append(
            {
                "T": T,
                "dim": dim,
                "K": kernel_size,
                "bsz": bsz,
                "history": history,
                "with_bias": with_bias,
                "parity": {
                    "max_abs_out": max_abs_out,
                    "rel_out": rel_out,
                    "max_abs_state": max_abs_state,
                    "state_exact": state_exact,
                },
                "eager": eager_res,
                "graph": graph_res,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Step 9c: fla/hip (linattn_delta.hip + kda_fused_h.hip) vs ext/fla Triton ABBA
# ---------------------------------------------------------------------------

def abba_bench_fla_hip_vs_triton(
    seq_lens: tuple[int, ...] = (512, 2048, 4096),
    *,
    gdn_heads: tuple[int, int] = (16, 48),
    kda_heads: tuple[int, int] = (64, 64),
    blocks: int = 3,
    inner: int = 3,
    seed: int = 0,
    run_linattn: bool = True,
    run_kda: bool = True,
) -> dict:
    """Parity + 1-hold ABBA benchmark on ROCm gfx11.5:
      - `linattn_delta`: `linattn_delta.hip` (arm A) vs `ext/fla` Triton `_gdn_chain` (arm B).
      - `kda_fused_h`: `kda_fused_h.hip` (arm A) vs `ext/fla` Triton `kda_fused_state` (arm B).

    `ratio_b_over_a > 1.0` means HIP (A) is faster than Triton (B).
    """
    import torch
    from kyojin_core.ext import fla as fla_mod
    from kyojin_core.ext.fla.cumsum import chunk_local_cumsum
    from kyojin_core.ext.fla.hip import kda_fused_h_hip, linattn_delta_hip
    from tools.linattn_ref import ref_delta
    from kyojin_core.ext.jit import device_supported
    from kyojin_core.ext.fla.state import kda_fused_state
    from kyojin_core.ext.fla.intra import kda_intra

    if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
        raise RuntimeError("abba_bench_fla_hip_vs_triton requires a ROCm GPU")

    dev = torch.device("cuda")
    D = 128
    scale = D ** -0.5
    out: dict[str, list[dict]] = {"linattn_delta": [], "kda_fused_h": []}

    if run_linattn:
        if not device_supported(dev):
            raise RuntimeError("linattn_delta.hip is not supported on this GPU")
        H, HV = gdn_heads
        for T in seq_lens:
            gen = torch.Generator(device=dev).manual_seed(seed + T)
            row = torch.randn(1, T, 2 * H * D + HV * D, device=dev, generator=gen).to(torch.bfloat16)
            v = row[..., 2 * H * D :].view(1, T, HV, D)
            v_contig = v.contiguous()
            qn = torch.nn.functional.normalize(
                torch.randn(1, T, H, D, device=dev, generator=gen), dim=-1
            ).to(torch.bfloat16).contiguous()
            kn = torch.nn.functional.normalize(
                torch.randn(1, T, H, D, device=dev, generator=gen), dim=-1
            ).to(torch.bfloat16).contiguous()
            g = -torch.rand(1, T, HV, device=dev, generator=gen) * 0.1
            beta = torch.sigmoid(torch.randn(1, T, HV, device=dev, generator=gen)).to(torch.bfloat16).contiguous()
            s0 = torch.randn(1, HV, D, D, device=dev, generator=gen) * 0.1

            assert linattn_delta_hip.delta_ok(v, qn, kn, g, beta, s0)

            # Parity: HIP vs ext/fla Triton chain (and fp64 recurrence when T <= 1024)
            o_hip, s_hip = linattn_delta_hip.chunk_delta(v, qn, kn, g, beta, scale, s0, True)
            o_tri, s_tri = fla_mod._gdn_chain(qn, kn, v_contig, g, beta, scale, s0, True)
            torch.cuda.synchronize()
            parity = {
                "rel_o_hip_vs_triton": _rel_err(o_hip, o_tri),
                "rel_s_hip_vs_triton": _rel_err(s_hip, s_tri),
                "max_abs_o_hip_vs_triton": (o_hip.float() - o_tri.float()).abs().max().item(),
                "max_abs_s_hip_vs_triton": (s_hip.float() - s_tri.float()).abs().max().item(),
            }
            if T <= 1024:
                o_ref, s_ref = ref_delta(v, qn, kn, g, beta, scale, s0)
                parity["rel_o_hip_vs_fp64"] = _rel_err(o_hip, o_ref)
                parity["rel_s_hip_vs_fp64"] = _rel_err(s_hip, s_ref)
                parity["rel_o_triton_vs_fp64"] = _rel_err(o_tri, o_ref)
                parity["rel_s_triton_vs_fp64"] = _rel_err(s_tri, s_ref)

            def _arm_a():
                linattn_delta_hip.chunk_delta(v, qn, kn, g, beta, scale, s0, True)

            def _arm_b():
                fla_mod._gdn_chain(qn, kn, v_contig, g, beta, scale, s0, True)

            abba = _abba_measure(
                _make_cuda_event_timer(_arm_a, inner),
                _make_cuda_event_timer(_arm_b, inner),
                blocks=blocks,
                hold_warmup=1,
                name_a="linattn_delta.hip",
                name_b="ext/fla._gdn_chain[triton]",
            )
            out["linattn_delta"].append({"T": T, "H": H, "HV": HV, "parity": parity, "abba": abba})

    if run_kda:
        if not device_supported(dev):
            raise RuntimeError("kda_fused_h.hip is not supported on this GPU")
        H, HV = kda_heads
        for T in seq_lens:
            gen = torch.Generator(device=dev).manual_seed(seed + 10000 + T)
            q = torch.nn.functional.normalize(
                torch.randn(1, T, H, D, device=dev, generator=gen), dim=-1
            ).to(torch.bfloat16).contiguous()
            k = torch.nn.functional.normalize(
                torch.randn(1, T, H, D, device=dev, generator=gen), dim=-1
            ).to(torch.bfloat16).contiguous()
            v = (torch.randn(1, T, HV, D, device=dev, generator=gen) * 0.5).to(torch.bfloat16).contiguous()
            g_raw = -torch.rand(1, T, HV, D, device=dev, generator=gen) * 0.1
            gk = chunk_local_cumsum(g_raw, chunk_size=64, scale=fla_mod.RCP_LN2).contiguous()
            beta = torch.sigmoid(torch.randn(1, T, HV, device=dev, generator=gen)).to(torch.bfloat16).contiguous()
            s0 = torch.randn(1, HV, D, D, device=dev, generator=gen) * 0.1

            Aqk, Akk = kda_intra(q, k, gk, beta, scale, pinned=True)
            Aqk = Aqk.contiguous()
            Akk = Akk.contiguous()

            o_hip, s_hip = kda_fused_h_hip.chunk_kda_fwd_h_fused_hip(
                q=q, k=k, v=v, gk=gk, beta=beta, Akk=Akk, Aqk=Aqk, scale=scale,
                initial_state=s0, output_final_state=True,
            )
            o_tri, s_tri = kda_fused_state(
                q=q, k=k, v=v, gk=gk, beta=beta, Akk=Akk, Aqk=Aqk, scale=scale,
                initial_state=s0, output_final_state=True,
            )
            torch.cuda.synchronize()
            parity = {
                "o_bitwise_equal": bool(torch.equal(o_hip, o_tri)),
                "s_bitwise_equal": bool(torch.equal(s_hip, s_tri)),
                "rel_o_hip_vs_triton": _rel_err(o_hip, o_tri),
                "rel_s_hip_vs_triton": _rel_err(s_hip, s_tri),
                "max_abs_o_hip_vs_triton": (o_hip.float() - o_tri.float()).abs().max().item(),
                "max_abs_s_hip_vs_triton": (s_hip.float() - s_tri.float()).abs().max().item(),
            }

            def _arm_a():
                kda_fused_h_hip.chunk_kda_fwd_h_fused_hip(
                    q=q, k=k, v=v, gk=gk, beta=beta, Akk=Akk, Aqk=Aqk, scale=scale,
                    initial_state=s0, output_final_state=True,
                )

            def _arm_b():
                kda_fused_state(
                    q=q, k=k, v=v, gk=gk, beta=beta, Akk=Akk, Aqk=Aqk, scale=scale,
                    initial_state=s0, output_final_state=True,
                )

            abba = _abba_measure(
                _make_cuda_event_timer(_arm_a, inner),
                _make_cuda_event_timer(_arm_b, inner),
                blocks=blocks,
                hold_warmup=1,
                name_a="kda_fused_h.hip",
                name_b="ext/fla.kda_fused_state[triton]",
            )
            out["kda_fused_h"].append({"T": T, "H": H, "HV": HV, "parity": parity, "abba": abba})

    return out


# ---------------------------------------------------------------------------
# Wave 2: gdn_gates_proj fused Triton vs 2-step gdn_gates ABBA (CUDA & ROCm)
# ---------------------------------------------------------------------------

GATES_PROJ_DEFAULT_SHAPES: tuple[tuple[int, int], ...] = (
    (32, 2048),
    (48, 4096),
    (48, 5120),
)


def abba_bench_gdn_gates_proj(
    shapes: tuple[tuple[int, int], ...] = GATES_PROJ_DEFAULT_SHAPES,
    seq_lens: tuple[int, ...] = (1, 4, 8),
    *,
    dtype: str = "float16",
    blocks: int = 4,
    inner: int = 50,
    graph_capture: bool = True,
    seed: int = 0,
) -> list[dict]:
    """Parity + 1-hold ABBA benchmark: fused `kda_triton.gdn_gates_proj` (arm B)
    vs 2-step `kda_triton.gdn_gates((x.float() @ wa.float().T).to(x.dtype), ...)` (arm A).

    `ratio_b_over_a < 1.0` means fused `gdn_gates_proj` (B) is faster than 2-step (A).
    """
    import torch
    from kyojin_core.backends import kda_triton as KT

    if not torch.cuda.is_available():
        raise RuntimeError("abba_bench_gdn_gates_proj requires a CUDA/ROCm GPU")

    dt_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype not in dt_map:
        raise ValueError(f"unsupported dtype {dtype!r}; expected one of {tuple(dt_map)}")
    tdt = dt_map[dtype]
    dev = torch.device("cuda")
    results: list[dict] = []

    for H, D in shapes:
        for T in seq_lens:
            gen = torch.Generator(device=dev).manual_seed(seed + H * 31 + D + T)
            wa = (torch.randn(H, D, device=dev, generator=gen) * 0.03).to(tdt)
            wb = (torch.randn(H, D, device=dev, generator=gen) * 0.03).to(tdt)
            A_log = torch.randn(H, device=dev, generator=gen) * 0.5
            dt = torch.randn(H, device=dev, generator=gen) * 0.5
            x = torch.randn(T, D, device=dev, generator=gen).to(tdt)

            def _arm_a():
                a = (x.float() @ wa.float().T).to(x.dtype)
                b = (x.float() @ wb.float().T).to(x.dtype)
                return KT.gdn_gates(a, b, A_log, dt)

            def _arm_b():
                return KT.gdn_gates_proj(x, wa, wb, A_log, dt)

            # Pre-compile + parity check against fp64 reference
            ga, ba = _arm_a()
            gb, bb = _arm_b()
            torch.cuda.synchronize()

            a64 = x.double() @ wa.double().T
            b64 = x.double() @ wb.double().T
            rg = (-torch.exp(A_log.double()) * torch.nn.functional.softplus(a64 + dt.double())).float()
            rb = torch.sigmoid(b64).float()
            parity = {
                "allclose_g_fp64": bool(torch.allclose(gb, rg, atol=2e-5, rtol=2e-5)),
                "allclose_beta_fp64": bool(torch.allclose(bb, rb, atol=2e-6, rtol=1e-5)),
                "max_abs_g_fused_vs_fp64": (gb - rg).abs().max().item(),
                "max_abs_beta_fused_vs_fp64": (bb - rb).abs().max().item(),
                "max_abs_g_2step_vs_fp64": (ga - rg).abs().max().item(),
                "max_abs_beta_2step_vs_fp64": (ba - rb).abs().max().item(),
                "max_abs_g_fused_vs_2step": (gb - ga).abs().max().item(),
                "max_abs_beta_fused_vs_2step": (bb - ba).abs().max().item(),
            }

            eager_res = _abba_measure(
                _make_cuda_event_timer(_arm_a, inner),
                _make_cuda_event_timer(_arm_b, inner),
                blocks=blocks,
                hold_warmup=1,
                name_a="gdn_gates_2step",
                name_b="gdn_gates_proj[triton]",
            )

            graph_res = None
            if graph_capture:
                g_a = torch.cuda.CUDAGraph()
                g_b = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream(device=dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(3):
                        _arm_a()
                        _arm_b()
                torch.cuda.current_stream(dev).wait_stream(side)
                torch.cuda.synchronize()

                with torch.cuda.graph(g_a):
                    for _ in range(inner):
                        _arm_a()
                with torch.cuda.graph(g_b):
                    for _ in range(inner):
                        _arm_b()
                torch.cuda.synchronize()

                def _replay_a() -> float:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    ev0.record()
                    g_a.replay()
                    ev1.record()
                    torch.cuda.synchronize()
                    return ev0.elapsed_time(ev1) / float(inner)

                def _replay_b() -> float:
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    ev0.record()
                    g_b.replay()
                    ev1.record()
                    torch.cuda.synchronize()
                    return ev0.elapsed_time(ev1) / float(inner)

                graph_res = _abba_measure(
                    _replay_a,
                    _replay_b,
                    blocks=blocks,
                    hold_warmup=1,
                    name_a="gdn_gates_2step[graph]",
                    name_b="gdn_gates_proj[triton,graph]",
                )

            results.append(
                {
                    "H": H,
                    "D": D,
                    "T": T,
                    "dtype": dtype,
                    "gdn_gates_proj_ok": bool(KT.gdn_gates_proj_ok(x, wa, wb, A_log, dt)),
                    "parity": parity,
                    "eager": eager_res,
                    "graph": graph_res,
                }
            )
    return results


# ---------------------------------------------------------------------------
# CPU structural tests (always run)
# ---------------------------------------------------------------------------

def test_live_gdn_symbols_intact_and_dead_symbols_retired():
    gdn_cuh = (CSRC / "gdn.cuh").read_text(encoding="utf-8")
    gdn_cu = (CSRC / "gdn.cu").read_text(encoding="utf-8")
    bindings = (CSRC / "kyojin_bindings.cpp").read_text(encoding="utf-8")

    for sym in LIVE_GDN_SYMBOLS:
        pat = re.compile(rf"\b{re.escape(sym)}\b")
        assert pat.search(gdn_cuh), f"live symbol {sym} missing from gdn.cuh"
        assert pat.search(gdn_cu), f"live symbol {sym} missing from gdn.cu"
        assert pat.search(bindings), f"live symbol {sym} missing from kyojin_bindings.cpp"

    for sym in RETIRED_GDN_SYMBOLS:
        pat = re.compile(rf"\b{re.escape(sym)}\b")
        assert not pat.search(gdn_cuh), f"retired symbol {sym} still in gdn.cuh"
        assert not pat.search(gdn_cu), f"retired symbol {sym} still in gdn.cu"
        assert not pat.search(bindings), f"retired symbol {sym} still in kyojin_bindings.cpp"

    # gdn.cu no longer carries unused Graph* patching or Mamba2 branches
    assert '#include "graph.cuh"' not in gdn_cu
    assert "MAMBA2" not in gdn_cu


def test_default_off_gdn_fused_hip_retired_and_live_fla_hip_intact():
    for dead in RETIRED_FLA_FILES:
        assert not dead.exists(), f"retired file still present: {dead}"

    fla_init = (FLA / "__init__.py").read_text(encoding="utf-8")
    assert "EXL3_GDN_FUSE" not in fla_init
    assert "gdn_fused" not in fla_init

    for live in (
        FLA / "hip" / "linattn_delta.hip",
        FLA / "hip" / "linattn_delta_hip.py",
        FLA / "hip" / "kda_fused_h.hip",
        FLA / "hip" / "kda_fused_h_hip.py",
        GDN_FN / "conv1d.py",
        GDN_FN / "gated_delta_rule.py",
    ):
        assert live.is_file(), f"live file missing: {live}"

    conv1d_src = (GDN_FN / "conv1d.py").read_text(encoding="utf-8")
    assert "def causal_conv1d_update_slotted_triton(" in conv1d_src
    assert "cuda_causal_conv1d_update(" in conv1d_src


def test_abba_measure_schedule_and_hold_warmup():
    calls: list[str] = []

    def _ta() -> float:
        calls.append("A")
        return 2.0

    def _tb() -> float:
        calls.append("B")
        return 5.0

    res = _abba_measure(_ta, _tb, blocks=2, hold_warmup=1, name_a="fast", name_b="slow")
    # 1 hold-out warmup (A, B) + 2 blocks (ABBA, BAAB)
    assert calls == ["A", "B", "A", "B", "B", "A", "B", "A", "A", "B"]
    assert res["order"] == "ABBABAAB"
    assert len(res["samples_a"]) == 4 and len(res["samples_b"]) == 4
    assert res["median_a_ms"] == pytest.approx(2.0)
    assert res["median_b_ms"] == pytest.approx(5.0)
    assert res["ratio_b_over_a"] == pytest.approx(2.5)


def test_gates_proj_shapes_parser():
    assert _parse_shapes(None) == ((32, 2048), (48, 4096), (48, 5120))
    assert _parse_shapes("32x2048,48x5120") == ((32, 2048), (48, 5120))


# ---------------------------------------------------------------------------
# GPU parity smoke tests (auto-skipped on CPU/unsupported GPUs)
# ---------------------------------------------------------------------------

def _has_cuda_ext() -> bool:
    try:
        import torch
        import triton  # noqa: F401
        if not torch.cuda.is_available():
            return False
        from kyojin_core.ext import load_ext
        ext = load_ext()
        return hasattr(ext, "cuda_causal_conv1d_update")
    except Exception:  # noqa: BLE001
        return False


def _has_cuda_triton() -> bool:
    try:
        import torch
        import triton  # noqa: F401
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _has_gfx115_hip() -> bool:
    try:
        import torch
        import triton  # noqa: F401
        if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
            return False
        from kyojin_core.ext.jit import device_supported
        dev = torch.device("cuda")
        return device_supported(dev)
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _has_cuda_ext(), reason="requires GPU + built kyojin_ext + triton")
@pytest.mark.parametrize("history", [False, True])
def test_gpu_conv1d_triton_vs_cuda_parity_and_abba(history):
    rows = abba_bench_conv1d_triton_vs_cuda(
        seq_lens=(1, 4, 8, 16, 32),
        dim=1024,
        kernel_size=4,
        history=history,
        blocks=1,
        inner=5,
        graph_capture=not bool(getattr(__import__("torch").version, "hip", None)),
    )
    assert len(rows) == 5
    for r in rows:
        p = r["parity"]
        assert p["state_exact"], f"T={r['T']} conv_state mismatch: {p}"
        assert p["max_abs_out"] < 5e-2 and p["rel_out"] < 2e-2, f"T={r['T']} output mismatch: {p}"
        assert r["eager"]["median_a_ms"] > 0.0 and r["eager"]["median_b_ms"] > 0.0


@pytest.mark.skipif(not _has_gfx115_hip(), reason="requires ROCm gfx11.5 GPU + triton")
def test_gpu_fla_hip_vs_triton_parity_and_abba():
    res = abba_bench_fla_hip_vs_triton(
        seq_lens=(512,),
        gdn_heads=(4, 12),
        kda_heads=(8, 8),
        blocks=1,
        inner=2,
    )
    ld = res["linattn_delta"][0]
    pa = ld["parity"]
    # Measured on gfx1151 (T=512, seeds 0-2): vs the fp64 recurrence HIP is 1.7e-3 (o) / 3e-4 (s), the vendored Triton chain 4.7e-3 / 4.1e-3;
    # their mutual distance (~5.0e-3) is dominated by the Triton side, so a 5e-3 HIP-vs-Triton bound sat on the noise floor. Gate each side
    # against the fp64 reference, and the pair against the sum of the two budgets.
    assert pa["rel_o_hip_vs_fp64"] < 3e-3 and pa["rel_s_hip_vs_fp64"] < 1e-3
    assert pa["rel_o_triton_vs_fp64"] < 6e-3 and pa["rel_s_triton_vs_fp64"] < 6e-3
    assert pa["rel_o_hip_vs_triton"] < 8e-3
    assert pa["rel_s_hip_vs_triton"] < 8e-3
    kda = res["kda_fused_h"][0]
    assert kda["parity"]["rel_o_hip_vs_triton"] < 5e-3
    assert kda["parity"]["rel_s_hip_vs_triton"] < 5e-3


@pytest.mark.skipif(not _has_cuda_triton(), reason="requires CUDA/ROCm GPU + triton")
def test_gpu_gdn_gates_proj_parity_and_abba():
    rows = abba_bench_gdn_gates_proj(
        shapes=((32, 2048),),
        seq_lens=(1, 4),
        dtype="float16",
        blocks=1,
        inner=5,
        graph_capture=True,
    )
    assert len(rows) == 2
    for r in rows:
        p = r["parity"]
        assert p["allclose_g_fp64"], f"H={r['H']} D={r['D']} T={r['T']}: {p}"
        assert p["allclose_beta_fp64"], f"H={r['H']} D={r['D']} T={r['T']}: {p}"
        assert r["eager"]["median_a_ms"] > 0.0 and r["eager"]["median_b_ms"] > 0.0


# ---------------------------------------------------------------------------
# CLI runner for Wave 2 ABBA benchmarks on rtx (sm_86) and rocm-apu (gfx1151)
# ---------------------------------------------------------------------------

def _fmt_conv1d(rows: list[dict]) -> None:
    print("conv1d ABBA (arm A = cuda_causal_conv1d_update, arm B = causal_conv1d_update_slotted_triton)")
    for r in rows:
        p = r["parity"]
        e = r["eager"]
        g = r["graph"]
        line = (
            f"  T={r['T']:2d} dim={r['dim']} hist={int(r['history'])} "
            f"| parity max_abs={p['max_abs_out']:.2e} rel={p['rel_out']:.2e} st_eq={p['state_exact']} "
            f"| eager A={e['median_a_ms']*1e3:6.2f}us B={e['median_b_ms']*1e3:6.2f}us B/A={e['ratio_b_over_a']:.2f}x"
        )
        if g is not None:
            line += (
                f" | graph A={g['median_a_ms']*1e3:6.2f}us B={g['median_b_ms']*1e3:6.2f}us "
                f"B/A={g['ratio_b_over_a']:.2f}x"
            )
        print(line, flush=True)


def _fmt_fla(res: dict) -> None:
    for key in ("linattn_delta", "kda_fused_h"):
        rows = res.get(key) or []
        if not rows:
            continue
        print(f"{key} ABBA (arm A = HIP, arm B = ext/fla Triton)")
        for r in rows:
            p = r["parity"]
            a = r["abba"]
            print(
                f"  T={r['T']:4d} H={r['H']} HV={r['HV']} "
                f"| rel_o={p['rel_o_hip_vs_triton']:.2e} rel_s={p['rel_s_hip_vs_triton']:.2e} "
                f"| A={a['median_a_ms']:6.3f}ms B={a['median_b_ms']:6.3f}ms B/A={a['ratio_b_over_a']:.2f}x",
                flush=True,
            )


def _fmt_gates_proj(rows: list[dict]) -> None:
    print("gates_proj ABBA (arm A = 2-step gdn_gates, arm B = fused kda_triton.gdn_gates_proj)")
    for r in rows:
        p = r["parity"]
        e = r["eager"]
        g = r["graph"]
        line = (
            f"  H={r['H']:2d} D={r['D']:4d} T={r['T']} dt={r['dtype']} ok={int(r['gdn_gates_proj_ok'])} "
            f"| fp64 err g={p['max_abs_g_fused_vs_fp64']:.2e} beta={p['max_abs_beta_fused_vs_fp64']:.2e} "
            f"| eager A={e['median_a_ms']*1e3:6.2f}us B={e['median_b_ms']*1e3:6.2f}us B/A={e['ratio_b_over_a']:.2f}x"
        )
        if g is not None:
            line += (
                f" | graph A={g['median_a_ms']*1e3:6.2f}us B={g['median_b_ms']*1e3:6.2f}us "
                f"B/A={g['ratio_b_over_a']:.2f}x"
            )
        print(line, flush=True)


def _parse_shapes(raw: str | None) -> tuple[tuple[int, int], ...]:
    if not raw:
        return GATES_PROJ_DEFAULT_SHAPES
    out: list[tuple[int, int]] = []
    for tok in raw.split(","):
        h_s, d_s = tok.lower().split("x")
        out.append((int(h_s), int(d_s)))
    return tuple(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Wave 2 parity + 1-hold ABBA benchmark harness for GDN/FLA/conv1d/gates_proj")
    ap.add_argument("--suite", choices=("conv1d", "fla_hip", "gates_proj", "all"), default="conv1d")
    ap.add_argument("--T", default=None, help="comma-separated sequence lengths")
    ap.add_argument("--dim", type=int, default=8192)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--shapes", default=None, help="comma-separated HxD shapes for gates_proj (default 32x2048,48x4096,48x5120)")
    ap.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--inner", type=int, default=50)
    ap.add_argument("--json", dest="as_json", action="store_true")
    args = ap.parse_args(argv)

    payload: dict = {}
    if args.suite in ("conv1d", "all"):
        ts = tuple(int(x) for x in args.T.split(",")) if args.T else (1, 4, 8, 16, 32)
        rows = abba_bench_conv1d_triton_vs_cuda(
            seq_lens=ts,
            dim=args.dim,
            kernel_size=args.K,
            history=args.history,
            blocks=args.blocks,
            inner=args.inner,
            graph_capture=not args.no_graph,
        )
        payload["conv1d"] = rows
        if not args.as_json:
            _fmt_conv1d(rows)

    if args.suite in ("fla_hip", "all"):
        ts = tuple(int(x) for x in args.T.split(",")) if args.T else (512, 2048, 4096)
        res = abba_bench_fla_hip_vs_triton(
            seq_lens=ts,
            blocks=args.blocks,
            inner=min(args.inner, 5),
        )
        payload["fla_hip"] = res
        if not args.as_json:
            _fmt_fla(res)

    if args.suite in ("gates_proj", "all"):
        ts = tuple(int(x) for x in args.T.split(",")) if args.T else (1, 4, 8)
        rows = abba_bench_gdn_gates_proj(
            shapes=_parse_shapes(args.shapes),
            seq_lens=ts,
            dtype=args.dtype,
            blocks=args.blocks,
            inner=args.inner,
            graph_capture=not args.no_graph,
        )
        payload["gates_proj"] = rows
        if not args.as_json:
            _fmt_gates_proj(rows)

    if args.as_json:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
