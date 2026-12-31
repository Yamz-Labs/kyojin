# SPDX-License-Identifier: MIT
"""Unit tests for tools/kernel_inventory.py (CPU-only, synthetic tree + live repo smoke)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import kernel_inventory as KI  # noqa: E402


def _write_tree(base: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def test_classify_family_and_source_kind():
    assert KI.classify_family("kyojin_core/ext/csrc/moe_gguf_experts_cuda.cu") == "moe"
    assert KI.classify_family("kyojin_core/backends/rocm/kernels/moe_gguf_experts.hip") == "moe"
    assert KI.classify_family("kyojin_core/ext/csrc/cache/q_cache.cu") == "kv.quant(tq/qc/q8)"
    assert KI.classify_family("kyojin_core/backends/rocm/kernels/qwrite_triton.py") == "kv.quant(tq/qc/q8)"
    assert KI.classify_family("kyojin_core/ext/csrc/exl3/comp_unit_1.cu") == "gemm.exl3"
    assert KI.classify_family("kyojin_core/ext/mlx/metal_nax.py") == "other"

    assert KI.is_cuda_source("kyojin_core/ext/csrc/moe_gguf_experts_cuda.cu")
    assert not KI.is_hip_source("kyojin_core/ext/csrc/moe_gguf_experts_cuda.cu")

    assert KI.is_hip_source("kyojin_core/backends/rocm/kernels/moe_gguf_experts.hip")
    assert KI.is_hip_source("kyojin_core/backends/rocm/kernels/pool_pass.cu")
    assert KI.is_hip_source("kyojin_core/ext/csrc/hip/hip_mma.cuh")
    assert KI.is_hip_source("kyojin_core/ext/csrc/compat_rocm.cuh")
    assert not KI.is_cuda_source("kyojin_core/ext/csrc/hip/hip_mma.cuh")


def test_scan_synthetic_tree_and_cli(tmp_path: Path, capsys):
    _write_tree(
        tmp_path,
        {
            "kyojin_core/ext/csrc/moe_experts.cu": "__global__ void k1() {}\n__global__ void k2() {}\n",
            "kyojin_core/backends/rocm/kernels/moe_experts.hip": "__global__ void h1() {}\n",
            "kyojin_core/backends/triton_moe_grouped.py": "@triton.jit\ndef t1(): pass\n@triton.jit\ndef t2(): pass\n",
            "kyojin_core/ext/mlx/moe_ops.py": "k = mx.fast.metal_kernel(name='m1')\n",
            "kyojin_core/ext/mlx/fuse_both.py": "@triton.jit\ndef f(): pass\nm = metal_kernel(name='f')\n",
            "kyojin_core/ext/csrc/util.cuh": "// helper header with zero kernels\n",
            "docs/ignored.cu": "__global__ void ignored() {}\n",
        },
    )

    rep = KI.scan_repo(tmp_path, use_git=False)
    fams = rep["families"]
    assert fams["moe"]["cuda_f"] == 1 and fams["moe"]["cuda"] == 2
    assert fams["moe"]["hip_f"] == 1 and fams["moe"]["hip"] == 1
    assert fams["moe"]["triton_f"] == 1 and fams["moe"]["triton"] == 2
    assert fams["moe"]["mlx_f"] == 1 and fams["moe"]["mlx"] == 1

    assert fams["norm/rope/act/glue/fuse"]["triton_f"] == 1
    assert fams["norm/rope/act/glue/fuse"]["mlx_f"] == 1
    assert rep["other"] == ["kyojin_core/ext/csrc/util.cuh"]

    tot = rep["totals"]
    assert tot["cuda_f"] == 2 and tot["cuda"] == 2
    assert tot["hip_f"] == 1 and tot["hip"] == 1
    assert tot["triton_f"] == 2 and tot["triton"] == 3
    assert tot["mlx_f"] == 2 and tot["mlx"] == 2

    rc = KI.main([str(tmp_path), "--no-git", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["totals"] == tot

    rc = KI.main([str(tmp_path), "--no-git"])
    assert rc == 0
    md = capsys.readouterr().out
    assert "| TOTAL | 2/2 | 1/1 | 2/3 | 2/2 |" in md
    assert "other: kyojin_core/ext/csrc/util.cuh" in md


def test_live_repo_smoke():
    rep = KI.scan_repo(ROOT, use_git=True)
    tot = rep["totals"]
    assert tot["cuda_f"] > 100 and tot["cuda"] > 100
    assert tot["hip_f"] >= 20 and tot["hip"] >= 25                         # Wave 1-9 unikernel port.cuh consolidations moved .hip kernels into shared .cu TUs
    assert tot["triton_f"] >= 50 and tot["triton"] >= 200                      # the scanner sees them; the count itself falls with every merge of twin kernels
    assert tot["mlx_f"] >= 65 and tot["mlx"] >= 170                             # floor after the op-class merges and the removal of kernels without a caller
    md = KI.format_markdown(rep)
    assert "| family |" in md and "| TOTAL |" in md
