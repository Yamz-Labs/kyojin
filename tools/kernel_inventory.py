#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Kernel inventory for Kyojin V2: count kernel sites per op family x source kind (read-only).

Usage:
    python tools/kernel_inventory.py [REPO_ROOT] [--json] [--no-git]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

# First match wins; order matters.
FAMILIES: Tuple[Tuple[str, str], ...] = (
    ("gemm.exl3", r"exl3|comp_unit|coop_autotune|hadamard|codebook|bits_k|reconstruct|quantize\.cuh"),
    ("gemm.nvfp4/modelopt", r"nvfp4|modelopt|fp4"),
    ("moe", r"moe|route|router|experts|grouped"),
    ("gemm.gguf-kq/q8", r"fq_|foreign|q4mma|kq|q8|wd_mm|small_m|gemv|absorb|decrows|rows32"),
    ("gemm.dense-f16", r"hgemm|bmm_nt|dense|fused_proj|mlp_pf"),
    ("attn.linear(gdn/kda/gla/conv)", r"gdn|kda|gla|fla/|linattn|delta|conv1d|short_conv|solve_tril|cumsum|l2norm|chunk"),
    ("attn.mla/dsa/qsa/idx", r"mla|dsa|qsa|idx|ds_pf|kpool|top|seg_|lat_gather"),
    ("kv.quant(tq/qc/q8)", r"tq|q_cache|qcache|lmq|qwrite|/kv/|qdec|kvwin"),
    ("attn.dense/swa/paged", r"attn|sdpa|gqa|swa|paged|flash|relbias|sink|prefill|pf_flat|layer_pf"),
    ("hc/mhc mix", r"hc_|mhc|hc\.|depth_mix"),
    ("spec/sampling/verify", r"verify|replay|spec|sampl|vis_ids|ablit|determinism"),
    ("norm/rope/act/glue/fuse", r"norm|rope|activation|fused_elt|glue|fuse|elt|rms|head_clip|loop|depchain|rowinv|suglue|scale"),
)

_COMPILED_FAMILIES: Tuple[Tuple[str, re.Pattern[str]], ...] = tuple(
    (name, re.compile(rx)) for name, rx in FAMILIES
)
_CU_RE = re.compile(r"\.cuh?$")
_GLOBAL_RE = re.compile(r"__global__")
_METAL_KERNEL_RE = re.compile(r"(?:\bmetal_kernel|(?<!def )\b_kern)\(")
_SKIP_DIRS = {".git", "__pycache__", "_build", ".venv", ".venv-cpu", "node_modules"}
_SCOPE_PREFIXES = ("kyojin_core/", "tools/")


def classify_family(rel_path: str) -> str:
    """Return the op family bucket for a repo-relative POSIX path."""
    q = rel_path.replace("\\", "/").lower()
    for name, rx in _COMPILED_FAMILIES:
        if rx.search(q):
            return name
    return "other"


def is_hip_source(rel_path: str) -> bool:
    """True for .hip files and ROCm/HIP-specific .cu/.cuh sources."""
    p = rel_path.replace("\\", "/").lower()
    if p.endswith(".hip"):
        return True
    if _CU_RE.search(p):
        base = os.path.basename(p)
        return "/rocm/" in p or "/hip/" in p or "rocm" in p or "_hip." in base
    return False


def is_cuda_source(rel_path: str) -> bool:
    """True for CUDA / shared .cu/.cuh sources (excluding ROCm/HIP-only files)."""
    p = rel_path.replace("\\", "/").lower()
    return bool(_CU_RE.search(p)) and not is_hip_source(p)


def collect_files(root: Path, use_git: bool = True) -> List[str]:
    """List repo-relative POSIX paths under kyojin_core/ and tools/."""
    if use_git:
        res = subprocess.run(
            ["git", "-C", str(root), "ls-files"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return sorted(
                p for p in res.stdout.splitlines() if p.startswith(_SCOPE_PREFIXES)
            )
    out: List[str] = []
    for sub in ("kyojin_core", "tools"):
        base = root / sub
        if not base.is_dir():
            continue
        for dp, dns, fns in os.walk(base):
            dns[:] = sorted(d for d in dns if d not in _SKIP_DIRS)
            for fn in sorted(fns):
                rel = Path(dp, fn).relative_to(root).as_posix()
                out.append(rel)
    return sorted(out)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def scan_repo(root: Path | str, use_git: bool = True) -> Dict[str, object]:
    """Scan kernel sources and return structured per-family + total counts."""
    root_path = Path(root).resolve()
    table: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    other_files: List[str] = []

    for rel in collect_files(root_path, use_git=use_git):
        fam = classify_family(rel)
        full = root_path / rel
        if is_cuda_source(rel):
            text = _read_text(full)
            n = len(_GLOBAL_RE.findall(text))
            loc = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
            table[fam]["cuda_f"] += 1
            table[fam]["cuda"] += n
            table[fam]["cuda_loc"] += loc
            if fam == "other":
                other_files.append(rel)
        elif is_hip_source(rel):
            text = _read_text(full)
            n = len(_GLOBAL_RE.findall(text))
            loc = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
            table[fam]["hip_f"] += 1
            table[fam]["hip"] += n
            table[fam]["hip_loc"] += loc
            if fam == "other":
                other_files.append(rel)
        elif rel.endswith(".py"):
            text = _read_text(full)
            n_triton = text.count("@triton.jit")
            n_mlx = len(_METAL_KERNEL_RE.findall(text))
            loc = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
            if n_triton:
                table[fam]["triton_f"] += 1
                table[fam]["triton"] += n_triton
                table[fam]["triton_loc"] += loc
            if n_mlx:
                table[fam]["mlx_f"] += 1
                table[fam]["mlx"] += n_mlx
                table[fam]["mlx_loc"] += loc
            if (n_triton or n_mlx) and fam == "other":
                other_files.append(rel)

    totals: collections.Counter = collections.Counter()
    families_out: Dict[str, Dict[str, int]] = {}
    keys = ("cuda_f", "cuda", "cuda_loc", "hip_f", "hip", "hip_loc",
            "triton_f", "triton", "triton_loc", "mlx_f", "mlx", "mlx_loc")
    for fam in sorted(table):
        c = table[fam]
        totals.update(c)
        families_out[fam] = {k: int(c[k]) for k in keys}

    return {
        "root": str(root_path),
        "families": families_out,
        "totals": {k: int(totals[k]) for k in keys},
        "other": sorted(other_files),
    }


def format_markdown(report: Dict[str, object]) -> str:
    """Render inventory report as a GitHub-flavored Markdown table."""
    lines = [
        "| family | CUDA .cu (files/__global__) | HIP (files/__global__) | Triton (files/jit) | MLX metal (files/sites) |",
        "|---|---|---|---|---|",
    ]
    families = report["families"]
    assert isinstance(families, dict)
    for fam in sorted(families):
        c = families[fam]
        lines.append(
            f"| {fam} | {c['cuda_f']}/{c['cuda']} | {c['hip_f']}/{c['hip']} | "
            f"{c['triton_f']}/{c['triton']} | {c['mlx_f']}/{c['mlx']} |"
        )
    tot = report["totals"]
    assert isinstance(tot, dict)
    lines.append(
        f"| TOTAL | {tot['cuda_f']}/{tot['cuda']} | {tot['hip_f']}/{tot['hip']} | "
        f"{tot['triton_f']}/{tot['triton']} | {tot['mlx_f']}/{tot['mlx']} |"
    )
    other = report["other"]
    assert isinstance(other, list)
    lines.append("other: " + " ".join(other))
    return "\n".join(lines)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count Kyojin V2 kernel files and sites per op family and backend."
    )
    parser.add_argument(
        "root",
        nargs="?",
        default=str(Path(__file__).resolve().parents[1]),
        help="Repository root to scan (default: repo containing this script).",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown.")
    parser.add_argument("--no-git", action="store_true", help="Walk filesystem instead of git ls-files.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = scan_repo(args.root, use_git=not args.no_git)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
