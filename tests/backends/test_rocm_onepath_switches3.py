"""ROCm one-path (second set): the test-only KYOJIN_* switches removed from the ROCm path (torch_rocm, torch_patterns, attn_kernels, fastops_triton, fuse_triton,
foreign_quant_kernels) stay removed: no file of the repo reads or sets them again (their default branch is the only code path)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REMOVED = (
    "KYOJIN_CK_ATTN_PF_ALLOW_RATIO", "KYOJIN_FQ_GEMV_MAXM", "KYOJIN_FQ_KQ_ROWS16",
    "KYOJIN_FQ_KQ_WMMA", "KYOJIN_FQ_Q8_ROWS16", "KYOJIN_FQ_Q8_WMMA",
    "KYOJIN_GQA_TRITON", "KYOJIN_HC_UPMIX_HIP", "KYOJIN_HIP_VERIFY_GRAPH",
    "KYOJIN_MIX_PF_INPLACE", "KYOJIN_MLA_FULL_GRAPH", "KYOJIN_MLA_ROWS_MIN",
    "KYOJIN_ROCM_CLIP_K", "KYOJIN_ROCM_CONV_BATCH", "KYOJIN_ROCM_OFF_ATTN_GATE",
    "KYOJIN_ROCM_OFF_LINEAR", "KYOJIN_ROCM_OFF_RELB", "KYOJIN_ROCM_OFF_ROUTE_PLAN",
    "KYOJIN_SERVE_HIP_FALLBACK", "KYOJIN_SWA_POOL_GRAPH",
)
SKIP = {Path(__file__).resolve()}


def test_removed_rocm_switches_have_no_reference():
    pat = re.compile(r"\b(" + "|".join(REMOVED) + r")\b")
    hits = []
    for sub in ("kyojin_core", "tools", "tests", "docs"):
        for p in (ROOT / sub).rglob("*"):
            if p.is_file() and p.resolve() not in SKIP and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".hip", ".md", ".sh", ".txt", ".json", ".toml", ".yaml"):
                for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                    if pat.search(line):
                        hits.append(f"{p.relative_to(ROOT)}:{i}")
    assert not hits, hits[:20]
