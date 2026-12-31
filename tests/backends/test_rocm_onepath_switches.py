"""ROCm one-path: the KYOJIN_* switches removed from the ROCm path (torch_rocm, torch_patterns, attn_kernels, fastops_triton, fuse_triton,
foreign_quant_kernels) stay removed: no file of the repo reads or sets them again (their default branch is the only code path)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REMOVED = (
    "KYOJIN_HC_MIX_IEEE", "KYOJIN_HC_MIX_MM", "KYOJIN_HC_FIN_1PASS",
    "KYOJIN_HC_ONEPASS_WARPS", "KYOJIN_HC_RESID_V2", "KYOJIN_DENSE_GEMV_MTSK",
    "KYOJIN_DENSE_GEMV_MT", "KYOJIN_DENSE_SHAPES", "KYOJIN_DENSE_SK_PART",
    "KYOJIN_HC_INJ_F32", "KYOJIN_CK_KV_HM", "KYOJIN_CK_ATTN_PF_MIN",
    "KYOJIN_CK_ATTN_PF_MAX_GB", "KYOJIN_CK_ATTN_PF_WORK", "KYOJIN_PREFILL_BLOCK_MIN",
    "KYOJIN_MLA_WIN_MULTI", "KYOJIN_MLA_DENSE_MB", "KYOJIN_MLA_SPLIT_MIN",
    "KYOJIN_MLA_SPLIT_S", "KYOJIN_GQA_PF_SPLITK", "KYOJIN_FQ_STAGE_PIN",
    "KYOJIN_EXPERT_HOST_RESERVE_GB", "KYOJIN_UPLOAD_TRACE", "KYOJIN_FQ_MOE_DEC",
    "KYOJIN_FQ_MOE_DEC_PARITY", "KYOJIN_FQ_MOE_DEC_LOG", "KYOJIN_FQ_PF_BMM",
    "KYOJIN_ROPE_MH", "KYOJIN_ROCM_OFF_PATTERNS", "KYOJIN_ROCM_OFF_KV2",
    "KYOJIN_ROCM_NO_MOEFFN", "KYOJIN_CAPTURE_WHY", "KYOJIN_ROCM_DENSE_TRITON_GEMV",
    "KYOJIN_ROCM_OFF_CTRL", "KYOJIN_ROCM_HC_FUSED", "KYOJIN_ROCM_OFF_MIX",
    "KYOJIN_ROCM_OFF_HEAD", "KYOJIN_ROUTE_TOPK_FUSED", "KYOJIN_ROUTE_TOPK_DEC",
    "KYOJIN_ROCM_NO_PATTERNS",
    "KYOJIN_HC_ONEPASS", "KYOJIN_HC_MIX_RS", "KYOJIN_FQ_MOE_PF_NOSYNC",
    "KYOJIN_FQ_UPLOAD_NOCACHE", "KYOJIN_MLA_ABSORB_BATCH", "KYOJIN_ROUTE_F16MM",
    "KYOJIN_ATTN_LR",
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
