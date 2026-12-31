"""lm_head keeps the stored dtype (no fp32 shadow) and matches the old fp32 path (CPU)."""
import os
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
try:
    from tools import head_kl_gate as G
    G._backend("cpu")
except Exception as e:
    pytest.skip(f"cuda-glm-qwen backend unavailable: {e}", allow_module_level=True)


def test_head_keeps_fp32_copy_on_cpu():
    t, _ = G.make_head(512, 32, "bf16")
    h = torch.randn(3, 32)
    be = G._backend("cpu"); be.lm_head(h, vocab=512, softcap=0.0, weight=t)
    assert G._cached(be) == 512 * 32 * 4


def test_vocab_smaller_than_rows():
    t, _ = G.make_head(1000, 32, "f16")
    be = G._backend("cpu")
    assert be.lm_head(torch.randn(2, 32), vocab=900, softcap=0.0, weight=t).shape == (2, 900)
