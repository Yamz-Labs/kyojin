import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_weights_backend as G  # noqa: E402


def test_row_chunked_dequant_matches_whole():
    rows, cols = 70, 64
    blocks = torch.randint(0, 256, (rows * cols // 32, 34), dtype=torch.uint8)
    blocks[:, :2] = torch.tensor([0, 0x3C], dtype=torch.uint8)            # fp16 scale 1.0
    full = G.dequant(blocks.reshape(-1), "q8_0", (rows, cols)).to(torch.bfloat16)
    got = G.KIT.dequant_rows_dense(blocks.reshape(-1), "q8_0", (rows, cols), torch.bfloat16, rows_per=16)
    assert torch.equal(full, got)
