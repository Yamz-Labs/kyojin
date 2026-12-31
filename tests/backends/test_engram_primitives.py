"""The n-gram engram primitives written over the OpTable (graph/engram_block) on torch tensors: host ids, upload, and the row norm
against the explicit fp32 RMSNorm formula."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def test_engram_tokens_prefer_the_host_copy_of_the_pass():
    be = TorchRef()
    tok = torch.tensor([3, 70000], device=DEV)
    be._host_tokens = None
    assert be._engram_tokens(tok, 2).tolist() == [3, 70000]
    be._host_tokens = [5, 6]
    assert be._engram_tokens(tok, 2).tolist() == [5, 6]
    be._host_tokens = [9]                                       # another row count: not this pass's copy
    assert be._engram_tokens(tok, 2).tolist() == [3, 70000]


@pytest.mark.parametrize("T", [1, 8, 40])
def test_engram_upload_and_norm_match_the_formula(T):
    be = TorchRef()
    rs = np.random.RandomState(T)
    rows_np = rs.standard_normal((T, 4, 64)).astype(np.float32)
    valid_np = (rs.rand(T, 1) > 0.3).astype(np.float32)
    x = torch.zeros((T, 2, 8), device=DEV)
    rows, valid = be._engram_upload(rows_np, valid_np, x)
    assert rows.device == x.device and rows.dtype == torch.float32 and valid.device == x.device
    ln = torch.from_numpy(rs.standard_normal((4, 64)).astype(np.float32)).to(DEV)
    eps = 1.1920929e-07
    ref = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + eps) * ln * valid[:, :, None]
    got = be._engram_norm(rows, ln, valid, eps)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
