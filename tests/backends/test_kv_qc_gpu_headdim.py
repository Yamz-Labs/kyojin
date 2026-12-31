"""Packed-KV decode on a real GPU for the head dims of the shipped models (lfm25: 32 q heads, 8 kv heads, head_dim 64; Qwen3 / Q27: head_dim 128):
quantize N prefix rows + one decode row, attend, compare with the dequantized-rows SDPA. KYOJIN_KV_BITS=4,4 on lfm25 died at warm-up with a CUDA
'misaligned address' in the paged decode path."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA device", allow_module_level=True)
from kyojin_core.kv import qc_rows, qc_static as QC


@pytest.mark.parametrize("nh,nkv,hd", [(32, 8, 64), (32, 8, 128), (16, 2, 128), (8, 8, 64), (4, 2, 64)])
@pytest.mark.parametrize("n0", [1, 37, 300])
@pytest.mark.parametrize("kb,vb", [(4, 4), (2, 2), (3, 3), (2, 3), (3, 6)])
def test_packed_decode_matches_dequant_sdpa(monkeypatch, nh, nkv, hd, n0, kb, vb):
    monkeypatch.setenv("KYOJIN_KV_BITS", f"{kb},{vb}")
    if not QC.supported(nkv, hd, "cuda"):
        pytest.skip("head dim not supported by the packed store")
    torch.manual_seed(0)
    st = {}
    QC.alloc(st, 512, nkv, hd, kb, vb, "cuda")
    if n0:
        QC.write(st, torch.randn(n0, nkv * hd, device="cuda").half(), torch.randn(n0, nkv * hd, device="cuda").half(), 0, n_kv=nkv, head_dim=hd)
    q, k, v = (torch.randn(1, nh * hd, device="cuda").half(), torch.randn(1, nkv * hd, device="cuda").half(), torch.randn(1, nkv * hd, device="cuda").half())
    pos = torch.tensor([n0], dtype=torch.int32, device="cuda")
    out = QC.attend(st, q, k, v, pos, n_head=nh, n_kv=nkv, head_dim=hd)
    torch.cuda.synchronize()                                           # a faulting kernel surfaces here (async CUDA errors)
    g = nh // nkv
    K = qc_rows.dequant_rows(st["kk"][0, :n0 + 1], st["sk"][0, :n0 + 1], kb).reshape(-1, nkv, hd).transpose(0, 1).repeat_interleave(g, 0)
    V = qc_rows.dequant_rows(st["vv"][0, :n0 + 1], st["sv"][0, :n0 + 1], vb).reshape(-1, nkv, hd).transpose(0, 1).repeat_interleave(g, 0)
    ref = torch.nn.functional.scaled_dot_product_attention(q.reshape(nh, 1, hd).float(), K.float(), V.float())
    assert torch.allclose(out, ref.reshape(1, -1), atol=2e-2, rtol=2e-2), float((out - ref.reshape(1, -1)).abs().max())
