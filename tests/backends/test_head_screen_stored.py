# SPDX-License-Identifier: MIT
"""The second stage of a screened head on the stored rows (fp4_rows.rescore): kept rows are the exact product of the decoded matrix, the others keep the screen's value."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA or ROCm")

from kyojin_core.backends import fp4_rows as F4


@pytest.mark.parametrize("fmt,row_bytes", [("q5_k", 176), ("q6_k", 210), ("q8_0", None)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_rescore_stored_rows(fmt, row_bytes, dtype):
    if not F4.rescores(fmt, 2048):
        pytest.skip(f"no {fmt} rescore kernel here")
    V, K, T = 1000, 2048, 3
    g = torch.Generator().manual_seed(1)
    if fmt == "q8_0":                                    # 34-byte blocks: fp16 scale, 32 int8
        qs = torch.randint(0, 256, (V, K // 32, 34), dtype=torch.uint8, generator=g)
        qs[..., :2] = torch.frombuffer(bytearray(torch.tensor([0.01], dtype=torch.float16).numpy().tobytes()), dtype=torch.uint8)
        qs = qs.reshape(V, -1)
    else:                                                # 256-value blocks: any codes, then a finite fp16 scale in the last two (q6_k d) or the first (q5_k d, dmin)
        qs = torch.randint(0, 256, (V, K // 256, row_bytes), dtype=torch.uint8, generator=g)
        scale = torch.frombuffer(bytearray(torch.tensor([0.001], dtype=torch.float16).numpy().tobytes()), dtype=torch.uint8)
        if fmt == "q6_k":
            qs[..., 208:210] = scale
        else:
            qs[..., 0:2], qs[..., 2:4] = scale, scale
        qs = qs.reshape(V, -1)
    qs = qs.cuda().contiguous()
    w = F4.decode(fmt, qs, None, V, K).double()
    x = torch.randn(T, K, generator=g).to(dtype).cuda()
    exact = (x.double() @ w.T).float() * 0.5
    s = torch.full((T, V), -1.0, device="cuda")
    err = torch.zeros(V, device="cuda")
    keep = torch.arange(V, device="cuda") % 7 == 0
    s[:, keep] = 1.0                                     # floor 0: only these rows are recomputed
    lim = torch.stack([torch.zeros(T), torch.ones(T)], -1).cuda()
    y = F4.rescore(fmt, s, x, qs, None, 0.5, err, lim, 0.0)
    assert torch.equal(y[:, ~keep], s[:, ~keep])
    tol = 2e-5 * float(exact.abs().max())
    assert float((y[:, keep] - exact[:, keep]).abs().max()) <= tol
