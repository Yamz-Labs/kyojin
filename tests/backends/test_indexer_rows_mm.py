"""kpool_indexer's dense products (graph/kpool_block.rows_mm): decode / verify rows (<= 8) go through the backend's linear (the skinny GEMV the
backend dispatches, not a few-row hipBLASLt tile), more rows stay the plain product; operands and output dtype unchanged."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import kpool_block as KB
from kyojin_core.graph.ops import get_ops


class _Rec:
    def __init__(self):
        self.calls = []

    def linear(self, x, *, weight, bias=None):
        self.calls.append((tuple(x.shape), x.dtype))
        return x @ weight.T


@pytest.mark.parametrize("rows,adt,wdt", [(1, torch.float32, torch.bfloat16), (8, torch.bfloat16, torch.bfloat16), (3, torch.float32, torch.float32),
                                          (9, torch.float32, torch.bfloat16), (64, torch.float32, torch.float32)])
def test_rows_route_and_dtypes(rows, adt, wdt):
    be = _Rec()
    a = torch.randn(rows, 64).to(adt)
    w = torch.randn(16, 64).to(wdt)
    y = KB.rows_mm(be, get_ops("torch"), a, w)
    ref = (a.to(wdt) @ w.T).float() if adt != wdt else a @ w.T
    assert y.dtype == ref.dtype and torch.allclose(y.float(), ref.float(), rtol=1e-2, atol=1e-2)
    assert be.calls == ([((rows, 64), wdt)] if rows <= 8 else [])


@pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)), reason="ROCm GPU only")
@pytest.mark.parametrize("D,QL,H", [(4096, 1536, 32), (3072, 1024, 16)])
def test_indexer_decode_matches_plain_products(monkeypatch, D, QL, H):
    """the ROCm backend's indexer decode step with the backend GEMV == with the plain products (selection, scores' inputs)"""
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend()
    g = torch.Generator(device="cuda").manual_seed(1)
    r = lambda *s, sc=1.0, dt=torch.bfloat16: (torch.randn(*s, generator=g, device="cuda") * sc).to(dt)
    IDX = dict(n_head=H, head_dim=128, top_k=2048, kpool=4, select_tail=True, rope_dim=64, rope_base=1e4, eps=1e-5)
    IW = dict(attn_k=r(128, D, sc=D ** -0.5), attn_q_b=r(H * 128, QL, sc=QL ** -0.5), k_norm=torch.ones(128, device="cuda"),
              proj=r(H, D, sc=D ** -0.5), ape=r(4, 128, sc=0.1, dt=torch.float32), gate=r(128, 128, sc=0.1), norm=torch.ones(128, device="cuda"),
              value=r(128, 128, sc=128 ** -0.5))
    cur, qa = r(1, D), r(1, QL)
    L = 16384
    out = {}
    for tag in ("plain", "routed"):
        if tag == "plain":
            monkeypatch.setattr(KB, "rows_mm", lambda be_, o_, a, w: (a.to(w.dtype) @ w.T).float() if a.dtype != w.dtype else (a @ w.T))
        else:
            monkeypatch.undo()
        be._cur_pos = torch.tensor([0], device="cuda")
        st = {"max_ctx": L + 64}
        be.kpool_indexer(cur, qa, **IDX, **IW, state=st)
        st["pk"].copy_(torch.randn(st["pk"].shape, generator=torch.Generator(device="cuda").manual_seed(2), device="cuda"))
        st["n"] = L - 1
        be._cur_pos = torch.tensor([L - 1], device="cuda")
        a = be.kpool_indexer(cur, qa, **IDX, **IW, state=st)
        out[tag] = (set(a.top_p.reshape(-1)[a.valid_p.reshape(-1)].tolist()), st["ik_buf"].clone(), st["gt_buf"].clone())
    (sp, ip, gp), (sr, ir, gr) = out["plain"], out["routed"]
    assert len(sp) == len(sr) and len(sp & sr) >= 0.995 * len(sp)
    assert torch.allclose(ip, ir, rtol=1e-2, atol=1e-3) and torch.allclose(gp, gr, rtol=1e-2, atol=1e-3)
