"""16-bit residual stream, few-row router on the dense-GEMV route (ROCm decode): the router reads the fp16 rows in place (the GEMV widens them on
load) instead of an fp32 copy: same experts and weights bit for bit as routing the fp32 copy, and no cast launch."""
import pytest

torch = pytest.importorskip("torch")

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and getattr(torch.version, "hip", None)), reason="ROCm GPU")


def _casts(fn):
    from torch.utils._python_dispatch import TorchDispatchMode
    seen = []

    class M(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if str(func.overloadpacket) in ("aten._to_copy", "aten.copy_"):
                seen.append(str(func))
            return func(*args, **(kwargs or {}))
    with M():
        out = fn()
    return out, seen


@gpu
@pytest.mark.parametrize("rows,n_exp,k,wdt", [(1, 512, 3072, torch.float32), (4, 512, 3072, torch.float32), (1, 256, 2048, torch.bfloat16)])
@pytest.mark.parametrize("score,bias", [("sigmoid", True), ("softmax", False)])
def test_router_reads_16bit_rows_in_place(rows, n_exp, k, wdt, score, bias):
    from kyojin_core.backend import get_backend
    be = get_backend("rocm")
    g = torch.Generator(device="cuda").manual_seed(rows * 7 + n_exp)
    router = (torch.randn(n_exp, k, device="cuda", generator=g) * 0.05).to(wdt)
    b = torch.randn(n_exp, device="cuda", generator=g) * 0.1 if bias else None
    x16 = (torch.randn(rows, k, device="cuda", generator=g) * 2).half()
    kw = dict(top_k=16, score=score, norm=True, scale=2.5, router=router, bias=b)
    be.moe_route(x16, **kw)                                  # a bf16 router is widened once, on first use, and cached
    (sel, w), casts = _casts(lambda: be.moe_route(x16, **kw))
    sel_r, w_r = be.moe_route(x16.float(), **kw)
    assert torch.equal(sel, sel_r) and torch.equal(w, w_r)
    assert casts == []                                            # was one fp32 copy of the rows per router call
