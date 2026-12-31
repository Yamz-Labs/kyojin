# SPDX-License-Identifier: MIT
"""the gated activation silu(g) * u of the op table: one launch on an accelerator, the two ops rounded once instead of twice"""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 8, 33])
def test_one_launch_is_the_product_rounded_once(rows, dt):
    from kyojin_core.ext import portable_glue
    from kyojin_core.graph import block_math as BM
    from kyojin_core.graph.ops import get_ops
    if not portable_glue.has_portable_swiglu():
        pytest.skip("no ext")
    torch.manual_seed(rows)
    o, (g, u) = get_ops("torch"), (torch.randn(rows, 1000, device="cuda", dtype=dt) * 3 for _ in range(2))
    y = o.silu_mul(g, u)
    assert y is not None and torch.equal(BM.glu_act(o, g, u, "swiglu"), y)
    exact = torch.nn.functional.silu(g.double()) * u.double()
    two = torch.nn.functional.silu(g) * u
    assert (y.double() - exact).abs().sum() <= (two.double() - exact).abs().sum()       # never further from the exact product than the pair it replaces
    if dt == torch.bfloat16:                                     # wide bf16 rows: the pair is faster
        assert o.silu_mul(g.repeat(1 + (3 << 16) // g.numel(), 1), u) is None
    strided = torch.stack([g, g], -1)[..., 0]
    assert o.silu_mul(strided, u) is None and torch.equal(BM.glu_act(o, strided, u, "swiglu"), two)
