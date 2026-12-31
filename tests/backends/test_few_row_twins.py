"""The ops before a few-row product write the saturated fp16 rows it reads (graph/exl3_block.with_twin / half_memo): the same bits as the clamp + cast they save."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA or ROCm device", allow_module_level=True)

from kyojin_core.ext import portable_glue as PG  # noqa: E402
from kyojin_core.graph.exl3_block import twin16  # noqa: E402

BIG = 7e4                                                                  # past the largest fp16


def cast(y):
    return y.clamp(-65504.0, 65504.0).to(torch.float16)


@pytest.mark.parametrize("dt", [torch.float32, torch.float16])
@pytest.mark.parametrize("rows,cols", [(1, 19968), (2, 1024), (8, 19968), (5, 1027)])
def test_swiglu_reads_the_columns_of_one_joined_product(rows, cols, dt):
    if PG._ext_fn("portable_swiglu_rows") is None:
        pytest.skip("extension built before this op")
    j = torch.randn(rows, 2 * cols, device="cuda", generator=torch.Generator("cuda").manual_seed(rows)).to(dt) * 3
    if dt == torch.float32:
        j[0, 0], j[0, cols] = 300.0, BIG
    g, u = j[:, :cols], j[:, cols:]
    y = PG.try_portable_swiglu(g, u, dt)
    assert torch.equal(y, PG._run("portable_swiglu", torch.empty_like(g.contiguous()), g.contiguous(), u.contiguous()))
    if dt == torch.float32:
        assert torch.equal(twin16(y), cast(y)) and torch.isfinite(twin16(y)).all()
        y.add_(1.0)
        assert twin16(y) is None                                           # written since: the product casts again


@pytest.mark.skipif(bool(getattr(torch.version, "hip", None)), reason="CUDA glue")
def test_sigmoid_gate_and_norm_write_saturated_rows():
    pytest.importorskip("triton")
    from kyojin_core.backends.cuda import glue_small as GS, glue_triton as GT
    x, g = torch.randn(3, 4096, device="cuda") * 4, torch.randn(3, 4096, device="cuda") * 8
    x[0, 0], g[0, 0], x[1, 1], g[1, 1] = BIG, 40.0, -BIG, 40.0
    y = GS.sigmoid_gate(x, g)
    assert torch.equal(twin16(y), cast(y)) and torch.isfinite(twin16(y)).all()
    w = torch.ones(4096, device="cuda")
    w[7] = 1e6
    for y, y16 in (GT.rmsw2(x, w, 1e-6), GT.add_rmsw2(x, g, w, 1e-6)[1:]):
        assert torch.equal(y16, cast(y)) and torch.isfinite(y16).all()


def test_a_product_takes_the_twin_and_gives_the_same_bits(monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.backends import foreign_quant_kernels as FQ, linear_route as lr
    from kyojin_core.graph.exl3_block import with_twin
    seen, x = [], torch.randn(4, 1024, device="cuda")
    monkeypatch.setattr(FQ._fp4_rows, "product", lambda ent, xs, dt: seen.append(xs))
    monkeypatch.setattr(FQ._prompt_rows, "serves_few", lambda *a: False)       # the FEW_ROWS kernel itself, whatever this card prefers
    op = FQ._TorchLinear.__new__(FQ._TorchLinear)
    op.owner, op.route, op.dev, op.out_dt, op.ent = SimpleNamespace(), lr.FEW_ROWS, x.device, torch.float32, SimpleNamespace(k=1024)
    op.stack(op.ent, x)
    op.stack(op.ent, with_twin(x, cast(x)))
    assert seen[0] is x and seen[1].dtype == torch.float16 and torch.equal(seen[1], cast(x))
