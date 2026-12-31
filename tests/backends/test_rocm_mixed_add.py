import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU op", allow_module_level=True)
from kyojin_core.backends.torch_rocm import TorchRocmBackend


@pytest.mark.parametrize("da,db,sa,sb", [
    (torch.float32, torch.float16, (1, 3072), (1, 3072)), (torch.float16, torch.float32, (4, 3072), (4, 3072)),
    (torch.bfloat16, torch.float32, (3, 4, 512), (3, 1, 512)), (torch.float16, torch.bfloat16, (7, 256), (256,)),
    (torch.float16, torch.float16, (2, 64), (2, 64))])
@pytest.mark.parametrize("scale", [None, 0.5])
def test_mixed_float_add_is_the_promoted_add_bit_for_bit(da, db, sa, sb, scale):
    g = torch.Generator(device="cuda").manual_seed(0)
    a = (torch.randn(*sa, device="cuda", generator=g) * 3).to(da)
    b = (torch.randn(*sb, device="cuda", generator=g) * 3).to(db)
    be = TorchRocmBackend.__new__(TorchRocmBackend)
    y = be.add(a, b, scale=scale)
    r = a + b
    r = r if scale is None else r * float(scale)
    assert y.dtype == r.dtype and torch.equal(y, r)


def test_zero_dim_operand_keeps_torch_promotion():
    a = torch.randn(64, device="cuda").half()
    b = torch.tensor(1.0009765625, device="cuda")
    be = TorchRocmBackend.__new__(TorchRocmBackend)
    y = be.add(a, b)
    assert y.dtype == torch.float16 and torch.equal(y, a + b)


@pytest.mark.parametrize("da,db", [(torch.float32, torch.float16), (torch.float16, torch.float32), (torch.bfloat16, torch.float32)])
def test_same_shape_fp32_promotion_is_one_launch(da, db):
    """same-shape operands promoted to fp32 (fp32 routed-MoE sum + 16-bit shared expert): one fused launch, no cast launch, same bits"""
    from torch.utils._python_dispatch import TorchDispatchMode
    ops = []

    class M(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            ops.append(str(func.overloadpacket))
            return func(*args, **(kwargs or {}))
    g = torch.Generator(device="cuda").manual_seed(1)
    a = (torch.randn(1, 3072, device="cuda", generator=g) * 3).to(da)
    b = (torch.randn(1, 3072, device="cuda", generator=g) * 3).to(db)
    be = TorchRocmBackend.__new__(TorchRocmBackend)
    with M():
        y = be.add(a, b)
    assert torch.equal(y, a + b) and y.dtype == torch.float32
    assert not [o for o in ops if o in ("aten._to_copy", "aten.add", "aten.copy_")]


@pytest.mark.parametrize("da,db,sa,sb", [(torch.float32, torch.float16, (8, 1024), (8, 1024)), (torch.bfloat16, torch.float32, (1, 1024), (1, 1024)),
                                         (torch.float16, torch.bfloat16, (3, 64), (3, 64)), (torch.float32, torch.float16, (3, 64), (1, 64))])
def test_the_add_of_the_fused_rows_is_the_same_promoted_add(da, db, sa, sb):
    from types import SimpleNamespace
    from kyojin_core.backends.torch_fused_rows import add
    g = torch.Generator(device="cuda").manual_seed(2)
    a, b = (torch.randn(*sa, device="cuda", generator=g) * 3).to(da), (torch.randn(*sb, device="cuda", generator=g) * 3).to(db)
    y = add(SimpleNamespace(fused_ok=lambda x: False), a, b)
    assert y.dtype == (a + b).dtype and torch.equal(y, a + b)
