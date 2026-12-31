"""OpTable.zeros on every table: dtype as a name or as an array's dtype; third argument a reference array, a device or nothing."""
import pytest

from kyojin_core.graph.ops import get_ops


@pytest.mark.parametrize("name,lib", [("torch", "torch"), ("mlx", "mlx.core")])
def test_zeros_accepts_names_dtypes_and_refs(name, lib):
    pytest.importorskip(lib)
    o = get_ops(name)
    ref = o.zeros((2,), "float32")
    for third in (None, ref, o.device_of(ref)):
        z = o.zeros((2, 3), ref.dtype, third)
        assert tuple(z.shape) == (2, 3) and z.dtype == ref.dtype
    assert o.zeros((2,), "int8").dtype != ref.dtype
