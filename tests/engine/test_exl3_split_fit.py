from kyojin_core.engine.exl3_route import split_until_fit


def _plan(rows, cap):
    ran = []

    def fits(a, b):
        if b - a > cap:
            return False
        ran.append((a, b))
        return True
    split_until_fit(0, rows, fits, lambda a, b: ran.append((a, b)))
    return ran


def test_halves_until_the_row_kernel_fits():
    assert _plan(16, 8) == [(0, 8), (8, 16)]
    assert _plan(5, 2) == [(0, 2), (2, 3), (3, 5)]


def test_single_rows_use_the_one_row_launch():
    assert _plan(3, 0) == [(0, 1), (1, 2), (2, 3)]


def test_dense_reference_of_a_bound_stack_is_the_oracle_transposed():
    import pytest
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.ref.exl3 import CB_MCG, dequant, dequant_parts
    g = torch.Generator().manual_seed(0)
    p = {"trellis": torch.randint(-32768, 32767, (8, 16, 32), dtype=torch.int16, generator=g),
         "suh": torch.rand(128, generator=g).half(), "svh": torch.rand(256, generator=g).half(), "mcg": torch.ones(1)}
    want = dequant(p["trellis"], p["suh"], p["svh"], CB_MCG, torch.float32).T
    assert torch.equal(dequant_parts(get_ops("torch"), p), want)
