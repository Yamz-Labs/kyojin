"""graph/grouped_experts: the one routing rule and the one tile plan of the grouped expert kernels, the same on the torch and MLX ports."""
import dataclasses

import numpy as np
import pytest

from kyojin_core.graph.grouped_experts import Shape, Takes, pick
from kyojin_core.graph.ops import get_ops

T = Takes(("a", "b"), ("b",), (128, 64, 1), max_experts=8, min_rows=4, min_pairs=32, min_per_expert=2, max_per_expert=64)
OK = Shape("a", "a", "b", 8, 256, 64, 7, 16, 2)


@pytest.mark.parametrize("change,why", [
    ({}, ""), ({"T": 3}, "rows"), ({"k": 1}, "rows"), ({"gate": None}, "gate:not_experts"), ({"down": "a"}, "down:fmt=a"), ({"up": "b"}, "gate!=up"),
    ({"H": 192}, "H%128"), ({"I": 32}, "I%64"), ({"E": 9}, "experts"), ({"T": 400}, "rows_per_expert"), ({"act": "situ"}, "")])
def test_bounds(change, why):
    assert T.why_not(dataclasses.replace(OK, **change)) == why


def test_pick_takes_the_first_kernel_that_accepts():
    k = [type("K", (), {"takes": dataclasses.replace(T, min_rows=m)}) for m in (100, 8, 4)]
    assert pick(k, OK) == (k[1], "") and pick(k[:1], OK) == (None, "rows") and pick((), OK)[0] is None


def _ref(flat, E, tile):
    cnt = np.bincount(flat, minlength=E)
    return np.r_[0, np.cumsum(cnt)], np.r_[0, np.cumsum(-(-cnt // tile))]


@pytest.mark.parametrize("fw,E", [("torch", 24), ("mlx", 24), ("mlx", 1500)])
def test_tiles_match_numpy(fw, E):
    if fw == "torch":
        lib = pytest.importorskip("torch")
        arr = lambda a: lib.from_numpy(a)
    else:
        lib = pytest.importorskip("mlx.core")
        if not lib.metal.is_available():
            pytest.skip("no Metal GPU")
        lib.set_default_device(lib.gpu)
        arr = lib.array
    flat = np.random.default_rng(E).integers(0, E, 700)
    order, off, first = (np.array(a) for a in get_ops(fw).expert_tiles(arr(flat), E, 16))
    want_off, want_first = _ref(flat, E, 16)
    assert (off == want_off).all() and (first == want_first).all()
    assert (np.sort(order) == np.arange(700)).all() and (flat[order] == np.sort(flat)).all()
