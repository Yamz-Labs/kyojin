# SPDX-License-Identifier: MIT
"""set_dense_dtype holds one original and its copy at a time, not every dense matrix twice (up to 10 GB of peak RAM on a Mac load)."""
import types
import weakref

from kyojin_core.weights.pack_bind import _PackWeightsBase


class _Array:
    def __init__(self, dtype):
        self.dtype, self.shape = dtype, (4, 4)

    def __abs__(self):
        return types.SimpleNamespace(max=lambda: 1.0)


def test_each_original_is_freed_before_the_next_cast():
    originals, alive = [], []

    def cast(v, dtype):
        alive.append(sum(r() is not None for r in originals))
        return _Array(dtype)
    ops = types.SimpleNamespace(is_tensor=lambda v: isinstance(v, _Array), dtype_of=lambda v: v.dtype, cast=cast, eval=lambda v: None)
    w = _PackWeightsBase.__new__(_PackWeightsBase)                            # the cache logic only: no weight source
    w.kit, other = types.SimpleNamespace(o=ops), object()
    w.cache = {f"w{i}": _Array("bfloat16") for i in range(4)}
    w.cache.update(tied=w.cache["w0"], stored=other, norm=_Array("float32"))
    originals += [weakref.ref(w.cache[f"w{i}"]) for i in range(4)]
    kept = w.cache["norm"]
    assert w.set_dense_dtype("float16") == 4
    assert alive == [4, 3, 2, 1] and not any(r() for r in originals)
    assert w.cache["tied"] is w.cache["w0"] and {w.cache[f"w{i}"].dtype for i in range(4)} == {"float16"}
    assert w.cache["stored"] is other and w.cache["norm"] is kept
