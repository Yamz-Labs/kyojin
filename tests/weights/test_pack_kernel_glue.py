# SPDX-License-Identifier: MIT
"""The kernel-independent glue of the pack objects (weights/pack_bind): fused-group gate and EXL3 host stack upload."""
import types

import numpy as np

from kyojin_core.weights.pack_bind import _Exl3MultiLinearBase, _PackWeightsBase


class _O:
    def dtype_of(self, x):
        return str(x.dtype)

    def cast(self, x, dt):
        return x.astype(dt)

    def put(self, a):
        return np.asarray(a)

    def eval(self, *xs):
        pass


class _Grp:
    def can_fuse(self, t):
        return t <= 4

    def fused(self, x, fq8):
        return x * 2


class _Multi(_Exl3MultiLinearBase):
    built = 0
    o = _O()
    kit = types.SimpleNamespace(gpu=lambda: True)

    def _group_kernel(self):
        type(self).built += 1
        return _Grp()


def test_fused_gate_builds_the_kernel_once_and_refuses_other_shapes():
    m = _Multi([None, None])
    x = np.ones((1, 2, 3, 128), np.float16)
    assert np.array_equal(m._fused(x), x * 2) and np.array_equal(m._fused(x), x * 2) and _Multi.built == 1
    for bad in (x.astype(np.float32), np.ones((2, 2, 3, 128), np.float16), np.ones((1, 2, 5, 128), np.float16), np.ones((1, 2, 3, 64), np.float16)):
        assert m._fused(bad) is None


def test_fused_gate_without_a_kernel():
    class NoKernel(_Multi):
        def _group_kernel(self):
            raise ImportError("no extension")

    assert NoKernel([None, None])._fused(np.ones((1, 2, 1, 128), np.float16)) is None


def test_exl3_host_stack_goes_to_the_kit_constructor_and_drops_the_host_buffer():
    cleared = []
    kit = types.SimpleNamespace(o=_O(), clear_cache=lambda: cleared.append(1),
                                exl3_stack=lambda w, off, ks, suh, svh, kt, nt, cb: types.SimpleNamespace(offset=off, k=ks, suh=suh, svh=svh, words=w, tail=(kt, nt, cb)))
    h = {"buf": np.arange(4, dtype=np.uint32), "off": [0], "ks": [1], "suh": [2], "svh": [3], "kt": 5, "nt": 6, "cb": 7}
    st = _PackWeightsBase._dev_exl3_stack_host(types.SimpleNamespace(kit=kit), h)
    assert "buf" not in h and st.words.tolist() == [0, 1, 2, 3] and st.tail == (5, 6, 7) and cleared == [1]
