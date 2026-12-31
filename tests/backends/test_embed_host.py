# SPDX-License-Identifier: MIT
"""the stored-weight backend: host-side embed gather rows equal the device-table gather."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from tools.head_kl_gate import _backend  # noqa: E402


class _T:
    def __init__(self, a, fmt):
        self.a, self.fmt, self.shape, self.nbytes, self.name = a, fmt, a.shape, a.nbytes, "embed"

    def view(self):
        return self.a.view(np.uint8).reshape(-1)


@pytest.mark.parametrize("fmt,dt", [("f16", np.float16), ("f32", np.float32)])
def test_host_rows_match_table(fmt, dt, monkeypatch):
    a = np.random.default_rng(0).standard_normal((50, 16)).astype(dt)
    be = _backend("cpu")
    t = _T(a, fmt)
    ids = torch.tensor([3, 49, 0, 3])
    r = be.host_embed_rows(t, ids)
    assert np.array_equal(r.numpy(), a[ids.numpy()].astype(np.float32))
    monkeypatch.setattr(be, "_host_embed", lambda table: True, raising=False)       # the host gather forced on (the auto rule needs a tight GPU)
    x = be.embed(ids, norm_eps=1e-6, table=t, scale=2.0)
    assert np.allclose(x.numpy(), 2 * a[ids.numpy()].astype(np.float32))


@pytest.mark.parametrize("fmt,dt", [("f16", np.float16), ("f32", np.float32)])
def test_a_table_held_on_the_device_gives_the_bits_of_the_host_rows(fmt, dt):
    from kyojin_core.backends.torch_weights_backend import KIT
    a = np.random.default_rng(1).standard_normal((50, 16)).astype(dt)
    ids, t = torch.tensor([3, 49, 0, 3]), _T(a, fmt)
    tab = KIT.stored_table(t, "cpu")
    assert not hasattr(tab, "rows") and tab.element_size() == a.itemsize                    # as stored, and never staged
    assert np.array_equal(tab[ids].float().numpy(), a[ids.numpy()].astype(np.float32))      # what host_embed_rows gives (above)


def test_a_table_goes_to_the_device_only_with_room_to_spare():
    from kyojin_core.engine.graph_decode_inputs import TABLE_ROOM, table_on_device
    t = _T(np.zeros((64, 16), np.float16), "f16")
    need = t.nbytes * TABLE_ROOM
    assert table_on_device(t, need + 30, 10, 20) and not table_on_device(t, need + 29, 10, 20)
    assert not table_on_device(t, None, 0, 0)                                                # no accelerator
    assert not table_on_device(_T(np.zeros((64, 16), np.uint8), "q8_0"), 1 << 40, 0, 0)
