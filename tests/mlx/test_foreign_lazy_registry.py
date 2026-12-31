"""foreign_linear's lazy-producer registry (_LAZY: id(array) -> (weakref, kind, operands)) holds the operands strongly: an entry must leave the
registry when its array dies. A size-triggered sweep (> 256 entries) kept up to 256 dead producers' operands alive: a prompt piece's row-sized
activations stayed allocated until the sweep (~3.5 MB per row on a 64-layer model, one piece per lane of a 4-lane full-chunk prefill: the
q27 4-agent peak). Here: the operands go with their array, a live array keeps its entry (launch folding unchanged), an id reused by a newer array
is not dropped by the old array's callback."""
import weakref

import gc

import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("MLX buffer accounting (Metal)", allow_module_level=True)

from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402

MiB = 2 ** 20


@pytest.fixture(autouse=True)
def gpu():
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    FL._LAZY.clear()
    yield
    FL._LAZY.clear()
    mx.set_default_device(dev0)


def _active():
    mx.synchronize()
    gc.collect()
    mx.clear_cache()
    return mx.get_active_memory()


def test_dead_producers_release_their_operands():
    base = _active()
    for i in range(8):                                                   # 8 producers of a 32 MiB fp32 operand each, far below any sweep size
        x2 = mx.ones((4096, 2048), dtype=mx.float32) * (i + 1)
        y = FL.cast16(x2)                                                # registers "raw": (x2,)
        mx.eval(y)
        del x2, y
    held = _active() - base
    assert len(FL._LAZY) == 0, f"{len(FL._LAZY)} dead producers still registered"
    assert held < 2 * MiB, f"dead producers' operands still allocated: {held / MiB:.0f} MiB"


def test_live_producer_keeps_its_entry_and_values():
    x2 = mx.arange(64, dtype=mx.float32).reshape(8, 8)
    y = FL.cast16(x2)
    info = FL._lazy_get(y, "raw")
    assert info is not None and info[0] is x2 and FL._lazy_get(y, "scaled") is None
    z = FL._carry(y, y.reshape(2, 4, 8))                                 # a reshape on the same last axis carries the operands, reshaped
    zi = FL._lazy_get(z, "raw")
    assert zi is not None and zi[0].shape == (2, 4, 8)
    assert mx.array_equal(y, x2.astype(mx.float16)).item()


def test_reused_id_is_not_dropped_by_the_old_callback():
    old = FL.cast16(mx.ones((4, 4)))
    key, ref_old = id(old), FL._LAZY[id(old)][0]
    new = mx.zeros((4, 4), dtype=mx.float16)
    FL._LAZY[key] = (weakref.ref(new), "raw", (new,))                 # the id now names another live array
    FL._lazy_drop(ref_old, key)                                          # the old array's callback runs late
    assert FL._LAZY.get(key, (None,))[0]() is new
    del old
