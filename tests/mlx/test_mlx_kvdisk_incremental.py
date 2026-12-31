"""MLX disk KV restore streams each mx.array leaf page-by-page into one destination buffer via in-place slice_update donation:
bit-exact across dtypes / shapes / unaligned pages, shared identity and nested containers, template arrays untouched, and peak
memory close to one copy of the restored state instead of host blob + decoded copy."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.engine import kv_disk as K  # noqa: E402


def _ids(n=10):
    return list(range(1, n + 1))


def _store(tmp_path, name="toy", page=K.PAGE):
    return K.KvDisk(str(tmp_path), {"backend": "mlx", "model": name}, writer=False, block=1, page=page)


def _bytes(a):
    a = mx.array(a)
    if a.size == 0:
        return b""
    return np.array(a.reshape((1,)).view(mx.uint8) if not a.shape else a.reshape((-1,)).view(mx.uint8)).tobytes()


def _assert_same(a, b, path=""):
    assert type(a) is type(b), path
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _assert_same(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, mx.array):
        assert a.dtype == b.dtype and a.shape == b.shape, (path, a.dtype, b.dtype, a.shape, b.shape)
        assert _bytes(a) == _bytes(b), path
    else:
        assert a == b, path


def test_incremental_restore_is_bit_exact_across_dtypes_shapes_and_unaligned_pages(tmp_path):
    rng = np.random.default_rng(3)
    shared = mx.array(rng.normal(size=(3, 5)).astype(np.float32))
    state = {
        "f32": mx.array(rng.normal(size=(3, 5)).astype(np.float32)),
        "f16": mx.array(rng.normal(size=(2, 3)).astype(np.float16)),
        "bf16": mx.array(rng.normal(size=(2, 3)).astype(np.float32)).astype(mx.bfloat16),
        "i32": mx.array(rng.integers(-10, 10, size=(4,), dtype=np.int32)),
        "bool": mx.array([True, False, True]),
        "scalar": mx.array(np.float32(3.5)),
        "empty": mx.zeros((0, 3), dtype=mx.float32),
        "shared1": shared,
        "shared2": shared,
        "nested": [{"x": mx.ones((2, 2), dtype=mx.float32)}, (mx.array(np.arange(6, dtype=np.float32).reshape(2, 3)),)],
    }
    d = _store(tmp_path, page=7)                                  # pages cut through elements: byte slices still restore bit-exact
    ids = _ids()
    assert d.save(ids, 5, state)
    got = d.load(ids, 5)
    assert got is not None
    tree, _ = got
    _assert_same(state, tree)
    assert tree["shared1"] is tree["shared2"]                     # identity kept through prebuilt leaves


def test_restore_leaves_template_arrays_untouched(tmp_path):
    rng = np.random.default_rng(4)
    saved = {"kv": {"kk": mx.array(rng.normal(size=(4, 8)).astype(np.float32)), "vv": mx.array(rng.normal(size=(4, 8)).astype(np.float16)), "n": 5}}
    d = _store(tmp_path, page=13)
    ids = _ids()
    assert d.save(ids, 5, saved)
    tpl = {"kv": {"kk": mx.zeros((4, 8), dtype=mx.float32), "vv": mx.zeros((4, 8), dtype=mx.float16), "n": 0}}
    got = d.load(ids, 5, template=lambda: (tpl, None))
    assert got is not None
    tree, _ = got
    _assert_same(saved, tree)
    assert not np.frombuffer(_bytes(tpl["kv"]["kk"]), np.uint8).any() if _bytes(tpl["kv"]["kk"]) else True
    assert not np.frombuffer(_bytes(tpl["kv"]["vv"]), np.uint8).any() if _bytes(tpl["kv"]["vv"]) else True


def test_incremental_restore_slice_update_chunks_and_single_copy_peak(tmp_path, monkeypatch):
    nbytes = 2 * 1024 * 1024
    page = 4096
    d = _store(tmp_path, name="peak", page=page)
    src = np.random.default_rng(5).normal(size=(nbytes // 4,)).astype(np.float32)
    arr = mx.array(src)
    mx.eval(arr)
    ids = _ids()
    assert d.save(ids, 5, {"kv": {"kk": arr, "n": 5}})
    del arr
    mx.clear_cache()
    from kyojin_core.backends import mlx_codec
    monkeypatch.setattr(mlx_codec, "OPEN_LEAF_CHUNK", page)       # one device write a page here (the default stages 64 MiB)
    calls = []
    real = mx.slice_update

    def spy(dst, upd, *args, **kwargs):
        calls.append((dst.dtype, tuple(upd.shape)))
        return real(dst, upd, *args, **kwargs)

    monkeypatch.setattr(mx, "slice_update", spy)
    mx.reset_peak_memory()
    base = int(mx.get_active_memory())
    got = d.load(ids, 5)
    assert got is not None
    tree, _ = got
    out = tree["kv"]["kk"]
    mx.eval(out)
    assert out.dtype == mx.float32 and out.shape == src.shape and np.array_equal(np.array(out), src)
    peak_delta = int(mx.get_peak_memory()) - base
    assert len(calls) == nbytes // page                           # every nonzero disk page is written incrementally
    assert all(dt == mx.uint8 and 0 < sh[0] <= page for dt, sh in calls)
    assert peak_delta < nbytes + 4 * page + 64 * 1024             # one destination copy + tiny chunk, never 2 full copies


def test_zero_pages_restore_bit_exact_without_slice_update(tmp_path, monkeypatch):
    d = _store(tmp_path, name="zeros", page=1024)
    z = mx.zeros((1024, 4), dtype=mx.float32)
    ids = _ids()
    assert d.save(ids, 5, {"z": z, "n": 5})
    calls = []
    real = mx.slice_update
    monkeypatch.setattr(mx, "slice_update", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    got = d.load(ids, 5)
    assert got is not None
    tree, _ = got
    mx.eval(tree["z"])
    assert tree["z"].shape == (1024, 4) and tree["z"].dtype == mx.float32
    assert not np.frombuffer(_bytes(tree["z"]), np.uint8).any()
    assert calls == []                                             # zero pages cost nothing: the destination is already zeroed
