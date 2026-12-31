"""state_bytes_by_key: bytes of the mx arrays under a states dict, by state.attr, each array once (shared slabs not double counted)."""
import pytest

mx = pytest.importorskip("mlx.core")

from functools import partial  # noqa: E402

from kyojin_core.engine import warmup  # noqa: E402
from kyojin_core.engine.runtime_iface import get_runtime  # noqa: E402

state_bytes_by_key = partial(warmup.state_bytes_by_key, get_runtime("mlx"))


class Cache:
    def __init__(self):
        self.compress = [mx.zeros((1, 8, 4), mx.float16), None]
        self.keys = [mx.zeros((1, 8, 2), mx.float16), None]
        self.offset = 3


def test_by_key_and_shared_once():
    c = Cache()
    st = {"kv0": c, "kv1": {"pool": mx.zeros((10, 4), mx.float32), "n": 3}}
    r = state_bytes_by_key(st)
    assert r["kv0.compress"] == 8 * 4 * 2 and r["kv0.keys"] == 8 * 2 * 2 and r["kv1.pool"] == 160
    seen = set()
    a = state_bytes_by_key({"a": c}, seen=seen)
    b = state_bytes_by_key({"b": c}, seen=seen)
    assert sum(a.values()) > 0 and b == {}
