# SPDX-License-Identifier: MIT
"""batch_vram.Headroom: the reserve the park / snapshot allocations fall back on."""
import pytest

from kyojin_core.server import batch_vram as V


class OOM(RuntimeError):
    pass


class Rt:
    def __init__(self, free, total=24 << 30):
        self.free, self.total = free, total

    def accel(self):
        return True

    def mem_info(self):
        return self.free, self.total

    def cache_bytes(self):
        return 0

    def zeros(self, shape, dtype, dev):
        return bytearray(1)


@pytest.fixture
def rt(monkeypatch):
    r = Rt(1 << 30)
    monkeypatch.setattr(V, "_rt", lambda: r)
    monkeypatch.setattr(V, "is_oom", lambda e: isinstance(e, OOM))
    return r


def test_oom_gives_one_piece_back_at_a_time_then_takes_them_again(rt):
    said = []
    h = V.Headroom(note=said.append)
    assert h.fill()
    full = len(h.held)
    seen = []

    def fn():
        seen.append(len(h.held))
        if len(h.held) > full - 2:
            raise OOM("out of memory")
        return 7

    assert h.run(fn) == 7
    assert seen == [full, full - 1, full - 2] and said == ["headroom_release"] * 2
    assert len(h.held) == full


def test_nothing_left_or_another_error_goes_up(rt):
    h = V.Headroom()

    def oom():
        raise OOM("out of memory")

    with pytest.raises(OOM):
        h.run(oom)                                                     # nothing held: once, then up
    h.fill()
    with pytest.raises(ValueError):
        h.run(lambda: int("x"))
    assert h.held
    with pytest.raises(OOM):
        h.run(oom)
    assert not h.held


def test_a_full_card_is_not_asked(rt):
    rt.free = 1 << 20
    assert not V.Headroom().fill()
