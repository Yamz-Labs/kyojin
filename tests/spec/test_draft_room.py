"""The speculative memory floors read the pool's device (an executor has none: the capture guard never fired)."""
from kyojin_core.backends import lane_store_torch as LS
from kyojin_core.spec.binder import size_need_gib


def test_draft_room_reads_the_pools_device(monkeypatch):
    free = {"cuda:0": int(size_need_gib() * (1 << 30)) - 1}
    monkeypatch.setattr(LS, "free_vram_bytes", lambda d: free.get(d))
    pool = type("Pool", (), {"dev": "cuda:0"})()
    assert not LS.draft_room(pool)
    free["cuda:0"] += 1
    assert LS.draft_room(pool)
    assert not LS.draft_room(pool, 2 * size_need_gib())  # admission asks for more
    assert LS.draft_room(object())                       # unknown free memory never blocks
