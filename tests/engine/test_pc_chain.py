"""Prefix cache eviction order under a byte cap: the chain eviction order drops the snapshots a longer one of the same chain extends before the newest of every chain."""
from types import SimpleNamespace
from kyojin_core.engine.prefix_cache import PrefixCache


class FakeBackend:
    def snapshot(self, cache): return cache
    def nbytes(self, snap): return snap
    def draft_nbytes(self, d): return 0
    def shared_parts(self, snap): return {}
    def restore(self, snap): return snap


def fill(order, monkeypatch, mode):
    kw = {}
    if mode != "lru":                                                     # lru is the default order
        monkeypatch.setenv("KYOJIN_TEST_PC_EVICT", mode)
        kw["evict_env"] = ("KYOJIN_TEST_PC_EVICT", "lru")
    pc = PrefixCache(FakeBackend(), 16, 400, **kw)
    # two conversations A and B; A grows through 3 snapshots (each extends the previous), B has 2
    for name, ln in order:
        key = (ln, name)
        parent = next((k for k in reversed(list(pc.entries)) if k[1] == name), None)
        pc.store(key, 100, parent=parent)
    return pc


def test_lru_drops_the_oldest(monkeypatch):
    pc = fill([("A", 16), ("A", 32), ("B", 16), ("B", 32), ("A", 48)], monkeypatch, "lru")
    assert (16, "A") not in pc.entries and len(pc.entries) == 4


def test_chain_keeps_the_newest_of_each_conversation(monkeypatch):
    pc = fill([("A", 16), ("A", 32), ("B", 16), ("B", 32), ("A", 48), ("B", 48)], monkeypatch, "chain")
    assert (48, "A") in pc.entries and (48, "B") in pc.entries            # the leaves stay
    assert pc.bytes <= 400 and len(pc.entries) == 4
    assert (16, "A") not in pc.entries and (32, "A") not in pc.entries    # the oldest ancestors went first (a leaf was never the victim while an ancestor was left)


def test_chain_falls_back_to_lru_without_ancestors(monkeypatch):
    monkeypatch.setenv("KYOJIN_TEST_PC_EVICT", "chain")
    pc = PrefixCache(FakeBackend(), 16, 200, evict_env=("KYOJIN_TEST_PC_EVICT", "lru"))
    for i in range(3):
        pc.store((16, f"x{i}"), 100)
    assert list(pc.entries) == [(16, "x1"), (16, "x2")]


def test_counters_are_released(monkeypatch):
    pc = fill([("A", 16), ("A", 32), ("A", 48), ("A", 64), ("A", 80)], monkeypatch, "chain")
    assert all(k in pc.entries for k in pc.nchild)                        # no counter outlives its entry
    assert sum(pc.nchild.values()) <= len(pc.parent)
