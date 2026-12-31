"""engine/host_rows.hash_engram: a step asks every site's missing rows of the drive before anything waits (table.begin), so the drive serves them together;
a table that cannot (begin False, or none) is read ahead as before, and so is a prompt chunk."""
from types import SimpleNamespace

import numpy as np

from kyojin_core.engine.host_rows import HostRows

HP = dict(ngram=2, heads=2, mult=[3, 5], primes=[101, 103], offs=[0, 101], token_map=np.arange(50), pad_id=0)


class _Table:
    def __init__(self, log, name, can=None):
        self.log, self.name = log, name
        if can is not None:
            self.begin = lambda ids: self.log.append((name, "begin")) or can

    def prefetch(self, ids):
        self.log.append((self.name, "prefetch"))


def _host(tables):
    h = HostRows.__new__(HostRows)
    h.nodes = {"engram": [SimpleNamespace(state=n, weights={"table": n}, params=HP) for n in tables]}
    h.ex = SimpleNamespace(state={n: {} for n in tables}, w=tables.__getitem__)
    return h


def test_a_step_begins_and_falls_back_to_read_ahead():
    log = []
    tables = {"a": _Table(log, "a", True), "b": _Table(log, "b", False), "c": _Table(log, "c")}
    out = _host(tables).hash_engram([1, 2, 3], step=True)
    assert log == [("a", "begin"), ("b", "begin"), ("b", "prefetch"), ("c", "prefetch")]
    assert [w[2] for w in out] == [tables["a"], tables["b"], tables["c"]] and out[0][3].shape == (3, 2)


def test_a_prompt_chunk_is_read_ahead():
    log = []
    _host({"a": _Table(log, "a", True)}).hash_engram(list(range(20)))
    assert log == [("a", "prefetch")]
