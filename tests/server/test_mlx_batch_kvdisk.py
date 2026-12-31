"""Batch lanes checkpoint to the disk KV tier, tap drafters included (fake stepper / tap drafter / verify, no model): two concurrent lanes that end
with `stop` write one file each (a tap drafter used to write none: the pending checkpoint was engine-level and tap drafters skipped it); a
restarted engine over the same directory gets kv_disk_hit for the same prompts."""
import time

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from kyojin_core.engine import kv_disk as K  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402
from tests.server.test_mlx_batch_4u import drain, ref  # noqa: E402
from tests.server.test_mlx_batch_spec import SpecLane, pick, specs  # noqa: E402,F401  (the fake tap-drafter fixture)

BLOCK = 16


@pytest.fixture
def disk(tmp_path, monkeypatch, specs):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO", "KYOJIN_KV_BITS", "KYOJIN_CED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path))
    monkeypatch.setenv("KYOJIN_KV_DISK_FLOOR_GIB", "0")      # a few KiB of toy checkpoints: a nearly full volume must not refuse them
    monkeypatch.setenv("KYOJIN_KV_DISK_BLOCK", str(BLOCK))
    monkeypatch.setattr(K, "PAGE", 256)
    mx = pytest.importorskip("mlx.core")
    # the fake lane's snapshot is (history, n): dump / restore it as arrays (the real mlx_dump walks Stepper state objects)
    monkeypatch.setattr(K, "mlx_dump", lambda snap, tail=None: ({"h": mx.array(np.array(snap[0], dtype=np.int32)), "n": int(snap[1])}, tail))
    monkeypatch.setattr(K, "mlx_restore", lambda tree: ([int(v) for v in np.array(tree["h"])], int(tree["n"])))
    monkeypatch.setattr(K, "mlx_template", lambda empty: {"h": mx.zeros((1,), dtype=mx.int32), "n": 0})
    return tmp_path


USERS = [[5 + (i * 37 + 11 * k) % 80 for i in range(100)] for k in (1, 2)]      # two DIFFERENT prompts (a shared prefix is one file: the tier dedups)


def test_two_batch_lanes_checkpoint_and_restart_hits(disk, specs):
    eng, st = specs()
    eng.open_disk(None, "toy")
    users = USERS
    st.gate = gate = Gate()
    hs = [eng.submit(users[0], max_new=12, stop_ids=[ref(users[0], 12)[4]])]
    gate.reached()
    hs.append(eng.submit(users[1], max_new=12, stop_ids=[ref(users[1], 12)[4]]))
    gate.set()
    res = [drain(h) for h in hs]
    assert [r[1] for r in res] == ["stop", "stop"] and all(r[2].get("spec") == "batch" for r in res), [r[2] for r in res]
    deadline = time.time() + 60
    while eng.status()["kv_disk_written"] < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert eng.status()["kv_disk_written"] == 2
    eng.stop()                                                      # closes the tier: files flushed
    eng2, st2 = specs()                                             # the restart: new engine, same directory
    eng2.open_disk(None, "toy")
    st2.gate = gate2 = Gate()                            # concurrent again: the fake stepper has no solo (rows=) path
    hs2 = [eng2.submit(users[0], max_new=6)]
    gate2.reached()
    hs2.append(eng2.submit(users[1], max_new=6))
    gate2.set()
    res2 = [drain(h) for h in hs2]
    assert [r[0] for r in res2] == [ref(u, 6) for u in users], [r[1:] for r in res2]
    assert eng2.status()["kv_disk_hit"] >= 2 and min(r[2]["cached_tokens"] for r in res2) > 0


def _two(eng, st, a, b, **kw):
    """two concurrent lanes (the fake stepper has no solo path): results of a and b"""
    st.gate = gate = Gate()
    hs = [eng.submit(a, **kw)]
    gate.reached()
    hs.append(eng.submit(b, **kw))
    gate.set()
    return [drain(h) for h in hs]


def test_prompt_end_is_checkpointed_and_restores_all_but_one_row(disk, specs):
    """N = 3*block + 5 (off the grid): a restarted engine restores N-1 rows of the same prompt (1 row left) and of a continuation (+30 tokens)"""
    n = 3 * BLOCK + 5
    p, q = USERS[0][:n], USERS[1][:n]
    cont = p + [7 + (i * 13) % 60 for i in range(30)]
    eng, st = specs()
    eng.open_disk(None, "toy")
    _two(eng, st, p, q, max_new=8, stop_ids=[ref(p, 8)[3], ref(q, 8)[3]])
    deadline = time.time() + 60
    while eng.disk.peek(p) != n - 1 and time.time() < deadline:
        time.sleep(0.05)
    eng.stop()
    eng2, st2 = specs()
    eng2.open_disk(None, "toy")
    assert eng2.disk.peek(p) == n - 1 and eng2.disk.peek(cont) == n - 1      # not 3*block: the end of the prompt, one row before it
    r = _two(eng2, st2, p, cont, max_new=6)
    assert [x[0] for x in r] == [ref(p, 6), ref(cont, 6)], [x[1:] for x in r]
    assert r[0][2]["cached_tokens"] == n - 1 and r[1][2]["cached_tokens"] >= n - 1      # the continuation may also ride the first lane's live rows
    assert eng2.status()["kv_disk_hit"] >= 1
