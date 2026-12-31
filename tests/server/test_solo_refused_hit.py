"""A lone request whose prefix hit no drafter can continue from (BatchGraphEngine._admit_one): the hit is read again from 0 anyway, so it must take
the speculative single-session path. ernie rocm-apu sweep (dspark block head, --slots 1, growing-prefix bench): those requests went to a batch
slot instead, where a head drafter without a batched interface decodes plain ('batched spec: a slot has no drafter'): decode reps alternated
29-31 tok/s (spec) and 18-19 tok/s (plain), a 28 % spread on one cell. On CPU: the qwen3_5 toy trunk with a real PackMTPHead head; the probes that
decide the path (best kept hit, head reuse, re-read, drafter on the hit) are stubbed, the admission decision is the real one."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter, with_taps
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402
from tests.graph.test_prefix_snapshot import QCFG, V  # noqa: E402
from tests.server.test_kv_disk_spec import HCFG, _weights  # noqa: E402


def _engine(slots=1):
    W = _weights()
    pool = SessionPool(with_taps(build(QCFG, None)), TorchRef(), W, new_state, max_ctx=512, max_sessions=3, chunk=16)
    pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ("hn",))
    return BatchGraphEngine(pool, slots=slots, ctx=512, log=lambda *a: None)


def _admit(eng, monkeypatch, hit_sid, ids, drafter_ok=False, can_spec=False):
    """admit one request with a forced prefix hit (hit_sid, 200); returns the path taken and the cached count it was given"""
    seen = {}
    monkeypatch.setattr(eng, "prefix_starts", lambda *a, **k: iter([("take", lambda: (hit_sid, 200))]))
    monkeypatch.setattr(eng.pool, "can_spec_prefix", lambda *a, **k: can_spec)
    monkeypatch.setattr(eng, "_reread", lambda *a, **k: False)
    monkeypatch.setattr(eng, "_hit_drafter_ok", lambda *a, **k: drafter_ok)
    monkeypatch.setattr(eng, "_init_slot_dr", lambda sl, cached=0: seen.update(path="batch", cached=cached))
    monkeypatch.setattr(eng, "_mark", lambda *a, **k: None)
    monkeypatch.setattr(eng, "_clone_or_close", lambda *a, **k: 0)
    closed = []
    real_close = eng.pool.close
    monkeypatch.setattr(eng.pool, "close", lambda sid: (closed.append(sid), real_close(sid)))
    eng.submit(ids, max_new=8)
    with eng.cv:
        s = eng._next_request()
    eng._admit_one(s, alone=False)
    return seen, closed


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_PC_SOLO", "KYOJIN_PC_PARK", "KYOJIN_HIT_DRAFTER_FIX", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)


IDS = torch.randint(1, V, (300,), generator=torch.Generator().manual_seed(21)).tolist()


def test_lone_refused_hit_on_the_single_session_is_read_again_in_place(monkeypatch):
    eng = _engine()
    sid0 = eng.sid
    seen, closed = _admit(eng, monkeypatch, eng.sid, IDS)
    assert seen == {"path": "batch", "cached": 0}, seen                 # read from 0 on the lane (its drafter is armed for the whole prompt)
    assert eng.sid == sid0 and closed == []                            # the single session is not reopened (its graphs survive)
    assert eng.stats["pc_hit_no_drafter"] == 1


def test_lone_refused_hit_on_another_session_frees_it_and_reads_again(monkeypatch):
    eng = _engine()
    other = eng.pool.open()
    seen, closed = _admit(eng, monkeypatch, other, IDS)
    assert seen == {"path": "batch", "cached": 0}, seen
    assert other not in eng.pool.sess


def test_lone_hit_the_drafter_continues_keeps_its_prefix(monkeypatch):
    eng = _engine()
    seen, _ = _admit(eng, monkeypatch, eng.sid, IDS, drafter_ok=True, can_spec=True)
    assert seen == {"path": "batch", "cached": 200}, seen              # the lane continues from the hit
    assert eng.stats.get("pc_hit_no_drafter", 0) == 0


def test_lone_hit_a_drafter_can_continue_in_a_slot_stays_a_prefix_hit(monkeypatch):
    eng = _engine()
    other = eng.pool.open()
    seen, closed = _admit(eng, monkeypatch, other, IDS, drafter_ok=True)
    assert seen == {"path": "batch", "cached": 200}, seen              # a usable hit on another session reads only the rest
    assert eng.stats.get("pc_hit_no_drafter", 0) == 0


def test_a_wave_forks_a_running_session_that_holds_the_shared_point_as_a_lead_mark_only():
    """a fork of a kept session holds the shared document only as a lead mark: with the kept sessions gone, the next user of the wave read it all
    again (8 users on one long document: one full re-read)"""
    from kyojin_core.spec import state_iface as SI
    eng = _engine(slots=2)
    assert eng._pc_needs_snapshot()                                    # a hybrid state: it cannot be cut anywhere
    sid = eng.pool.open()
    eng.pool.prefill(sid, IDS[:280])
    SI.mark_prefix(eng.pool.sess[sid], IDS[:280], lead=True)
    assert not eng.pool.sess[sid].get("psnap")
    eng.act[sid] = None                                                # it is decoding
    hit = eng._clone_from_active(IDS[:280] + IDS[:10])
    assert hit is not None and hit[1] == 280, hit
    assert eng.pool.sess[hit[0]]["pos"] == 280
