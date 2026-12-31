"""A pack whose draft head only the session GraphSpec follows (no batched verify: here the CPU toy trunk with a real PackMTPHead head, where batched spec is
off) runs a lone request on the lane: the lane feeds the session's own head (_own_head), engine/lone.resume_session resumes the fused round from it. The tokens are
the plain greedy ones, the head drafts (accepted > 0), a prefix hit continues the head (drafter reuse), and company joining mid-decode / mid-prompt
leaves the lane for the batch with both replies exact."""
import os
import sys
import threading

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


def _engine(head=True, slots=1):
    W = _weights()
    g = with_taps(build(QCFG, None)) if head else build(QCFG, None)
    pool = SessionPool(g, TorchRef(), W, new_state, max_ctx=512, max_sessions=slots + 2, chunk=16)
    if head:
        pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ("hn",))
    return BatchGraphEngine(pool, slots=slots, ctx=512, log=lambda *a: None)


def _ask(eng, ids, n=24):
    h = eng.submit(ids, max_new=n)
    toks = []
    while True:
        ev = h.events.get(timeout=120)
        if ev[0] != "tok":
            break
        toks.append(ev[1])
    assert ev[1] == "length", ev
    return toks, ev[2]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)


IDS = torch.randint(1, V, (300,), generator=torch.Generator().manual_seed(21)).tolist()


def _plain(ids, n=24):
    """the reference: the same trunk and head weights, speculation off (KYOJIN_SPEC=0): plain greedy decode"""
    os.environ["KYOJIN_SPEC"] = "0"
    eng = _engine()
    eng.start()
    try:
        return _ask(eng, ids, n)[0]
    finally:
        eng.stop()
        os.environ.pop("KYOJIN_SPEC", None)


def test_lone_lane_feeds_the_session_head_and_gives_the_plain_tokens():
    eng = _engine()
    eng.start()
    try:
        toks, info = _ask(eng, IDS)
        assert info.get("draft_n_accepted", 0) > 0, info                 # the head drafted on the lane
        assert eng.stats.get("lone_gs_runs", 0) >= 1 and eng.stats["handoff"] == 0
    finally:
        eng.stop()
    assert toks == _plain(IDS)


def test_prefix_hit_continues_the_head():
    eng = _engine()
    eng.start()
    try:
        _ask(eng, IDS)
        ids2 = IDS + [5, 6, 7]
        toks, info = _ask(eng, ids2)
        assert info["cached_tokens"] >= 290, info                        # the kept conversation is reused
        assert info.get("draft_n_accepted", 0) > 0, info                 # and the head follows from it (reuse_prefix), not a cold read
    finally:
        eng.stop()
    assert toks == _plain(IDS + [5, 6, 7])


@pytest.mark.parametrize("n_first", [40, 3])
def test_company_mid_request_leaves_the_lane_for_the_batch(monkeypatch, n_first):
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    eng = _engine(slots=2)
    ids_b = [(t * 7 + 3) % (V - 1) + 1 for t in IDS[:120]]
    got = {}
    first_tok = threading.Event()
    eng.start()
    try:
        def a():
            h = eng.submit(IDS, max_new=n_first + 24)
            toks = []
            while True:
                ev = h.events.get(timeout=120)
                if ev[0] != "tok":
                    break
                toks.append(ev[1])
                if len(toks) == 2:
                    first_tok.set()
            got["a"] = toks
        ta = threading.Thread(target=a); ta.start()
        assert first_tok.wait(60)
        got["b"] = _ask(eng, ids_b, 20)[0]
        ta.join(60)
    finally:
        eng.stop()
    assert got["a"] == _plain(IDS, n_first + 24) and got["b"] == _plain(ids_b, 20)
