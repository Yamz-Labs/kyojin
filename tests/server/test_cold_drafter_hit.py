"""A prefix hit whose slot has no kept or cloned drafter context (BatchGraphEngine._init_slot_dr): a head with a position-indexed context
(DraftDiskState.cold_start) is armed empty and reads the suffix the lane prefills, so the batch keeps drafting. A head with a KV of its own
still needs the context. On CPU: the toy trunk of test_solo_refused_hit, a tiny block drafter pack, the real admission method and lane feed."""
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from kyojin_core.spec import batch_spec  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from tests.server.test_solo_refused_hit import IDS, _engine  # noqa: E402
from tests.spec.test_batched_drafter import _taps  # noqa: E402
from tests.spec.test_torch_block_drafter import _head  # noqa: E402

CACHED = 40
PROMPT = [t % 50 for t in IDS[:64]]


def _slot(monkeypatch, mk, ids=PROMPT):
    eng = _engine(slots=2)
    sid = eng.pool.open()
    eng.pool.spec_head = (mk, ("hn",))
    monkeypatch.setattr(eng, "_head_only", lambda: False)
    monkeypatch.setattr(eng.pool, "_batch_spec_ok", lambda: True)
    monkeypatch.setattr(batch_spec, "spec_fits_delta", lambda *a, **k: True)
    s = types.SimpleNamespace(ids=list(ids), max_new=8, n_gen=0, out=[])
    sl = types.SimpleNamespace(sid=sid, s=s, pick=None, dr=None, hb=0)
    monkeypatch.setattr(eng, "_feed", lambda _s: list(_s.ids))
    return eng, sl


def test_hit_without_a_kept_context_arms_the_drafter_and_it_reads_the_suffix(monkeypatch, tmp_path):
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    eng._init_slot_dr(sl, CACHED)
    dr = sl.dr
    assert dr is not None and eng.pool.sess[sl.sid]["dr"] is dr
    assert eng.stats["pc_hit_cold_drafter"] == 1 and eng.stats["batch_spec_no_drafter"] == 0
    taps = _taps(len(PROMPT) - CACHED, 1)
    eng._dr_read(sl, taps[:-3], CACHED, last=False)                        # the lane's prefill of the suffix, in two slices
    eng._dr_read(sl, taps[-3:], len(PROMPT) - 3, last=True)
    dr.push([5])
    assert dr.pending() == len(PROMPT)                                     # in step: the next round drafts
    ref = head.new_state()
    head.observe(ref, taps, CACHED)                                        # exactly the suffix, at its own positions
    assert head.draft(dr.state, 5, len(PROMPT), 5) == head.draft(ref, 5, len(PROMPT), 5)


def test_hit_is_kept_for_a_cold_start_head(monkeypatch, tmp_path):
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    eng.pool.sess[sl.sid]["dr"] = ContextDrafter(head)                     # nothing observed: it cannot continue
    monkeypatch.setattr(eng, "_batch_spec_ready", lambda: True)
    monkeypatch.setattr(eng, "_cold_room", lambda: True)                   # not the card's free memory: what else holds it is not this test
    assert eng._hit_drafter_ok((sl.sid, CACHED), sl.s, None)


def test_hit_without_a_kept_context_stays_plain_for_a_head_with_its_own_kv(monkeypatch):
    eng, sl = _slot(monkeypatch, lambda: types.SimpleNamespace(slot_head=True, cold_start=False, depth=3))
    eng._init_slot_dr(sl, CACHED)
    assert sl.dr is None and eng.stats["batch_spec_no_drafter"] == 1


def test_hit_stays_plain_without_free_device_memory_for_the_batched_rounds(monkeypatch, tmp_path):
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    monkeypatch.setattr(eng, "_drafter_room", lambda **kw: False)             # the check a fresh read gets too
    eng._init_slot_dr(sl, CACHED)
    assert sl.dr is None and eng.stats["batch_spec_no_drafter"] == 1


def test_a_long_hit_is_only_read_again_when_the_measured_rates_say_it_pays(monkeypatch, tmp_path):
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    monkeypatch.setattr(eng, "_cold_room", lambda: False)
    eng.pool.sess[sl.sid]["dr"] = ContextDrafter(head)
    monkeypatch.setattr(eng, "_batch_spec_ready", lambda: True)
    long = 8 * eng.REREAD_ROWS                                             # a long shared document, a short answer
    sl.s.max_new = 200
    assert eng._hit_drafter_ok((sl.sid, long), sl.s, None)                  # no rates measured: the rows are kept
    eng.rates.update(prefill=1800.0, spec=90.0, plain=40.0)
    assert eng._hit_drafter_ok((sl.sid, long), sl.s, None)
    sl.s.max_new = 8000                                                    # an answer long enough to pay the read back
    assert not eng._hit_drafter_ok((sl.sid, long), sl.s, None)


def test_a_batch_keeps_a_short_hit_on_a_tight_card_for_a_cold_start_head(monkeypatch, tmp_path):
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    monkeypatch.setattr(eng, "_cold_room", lambda: False)
    monkeypatch.setattr(eng, "_batch_spec_ready", lambda: True)
    monkeypatch.setattr(eng._bs_gates["adapt"], "pays", lambda n: True)    # drafts pay at this width
    eng.act[sl.sid + 1] = types.SimpleNamespace(dr=ContextDrafter(head), pick=None)   # a live lane; the hit's own session holds no drafter
    assert eng._hit_drafter_ok((sl.sid, CACHED), sl.s, None)


def test_a_taken_hit_arms_cold_on_a_tight_card_and_the_hit_check_still_prefers_a_re_read(monkeypatch, tmp_path):
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    monkeypatch.setattr(eng, "_cold_room", lambda: False)                  # under a quarter of the device free
    eng.pool.sess[sl.sid]["dr"] = ContextDrafter(head)
    monkeypatch.setattr(eng, "_batch_spec_ready", lambda: True)
    assert not eng._hit_drafter_ok((sl.sid, CACHED), sl.s, None)           # the prompt is read again from 0
    eng._init_slot_dr(sl, CACHED)                                          # a hit already taken: a drafter, not a plain batch
    assert sl.dr is not None and eng.stats["pc_hit_cold_drafter"] == 1


def test_a_short_hit_beside_a_live_lane_is_read_again_until_a_probe_refuses_the_width(monkeypatch, tmp_path):
    """lanes sharing a system prompt: keeping the hit would leave them without drafters, and a width without drafters is never probed"""
    head = _head(tmp_path, "dflash")
    eng, sl = _slot(monkeypatch, lambda: ContextDrafter(head))
    monkeypatch.setattr(eng, "_batch_spec_ready", lambda: True)
    eng.act[sl.sid + 1] = types.SimpleNamespace(dr=None, pick=None)                   # a live lane, no width judged; this session holds no drafter
    assert not eng._hit_drafter_ok((sl.sid, CACHED), sl.s, None)
    assert eng._hit_drafter_ok((sl.sid, 8 * eng.REREAD_ROWS), sl.s, None)   # a long hit is worth more than a probe
    eng._bs_gates["adapt"].ad[2] = {"win": False, "t_plain": 0.02}         # judged: drafts lose at this width
    assert eng._hit_drafter_ok((sl.sid, CACHED), sl.s, None)


def test_a_wider_loss_refuses_the_narrower_width_and_not_the_reverse():
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate()
    assert not g.refused(2)
    g.ad[4] = {"win": False}
    assert g.refused(2) and g.refused(4) and not g.refused(5)
    g.ad[4] = {"win": None}                                                 # a probe going on is not a verdict
    assert not g.refused(4)
