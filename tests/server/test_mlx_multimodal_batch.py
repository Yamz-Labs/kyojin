"""MLX batching of chats that hold images (server/mlx_batch.py): a request is a text lane from the row after its last image on: batched
speculation, snapshots, cross-lane prefill, and the rope delta of its images on the executor. Fake stepper / drafter / verify on the real
MlxEngine; no model, no GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.engine import lane_ops as LO  # noqa: E402
from kyojin_core.engine import stepper_ops  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.vision import mrope as M  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402
from tests.server.test_mlx_batch_4u import BASE, USERS, drain, fake_batch_prefill, fake_batch_step, four_users, ref  # noqa: E402
from tests.server.test_mlx_batch_spec import SpecLane, fake_batch_verify, specs  # noqa: E402,F401  (the fixture)

IMG = 1                                  # the image token: no prompt and no reply of the fake model (3..96) holds it
KEY = (96, 95)                           # the virtual ids of two different images (prefix keys)
DELTA = -4                               # positions - row index after one (t=1, h=4, w=8) image of 8 rows at merge 2


class Tower:
    """the request side of a vision tower with mrope ids"""

    def positions(self, ids, spans):
        return M.rope_index(len(ids), [(sp.start, (1, 4, 8)) for sp in spans], 2)


def chat(parts, mrope=False):
    """parts: token lists, and an int = the 8 rows of image number n -> (prefix-key ids, submit kwargs, the ids the model reads)"""
    ids, real, spans = [], [], []
    for p in parts:
        if isinstance(p, int):
            spans.append(SimpleNamespace(start=len(ids), end=len(ids) + 8, vision=Tower() if mrope else None))
            ids += [KEY[p]] * 8
            real += [IMG] * 8
        else:
            ids += list(p)
            real += list(p)
    return ids, dict(vl=spans, real_ids=real), real


@pytest.fixture
def seen(monkeypatch, specs):  # noqa: F811
    """every batched forward: (kind, holds an image, rope_delta, image context still on the executor)"""
    log = []

    def note(kind, lanes):
        log.extend((kind, IMG in ln.hist, getattr(ln.ex, "rope_delta", 0), getattr(ln.ex, "vision", None) is not None) for ln in lanes)

    def step(lanes, toks, prof=None):
        note("step", lanes)
        return fake_batch_step(lanes, toks)

    def verify(lanes, rows, prof=None):
        note("verify", lanes)
        return fake_batch_verify(lanes, rows)

    def prefill(lanes, parts, head="none"):
        note("packed", lanes)
        assert not any(IMG in p for p in parts), "image rows went through a cross-lane pass"
        return fake_batch_prefill(lanes, parts, head)
    monkeypatch.setattr(BD, "batch_step", step)
    monkeypatch.setattr(BD, "batch_verify", verify)
    monkeypatch.setattr(BD, "batch_prefill", prefill, raising=False)
    return log


class Always:
    """the break-even gate times its rounds: here every round that can draft does"""
    lengths: dict = {}
    plain_left = lambda self, n: 0
    depth = lambda self, n, d: d
    decide = replay_pays = lambda self, *a: True
    skip = lambda self, *a: False
    lanes = took = plain = replayed = lambda self, *a, **k: None

    def __getattr__(self, name):
        return lambda *a, **k: None


def serve(eng, st, chats, n=12):
    eng._batch_gates = {"be": Always()}
    res = four_users(eng, st, users=[c[0] for c in chats], n_new=n) if not any(c[1] for c in chats) else None
    if res is not None:
        return res
    gate = Gate()
    st.gate = gate
    eng._reset()
    hs = [eng.submit(chats[0][0], max_new=n, **chats[0][1])]
    gate.reached()
    hs += [eng.submit(c[0], max_new=n, **c[1]) for c in chats[1:]]
    gate.set()
    return [drain(h) for h in hs]


def check(res, chats, n=12):
    for (toks, reason, stats), c in zip(res, chats):
        assert reason == "length" and toks == ref(c[2], n), (reason, stats)
        assert stats.get("spec") == "batch" and stats["spec_accepted"] > 0, stats


@pytest.mark.parametrize("mrope", [False, True])
def test_image_chats_speculate_batched_and_so_do_their_text_turns(specs, seen, mrope):  # noqa: F811
    eng, st = specs()
    eng.vision_ok = True
    chats = [chat([BASE[:40], 0, BASE[40:70]], mrope), chat([USERS[0]]), chat([BASE[:40], 1, BASE[40:66]], mrope), chat([USERS[1]])]
    chats = [(c[0], c[1] if c[1]["vl"] else {}, c[2]) for c in chats]
    res = serve(eng, st, chats)
    check(res, chats)
    assert eng.stats["batch_spec_no_taps"] == 0 and eng.stats["batch_spec_dropped"] == 0

    # the next turn of each chat: the images are in the cached prefix, the whole suffix is text
    turn2 = []
    for c, (toks, _, _) in zip(chats, res):
        more = toks + [94, 95 - len(turn2)]
        turn2.append((c[0] + more, dict(c[1], real_ids=c[2] + more) if c[1] else {}, c[2] + more))
    del seen[:]
    res2 = serve(eng, st, turn2)
    check(res2, turn2)
    for (_, _, stats), c in zip(res2, turn2):
        assert stats["cached_tokens"] > 48, stats                               # past the image rows
    assert seen and not any(vision for *_, vision in seen)                      # not one image context left on a batched forward
    want = DELTA if mrope else 0
    assert {d for _, image, d, _ in seen if image} == {want}
    assert {d for _, image, d, _ in seen if not image} <= {0}                   # nothing of an image chat leaks to a text one


@pytest.mark.parametrize("mrope", [False, True])
def test_a_new_image_in_a_later_turn_is_read_then_speculates(specs, seen, monkeypatch, mrope):  # noqa: F811
    eng, st = specs()
    eng.vision_ok = True
    first = chat([BASE[:40], 0, BASE[40:70]], mrope)
    res = serve(eng, st, [first, (USERS[1], {}, USERS[1])], n=6)          # two at once: the fake stepper has no lone verify
    toks = res[0][0]
    assert toks == ref(first[2], 6)

    contexts = []
    real_prefill = SpecLane.prefill

    def prefill(self, ids):
        run = getattr(self.ex, "vision", None)
        contexts.append((IMG in ids, run is not None))
        return real_prefill(self, ids)
    monkeypatch.setattr(SpecLane, "prefill", prefill)
    second = chat([BASE[:40], 0, BASE[40:70] + toks, 1, [11, 12, 13]], mrope)
    chats = [second, (USERS[0], {}, USERS[0])]
    del seen[:]
    res = serve(eng, st, chats)
    check(res, chats)
    assert any(image for image, _ in contexts) and all(run for image, run in contexts if image), contexts
    # two images: the delta of the whole prompt, on every decode row of that lane
    want = {2 * DELTA} if mrope else {0}
    assert {d for kind, image, d, _ in seen if image and kind != "packed"} == want
    assert not any(vision for kind, *_, vision in seen if kind != "packed")


def test_promoted_image_lane_keeps_its_delta_and_the_next_text_request_gets_none(specs, seen):  # noqa: F811
    eng, st = specs()
    eng.vision_ok = True
    img = chat([BASE[:40], 0, BASE[40:70]], True)
    chats = [img, (USERS[0], {}, USERS[0])]
    res = serve(eng, st, chats)                                                 # lone first, promoted when the second is queued
    check(res, chats)
    assert eng.stats["batch_promoted"] == 1
    assert {d for _, image, d, _ in seen if image} == {DELTA}
    assert eng.st.ex.rope_delta == 0 and eng.st.ex.vision is None               # the live state the lone lane read the image in


def _request(mrope=True):
    ids, extra, real = chat([BASE[:4], 0, BASE[4:8]], mrope)
    rope = M.PromptRope(Tower().positions(ids, extra["vl"])[0]) if mrope else None
    return SimpleNamespace(ids=ids, rids=real, vl=extra["vl"], rope=rope)


def test_image_context_only_while_image_rows_are_left():
    s, ex = _request(), SimpleNamespace()
    assert LO.image_end(s) == 12
    for cached, want in ((0, True), (7, True), (11, True), (12, False), (15, False)):
        LO.set_lane_vision(ex, s, cached)
        assert (ex.vision is not None) == want and ex.rope_delta == DELTA
        if want:
            assert ex.vision.at == cached and ex.vision.delta == DELTA
    LO.clear_vision(ex)
    assert ex.vision is None and ex.rope_delta == 0
    text = SimpleNamespace(ids=[1, 2], vl=None, rope=None)
    LO.set_lane_vision(ex, text, 0)
    assert ex.vision is None and ex.rope_delta == 0 and not LO.images_ahead(text, 0)
    assert LO.model_ids(s, s.ids + [7, 8]) == s.rids + [7, 8] and LO.model_ids(s, s.ids[:6]) == s.rids[:6]


def test_compiled_step_ropes_text_rows_at_the_request_delta():
    st = SimpleNamespace(ex=SimpleNamespace(vision=None, rope_delta=DELTA), o=SimpleNamespace(broadcast=np.broadcast_to))
    rows = stepper_ops.Stepper._rope_rows(st, np.arange(20, 22))
    assert rows.tolist() == [[16, 17]] * 3


def test_cross_lane_and_mixed_passes_wait_only_for_unread_image_rows(monkeypatch):
    s = _request()
    wave = object.__new__(MB.Wave)
    wave.BD = SimpleNamespace(batch_prefill=None)
    wave.lone = False
    monkeypatch.setattr(wave, "_mix_flag", lambda: 8, raising=False)
    lane = lambda pos: SimpleNamespace(s=s, pos=pos, off=pos, st=SimpleNamespace(aux=()))
    assert not wave._mix_ok([lane(0)], [])
    assert not wave._mix_ok([lane(11)], [])
    assert wave._mix_ok([lane(12)], [lane(16)])
