"""Image prompts on the multi-slot graph serve path (BatchGraphEngine + SessionPool.step_mixed), CPU: toy tower (kyojin_mrope) + a 1-layer graph
whose output depends on rope_pos and token order (tests/vision/test_mrope.RopeTiny). Every greedy token == a reference full run on the HF mrope
ids with the tower rows overlaid by hand.
- pool: an image prompt read in slices next to a text session: text rows before the image batched, the image slice on the eager per-session
  prefill (vision hook), text rows after it batched with their mrope ids, then one batched decode step with one delta per session;
- engine: an image and a text request served together from the first tick, then a text request on the kept image session (delta back to 0)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backend import BackendHooks
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.vision import mrope as M  # noqa: E402
from tests.vision.test_mrope import TID, W, RopeTiny, rope_graph  # noqa: E402


class CpuTiny(RopeTiny, BackendHooks):
    dev = "cpu"


def tower(tmp_path):
    from kyojin_core import vision as V
    cfg = {"image_token_id": TID, "vision_config": {"model_type": "kyojin_toy", "out_hidden_size": 16, "patch_size": 2, "spatial_merge_size": 2,
                                                    "temporal_patch_size": 2, "kyojin_mrope": True}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return V.load(str(tmp_path), "cpu", log=lambda *a: None)


def image_request(v, tail=(), seed=4):
    rng = np.random.default_rng(seed)
    plans = [v.plan(rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)), v.plan(rng.integers(0, 256, (12, 8, 3), dtype=np.uint8))]
    ids, spans = v.expand([5, 9, 2, 6, TID, 11, TID, 12, 7, *tail], plans)
    return ids, spans, v.real_ids(ids)


def reference(w, v, real, spans, n):
    """greedy continuation from full runs (HF mrope ids, overlay by hand); spans=() -> a text prompt on 1-D ids"""
    pos3, delta = M.rope_index(len(real), spans, 2) if spans else (np.broadcast_to(np.arange(len(real)), (3, len(real))), 0)
    seq, p3, out = list(real), np.array(pos3), []
    for _ in range(n):
        ex = Executor(rope_graph(), RopeTiny(), w.get, lambda slot, spec: {})
        emb = w["emb"][torch.tensor(seq)].clone()
        for s in spans:
            emb[s.start:s.end] = torch.from_numpy(np.array(v.rows(s.plan)))
        ex.patch = {"embed": lambda o, emb=emb: emb}
        ex.state = {"kv": {}}
        t = int(ex.run(tokens=torch.tensor(seq), pos=torch.arange(len(seq)), rope_pos=torch.as_tensor(p3), head_rows="all")["logits"][-1].argmax())
        out.append(t)
        seq.append(t)
        p3 = np.concatenate([p3, np.full((3, 1), len(seq) - 1 + delta)], 1)
    return out


def pool(w, sessions):
    return SessionPool(rope_graph(), CpuTiny(), w.get, lambda slot, spec: {}, max_ctx=256, max_sessions=sessions)


def greedy():
    from kyojin_core.server.api import Sampling
    return Sampling(temperature=0.0)


def collect(h):
    from tests.engine.fakes import collect as c
    return c(h)[0]


def test_pool_image_prompt_in_slices_next_to_a_text_session(tmp_path):
    from kyojin_core.engine.request import mrope_of
    from kyojin_core.vision.graph_hook import VisionRun
    v, w = tower(tmp_path), W()
    ids, spans, real = image_request(v, tail=(3, 4, 5, 6, 8, 9))
    text = [4, 2, 6, 1, 3, 3, 7, 8, 2, 1, 1, 5]
    p = pool(w, 2)
    a, b = p.open(), p.open()
    ex = p.sess[a]["ex"]
    ex.vision = VisionRun(spans, mrope_of(ids, spans), start=0, end=len(ids))
    ex.rope_delta = ex.vision.delta
    assert ex.rope_delta != 0
    s0, s1 = spans[0].start, spans[-1].end
    steps = [([(a, real[:s0], False), (b, text[:4], False)]),                   # text rows before the image: batched, mrope ids (delta 0 there)
             ([(a, real[s0:s1], False), (b, text[4:8], False)]),                # the image rows: eager per-session prefill, b batched alone
             ([(a, real[s1:s1 + 3], False), (b, text[8:10], False)]),           # text rows after the image, not the prompt end: batched with their ids
             ([(a, real[s1 + 3:], True), (b, text[10:], True)])]                # the prompt ends
    for items in steps:
        lg = p.step_mixed(items)
    assert ex.vision.done
    ra, rb = reference(w, v, real, spans, 3), reference(w, v, text, (), 3)
    ta, tb = int(lg[a].argmax()), int(lg[b].argmax())
    assert [ta, tb] == [ra[0], rb[0]]
    lg = p.decode_batch({a: ta, b: tb})                                         # decode rows: pos + one delta per session
    ta, tb = int(lg[a].argmax()), int(lg[b].argmax())
    assert [ta, tb] == [ra[1], rb[1]]
    lg = p.step_mixed([(a, [ta], True), (b, [tb], True)])                      # a mixed step of decode rows only
    assert [int(lg[a].argmax()), int(lg[b].argmax())] == [ra[2], rb[2]]


def test_batch_engine_image_and_text_together_then_text(tmp_path, monkeypatch):
    from kyojin_core.server.batch_engine import BatchGraphEngine
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 1)                          # both requests in the batch from the first tick
    v, w = tower(tmp_path), W()
    ids, spans, real = image_request(v)
    text = [4, 2, 6, 1, 3, 3, 7, 8, 2]
    e = BatchGraphEngine(pool(w, 3), ctx=256, slots=2, log=lambda *a: None)
    e.vision_ok = True                                                          # __main__: vision.wire loaded the tower
    seen = []
    db = e.pool.decode_batch
    e.pool.decode_batch = lambda nxt: (seen.append(len(nxt)), db(nxt))[1]
    hi = e.submit(ids, max_new=5, vl=spans, real_ids=real, sampling=greedy())
    ht = e.submit(text, max_new=5, sampling=greedy())
    e.start()
    try:
        gi, gt = collect(hi), collect(ht)
        assert gi == reference(w, v, real, spans, 5)
        assert gt == reference(w, v, text, (), 5)
        assert 2 in seen                                                        # both sessions decoded in one batched step
        assert all(getattr(s["ex"], "vision", None) is None for s in e.pool.sess.values())    # no image rows pinned by a kept session
        img = [s for s in e.pool.sess.values() if getattr(s["ex"], "rope_delta", 0)]
        assert len(img) == 1 and img[0]["ex"].rope_delta == M.rope_index(len(ids), spans, 2)[1]
        later = [5, 9, 2, 6, 1, 8]                                              # shares [5, 9, 2, 6] with the image prompt (before its image)
        assert collect(e.submit(later, max_new=4, sampling=greedy())) == reference(w, v, later, (), 4)
    finally:
        e.stop()


def test_set_rope_delta_reaches_executor_and_heads(tmp_path):
    """the request's delta goes to the ONE field (executor.rope_delta) and to the draft heads"""
    w = W()
    p = pool(w, 1)
    sid = p.open()
    got = []

    class Head:
        def set_rope_delta(self, d):
            got.append(d)

    class Wrap:                                                                 # a drafter holding its head as .m (PackMTPHead drafter layout)
        m = Head()

    p.sess[sid]["dr"] = Wrap()
    p.set_rope_delta(sid, -4)
    assert p.sess[sid]["ex"].rope_delta == -4 and got == [-4] and "rope_delta" not in p.sess[sid]
    p.set_rope_delta(sid, 0)
    assert p.sess[sid]["ex"].rope_delta == 0 and got == [-4, 0]


@pytest.mark.parametrize("mixed", [True, False], ids=["mixed pass", "lone prefiller"])
def test_a_bad_image_ends_only_its_own_request(tmp_path, monkeypatch, mixed):
    """an image that fails to encode ends its lane with an error; the text and image lanes beside it finish"""
    from kyojin_core.server import batch_engine as BE
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 1)
    v, w = tower(tmp_path), W()
    ids, spans, real = image_request(v)
    bad_ids, bad_spans, bad_real = image_request(v, seed=9)
    text = [4, 2, 6, 1, 3, 3, 7, 8, 2]
    encode = BE.prepare_spans

    def prepare(sp, a, b):
        if sp[0].plan is bad_spans[0].plan:
            raise ValueError("corrupt image")
        return encode(sp, a, b)
    monkeypatch.setattr(BE, "prepare_spans", prepare)
    e = BE.BatchGraphEngine(pool(w, 4), ctx=256, slots=3, log=lambda *a: None)
    e.vision_ok = True
    if not mixed:
        e._mix_budget = lambda: 0                                      # every prompt is read alone (engine/tick._tick_prefill)
    bad = e.submit(bad_ids, max_new=5, vl=bad_spans, real_ids=bad_real, sampling=greedy())
    hi = e.submit(ids, max_new=5, vl=spans, real_ids=real, sampling=greedy())
    ht = e.submit(text, max_new=5, sampling=greedy())
    e.start()
    try:
        while (ev := bad.events.get(timeout=30))[0] != "done":
            raise AssertionError(f"the bad request produced {ev}")
        assert ev[1] == "error" and "corrupt image" in str(ev[2]["error"])
        assert collect(hi) == reference(w, v, real, spans, 5)
        assert collect(ht) == reference(w, v, text, (), 5)
        assert e.stats["errors"] == 1 and bad.session.admit_sid not in e.act
        assert collect(e.submit(text, max_new=3, sampling=greedy())) == reference(w, v, text, (), 3)   # the engine serves on
    finally:
        e.stop()
