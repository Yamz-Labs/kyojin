"""WS-V0 step 5: the image path wired into the served engines (vision.wire at start, BatchGraphEngine / MlxEngine accept image requests only with
a tower, Executor.vision = VisionRun for the request). CPU: a real BatchGraphEngine over a SessionPool whose session runs a real Executor
(rope-sensitive graph, toy tower with mrope ids): greedy tokens of a served image prompt == the reference run on the HF ids with the rows
overlaid; the context is gone after the request; a text request afterwards is a text request. Refusals name why."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backend import BackendHooks
from kyojin_core import vision as V                                   # noqa: E402
from kyojin_core.graph import Executor                                 # noqa: E402
from kyojin_core.graph.sessions import SessionPool                     # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine                # noqa: E402
from kyojin_core.vision import mrope as M                              # noqa: E402
from tests.engine.fakes import collect                           # noqa: E402
from tests.vision.test_mrope import D, TID, RopeTiny, W, rope_graph   # noqa: E402


class CpuTiny(RopeTiny, BackendHooks):
    dev = "cpu"


def toy_pack(tmp_path, **vc):
    cfg = {"image_token_id": TID, "vision_config": {"model_type": "kyojin_toy", "out_hidden_size": D, "patch_size": 2, "spatial_merge_size": 2,
                                                    "temporal_patch_size": 2, "kyojin_mrope": True, **vc}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


class VPool(SessionPool):
    def __init__(self, w):
        super().__init__(None, None, None, None, max_ctx=256, max_sessions=1)
        self.w = w

    def open(self):
        self._n += 1
        self.sess[self._n] = dict(ex=Executor(rope_graph(), CpuTiny(), self.w.get, lambda slot, spec: {}), pos=0, logits=None)
        return self._n


@pytest.fixture
def plain(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "0")                             # the plain eager decoder (no drafter on a toy graph)


def reference(w, v, real, spans, n):
    pos, delta = M.rope_index(len(real), spans, 2)
    seq, p3, out = list(real), pos, []
    for _ in range(n):
        ex = Executor(rope_graph(), CpuTiny(), w.get, lambda slot, spec: {})
        emb = w["emb"][torch.tensor(seq)].clone()
        for s in spans:
            emb[s.start:s.end] = torch.from_numpy(v.rows(s.plan))
        ex.patch = {"embed": lambda o, emb=emb: emb}
        ex.state = {"kv": {}}
        lg = ex.run(tokens=torch.tensor(seq), pos=torch.arange(len(seq)), rope_pos=torch.as_tensor(p3), head_rows="all")["logits"]
        t = int(lg[-1].argmax())
        out.append(t)
        seq.append(t)
        p3 = np.concatenate([p3, np.full((3, 1), len(seq) - 1 + delta)], 1)
    return out


def text_reference(w, ids, n):
    ex = Executor(rope_graph(), CpuTiny(), w.get, lambda slot, spec: {})
    out, seq = [], list(ids)
    for _ in range(n):
        ex.state = {"kv": {}}
        lg = ex.run(tokens=torch.tensor(seq), pos=torch.arange(len(seq)), head_rows="all")["logits"]   # no rope_pos given: pos on 3 axes
        out.append(int(lg[-1].argmax()))
        seq.append(out[-1])
    return out


def test_graph_engine_serves_an_image_prompt(tmp_path, plain):
    v = V.load(toy_pack(tmp_path), "cpu", log=lambda *a: None)
    rng = np.random.default_rng(5)
    plans = [v.plan(rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)), v.plan(rng.integers(0, 256, (12, 8, 3), dtype=np.uint8))]
    ids, spans = v.expand([5, 9, TID, 11, TID, 12, 7], plans)
    real = v.real_ids(ids)
    w = W()
    eng = BatchGraphEngine(VPool(w), slots=1, ctx=256, log=lambda *a: None)
    eng.vision_ok = True
    eng.start()
    try:
        toks, why, _ = collect(eng.submit(ids, max_new=4, vl=spans, real_ids=real))
        ex = eng.pool.sess[eng.sid]["ex"]
        assert ex.vision is None and ex.patch == {}                                  # the request's context is gone
        txt = [5, 9, 3, 4]
        toks2, _, _ = collect(eng.submit(txt, max_new=3))
    finally:
        eng.stop()
    assert why in ("length", "stop") and toks == reference(w, v, real, spans, 4)
    assert toks2 == text_reference(w, txt, 3)


def test_refusals_name_why(tmp_path):
    eng = BatchGraphEngine(VPool(W()), slots=1, ctx=64, log=lambda *a: None)
    with pytest.raises(ValueError, match="no vision path"):
        eng.submit([1, 2], vl=["s"], real_ids=[1, 2])
    eng.vision_off = "image input is not available for this model: no torch tower for vision_config.model_type='x'"
    with pytest.raises(ValueError, match="model_type='x'"):
        eng.submit([1, 2], vl=["s"], real_ids=[1, 2])
    eng.vision_ok = True
    with pytest.raises(ValueError, match="real_ids"):
        eng.submit([1, 2], vl=["s"], real_ids=[1])


class Fam:
    vision = None


class Eng:
    vision_ok, vision_off = False, None


def test_wire(tmp_path, monkeypatch):
    from kyojin_core.vision import base as VB
    monkeypatch.setattr(VB, "_TOWERS", dict(VB._TOWERS))
    text = tmp_path / "text"
    text.mkdir()
    (text / "config.json").write_text(json.dumps({"model_type": "x"}))
    f, e = Fam(), Eng()
    assert V.wire(f, e, str(text), "cuda", log=lambda *a: None) is None and f.vision is None and not e.vision_ok   # a text model
    f, e = Fam(), Eng()
    assert V.wire(f, e, toy_pack(tmp_path), "rocm", log=lambda *a: None) is None
    assert isinstance(f.vision, V.Vision) and e.vision_ok is True
    other = tmp_path / "o"
    other.mkdir()
    f, e = Fam(), Eng()
    why = V.wire(f, e, toy_pack(other, model_type="glm4v_x"), "cuda", log=lambda *a: None)
    assert "glm4v_x" in why and "no torch tower" in why and e.vision_off == why and f.vision is None and not e.vision_ok
    f, e = Fam(), Eng()
    why = V.wire(f, e, toy_pack(tmp_path), "cuda", log=lambda *a: None, off=True)     # --no-vision: no tower loaded, refusal names the flag
    assert "--no-vision" in why and f.vision is None and not e.vision_ok
    from kyojin_core.server.batch_engine import BatchGraphEngine
    b = BatchGraphEngine.__new__(BatchGraphEngine)
    f = Fam()
    why = V.wire(f, b, toy_pack(tmp_path), "cuda", log=lambda *a: None)       # the multi-slot engine serves images (tests/server/test_batch_vision.py)
    assert why is None and isinstance(f.vision, V.Vision) and b.vision_ok is True


def test_app_refuses_images_by_name_and_keeps_text():
    from kyojin_core.chat import ChatError
    from kyojin_core.server import App
    from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
    app = App(FakeEngine(reply="x"), ByteTok(), FakeFamily(), "m", log=lambda *a: None)
    app.vision_off = "image input is not available for this model: no torch tower for vision_config.model_type='q'"
    img = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]}
    with pytest.raises(ChatError, match="model_type='q'"):
        app.render(img)
    assert app.render({"messages": [{"role": "user", "content": "hi"}]}).prompt
    app.vision_off = None
    assert app.render(img).prompt                                                    # vision on, or a text model: the family decides, not this check


def test_main_wires_both_paths():
    src = open(os.path.join(os.path.dirname(V.__file__), "..", "server", "__main__.py")).read()
    assert src.count("app.vision_off = vision.wire(fam, eng, a.model,") == 2 and src.count("off=a.no_vision") == 2
    from kyojin_core.server import v1_flags
    assert "--no-vision" not in v1_flags.ROWS                                         # a V2 flag now, not a V1 notice


class Head:
    def __init__(self):
        self.seen, self.ex = [], None

    def set_rope_delta(self, d):
        self.seen.append((d, getattr(self.ex, "rope_delta", 0)))           # the executor's delta (read by captured graphs) is set first


class FakeSpec:
    """the session decoder with a drafter head: delegates decoding to the plain decoder of the same executor"""
    def __init__(self, inner, head):
        self.inner, self.dr = inner, type("Dr", (), {"m": head})()

    def __getattr__(self, k):
        return getattr(self.inner, k)


def test_mtp_head_gets_the_image_delta_then_zero(tmp_path, plain):
    from kyojin_core.spec.graph_spec import greedy_decoder
    v = V.load(toy_pack(tmp_path), "cpu", log=lambda *a: None)
    plan = v.plan(np.random.default_rng(6).integers(0, 256, (8, 12, 3), dtype=np.uint8))
    ids, spans = v.expand([5, TID, 7], [plan])
    w, head = W(), Head()
    pool = VPool(w)
    eng = BatchGraphEngine(pool, slots=1, ctx=256, log=lambda *a: None)
    eng.vision_ok = True
    eng.start()
    try:
        sess = pool.sess[eng.sid]
        sess["gspec"] = FakeSpec(greedy_decoder(sess["ex"]), head)
        head.ex = sess["ex"]
        collect(eng.submit(ids, max_new=2, vl=spans, real_ids=v.real_ids(ids)))
        collect(eng.submit([5, 6, 7], max_new=2))
    finally:
        eng.stop()
    d = M.rope_index(len(ids), spans, 2)[1]
    assert head.seen == [(d, d), (0, 0)] and d < 0 and sess["ex"].rope_delta == 0
