"""WS-V0 vision CONTRACT (kyojin_core/vision/base.py) on CPU with the toy tower: tower lookup by vision_config.model_type (no model name),
plan / expand / real_ids (virtual ids over each image span), the engine helpers (prepare_spans, overlay = rows replace the embeddings,
deepstack_add = rows added at the listed layers) chunk by chunk equal to the whole prompt, numpy and torch, and the server's encode_chat."""
import base64
import io
import json
import types

import numpy as np
import pytest

from kyojin_core import vision as V
from kyojin_core.vision import base as VB
from kyojin_core.vision.toy import ToyTower

TID = 77


def pack(tmp_path, **vc):
    cfg = {"model_type": "toyfam", "image_token_id": TID,
           "vision_config": {"model_type": "kyojin_toy", "out_hidden_size": 6, "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2, **vc}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def img(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_load_by_model_type_only(tmp_path, monkeypatch):
    monkeypatch.setattr(VB, "_TOWERS", dict(VB._TOWERS))
    v = V.load(pack(tmp_path), "cpu", log=lambda *a: None)
    assert isinstance(v, V.Vision) and isinstance(v.tower, ToyTower) and isinstance(v.tower, V.VisionTower) and v.image_token_id == TID
    assert V.VID_BASE == __import__("kyojin_core.server.api", fromlist=["VID_BASE"]).VID_BASE
    logs = []
    other = tmp_path / "o"
    other.mkdir()
    assert V.load(pack(other, model_type="nope_vl"), "cpu", log=logs.append) is None and "no torch tower" in logs[-1]
    (other / "config.json").write_text(json.dumps({"model_type": "x"}))
    assert V.load(str(other), "cpu", log=logs.append) is None                       # text-only pack: no line, no tower

    @V.register("kyojin_toy_empty")
    class Empty:
        @classmethod
        def from_pack(cls, pack_dir, device):
            return None
    assert V.load(pack(other, model_type="kyojin_toy_empty"), "cpu", log=logs.append) is None and "without vision weights" in logs[-1]


def test_registry_key_is_model_type_and_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(VB, "_TOWERS", dict(VB._TOWERS))

    class T:
        image_token_id = TID

        @classmethod
        def from_pack(cls, pack_dir, device):
            return cls()

    class TorchT(T):
        pass

    class MlxT(T):
        pass
    V.register("kyojin_two", backend="torch")(TorchT)
    V.register("kyojin_two", backend="mlx")(MlxT)
    p = pack(tmp_path, model_type="kyojin_two")
    assert [type(V.load(p, d, log=lambda *a: None).tower) for d in ("rocm", "cuda", "cpu", "mlx")] == [TorchT, TorchT, TorchT, MlxT]
    assert V.backend_of("mlx") == "mlx" and V.backend_of("rocm") == "torch"
    V.register("kyojin_mac_only", backend="mlx")(MlxT)
    logs = []
    assert V.load(pack(tmp_path, model_type="kyojin_mac_only"), "rocm", log=logs.append) is None and "no torch tower" in logs[-1]
    with pytest.raises(ValueError):
        V.register("x", backend="cuda")


def test_tower_modules_are_imported_and_a_missing_backend_skips_them(monkeypatch):
    import importlib
    import pkgutil
    real_iter, real_imp = pkgutil.iter_modules, importlib.import_module
    fake = [types.SimpleNamespace(name=n) for n in ("base", "graph_hook", "toy", "vit_fake", "mlx_fake")]
    monkeypatch.setattr(pkgutil, "iter_modules", lambda paths: fake)
    seen = []

    def imp(name, *a):
        seen.append(name.rsplit(".", 1)[-1])
        if name.endswith("mlx_fake"):
            raise ImportError("No module named 'mlx'")
        return real_imp("kyojin_core.vision.toy") if name.endswith(("vit_fake", "toy", "towers")) else real_imp(name, *a)     # towers: not the installed frameworks
    monkeypatch.setattr(importlib, "import_module", imp)
    monkeypatch.setattr(VB, "_SKIPPED", {})
    skipped = V.import_towers()
    assert seen == ["toy", "vit_fake", "mlx_fake", "towers", "towers"] and skipped == {"mlx_fake": "No module named 'mlx'"}   # core modules never imported as towers; then each backend's towers.py
    assert real_iter is not pkgutil.iter_modules


def test_prepare_shapes_and_digest(tmp_path):
    t = V.load(pack(tmp_path), "cpu", log=lambda *a: None).tower
    p = t.prepare(img(9, 13))                                                         # cut to 8 x 12
    assert p.grid_thw == (1, 4, 6) and p.n_tokens == 6 and p.pixels.shape == (24, 3 * 2 * 2 * 2) and p.pixels.dtype == np.float32
    assert p.digest == t.prepare(img(9, 13)).digest != t.prepare(img(9, 13, seed=1)).digest
    with pytest.raises(V.VisionError):
        t.prepare(img(3, 3))


def test_plan_expand_real_ids(tmp_path):
    v = V.load(pack(tmp_path), "cpu", log=lambda *a: None)
    a, b = v.plan(img(8, 8)), v.plan(img(8, 12, seed=2))
    assert (a.n_tokens, b.n_tokens) == (4, 6) and all(x >= V.VID_BASE for x in a.vids) and a.vids != b.vids
    toks = [1, 2, TID, 3, TID, 4]
    ids, spans = v.expand(toks, [a, b])
    assert len(ids) == 6 - 2 + 4 + 6 and [(s.start, s.end) for s in spans] == [(2, 6), (7, 13)]
    assert ids[:2] == [1, 2] and ids[6] == 3 and ids[-1] == 4 and all(x >= V.VID_BASE for x in ids[2:6] + ids[7:13])
    assert v.real_ids(ids) == [1, 2] + [TID] * 4 + [3] + [TID] * 6 + [4]
    assert v.expand([1, TID], [a, b], whole=False)[1][0].start == 1                    # a cut text may hold fewer images
    with pytest.raises(V.VisionError, match="2 images but 1"):
        v.expand([1, TID], [a, b])
    with pytest.raises(V.VisionError, match="more image placeholders"):
        v.expand([TID, TID], [a])


def test_records(tmp_path):
    v = V.load(pack(tmp_path), "cpu", log=lambda *a: None)
    with pytest.raises(V.VisionError, match="inline"):
        v.plan({"url": "https://example.com/x.png"})
    with pytest.raises(V.VisionError, match="base64"):
        v.plan({"url": "data:image/png,abc"})
    with pytest.raises(V.VisionError, match="without data"):
        v.plan({})
    PIL = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    PIL.fromarray(img(8, 12)).save(buf, format="PNG")
    p = v.plan({"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
    assert p.n_tokens == 6 and p.key == v.tower.prepare(img(8, 12)).digest             # the decoded bytes are the same pixels
    assert v.plan({"data": base64.b64encode(buf.getvalue()).decode()}) is p          # same bytes: the cached plan
    with pytest.raises(V.VisionError, match="cannot be decoded"):
        v.plan({"data": base64.b64encode(b"not an image").decode()})


def setup_prompt(tmp_path, **vc):
    v = V.load(pack(tmp_path, **vc), "cpu", log=lambda *a: None)
    a, b = v.plan(img(8, 8)), v.plan(img(8, 12, seed=2))
    ids, spans = v.expand([5, TID, 6, 7, TID, 8], [a, b])
    return v, ids, spans


def test_overlay_replaces_rows_chunk_by_chunk(tmp_path):
    v, ids, spans = setup_prompt(tmp_path)
    L, H = len(ids), 6
    base = np.arange(L * H, dtype=np.float32).reshape(1, L, H)
    whole = V.overlay(base.copy(), spans, 0)
    for s in spans:
        np.testing.assert_allclose(whole[0, s.start:s.end], v.rows(s.plan), rtol=1e-6)
    text = [i for i in range(L) if not any(s.start <= i < s.end for s in spans)]
    np.testing.assert_array_equal(whole[0, text], base[0, text])                     # text positions untouched
    for cut in (1, 3, 5):                                                             # chunks that cut a span
        parts = [V.overlay(base[:, a:a + cut].copy(), spans, a) for a in range(0, L, cut)]
        np.testing.assert_array_equal(np.concatenate(parts, axis=1), whole)
    flat = V.overlay(base[0].copy(), spans, 0)                                        # [L, hidden] too
    np.testing.assert_array_equal(flat, whole[0])
    table = base[0].copy()
    view = table[1:9]                                                                 # an embed that returns a view of its table
    V.overlay(view, spans, 1)
    V.deepstack_add(view, 0, spans, 1)
    np.testing.assert_array_equal(table, base[0])                                     # the caller's storage is never written


def test_deepstack_adds_at_listed_layers(tmp_path):
    v, ids, spans = setup_prompt(tmp_path, deepstack_visual_indexes=[0, 2])
    L = len(ids)
    h = np.ones((1, L, 6), dtype=np.float32)
    assert VB.deepstack_layers(spans) == (0, 2)
    np.testing.assert_array_equal(V.deepstack_add(h.copy(), 1, spans, 0), h)         # not a listed layer: no change
    got = V.deepstack_add(h.copy(), 2, spans, 0)
    s = spans[1]
    np.testing.assert_allclose(got[0, s.start:s.end], 1 + 3 * v.rows(s.plan), rtol=1e-6)   # layer 2 = the 2nd listed: rows * 3, added
    np.testing.assert_array_equal(got[0, :spans[0].start], h[0, :spans[0].start])
    parts = [V.deepstack_add(h[:, a:a + 4].copy(), 2, spans, a) for a in range(0, L, 4)]
    np.testing.assert_array_equal(np.concatenate(parts, axis=1), got)


def test_prepare_spans_encodes_what_a_chunk_touches_once(tmp_path):
    v, ids, spans = setup_prompt(tmp_path)
    assert V.prepare_spans(spans, 0, 1) == 0 and v.stats["encodes"] == 0               # text only
    assert V.prepare_spans(spans, 0, 3) == 1 and V.prepare_spans(spans, 3, 8) == 1      # 1st image, then the 2nd
    assert V.prepare_spans(spans, 0, len(ids)) == 0 and v.stats["encodes"] == 2 and v.tower.released == 3
    assert V.touches(spans, 0, 1) is False and V.touches(spans, 4, 5) is True and V.touches(spans, 5, 7) is False


def test_tower_contract_violations(tmp_path):
    v, ids, spans = setup_prompt(tmp_path)
    v.tower.encode = lambda p: V.VisionOut(np.zeros((p.n_tokens + 1, 6), np.float32))
    with pytest.raises(V.VisionError, match="rows for an image of"):
        v.out(spans[0].plan)
    v.tower.encode = lambda p: V.VisionOut(np.zeros((p.n_tokens, 6), np.float32), [np.zeros((p.n_tokens, 6))], (1, 2))
    with pytest.raises(V.VisionError, match="deepstack"):
        v.out(spans[1].plan)


def test_torch_rows_reach_a_torch_hidden(tmp_path):
    torch = pytest.importorskip("torch")
    v, ids, spans = setup_prompt(tmp_path, deepstack_visual_indexes=[1])
    h = torch.zeros(1, len(ids), 6, dtype=torch.bfloat16)
    out = V.overlay(h, spans, 0)
    assert out.dtype == torch.bfloat16
    s = spans[0]
    torch.testing.assert_close(out[0, s.start:s.end].float(), torch.as_tensor(v.rows(s.plan)).bfloat16().float())
    table = torch.zeros(len(ids) + 4, 6)
    V.overlay(table[2:], spans, 0)
    assert not table.any()                                                            # torch view: copy on write
    d = V.deepstack_add(torch.zeros(len(ids), 6), 1, spans, 0)
    torch.testing.assert_close(d[s.start:s.end], torch.as_tensor(v.rows(s.plan)) * 2)


def test_server_encode_chat_with_the_contract(tmp_path):
    from kyojin_core.chat.base import Rendered
    from kyojin_core.server import App
    from tests.server.fakes import ByteTok, FakeEngine, FakeFamily
    v = V.load(pack(tmp_path), "cpu", log=lambda *a: None)
    fam = FakeFamily()
    fam.vision = v
    app = App(FakeEngine(reply="x"), ByteTok(), fam, "m", log=lambda *a: None)
    app.encode = lambda text: [ord(c) if c != "@" else TID for c in text]
    r = Rendered("ab@c", False, None, None, {}, images=[img(8, 8)])
    ids, cuts, spans, real = app.encode_chat(r)
    assert len(ids) == 3 + 4 and spans[0].start == 2 and real == [97, 98] + [TID] * 4 + [99]
