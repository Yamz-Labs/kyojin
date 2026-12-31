"""On-demand vision tower (tight free VRAM: placed per image, released after), and the vision sidecar (model-vision.safetensors) of a text-only pack,
down to the canonical token-embedding lookup of the patch-merger tower. CPU; free VRAM and the device release are observed through fakes."""
import gc
import json
import types
import weakref

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("PIL")

from safetensors.torch import save_file  # noqa: E402

from kyojin_core import vision  # noqa: E402
from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.backends.torch_vision import towers as TV  # noqa: E402
from kyojin_core.vision import base  # noqa: E402
from tests.vision.test_pixtral import BRK, DIM, END, VENC, _weights  # noqa: E402
from tests.vision.test_vit_tower import VC, hf_tower, table  # noqa: E402

GIB = 2 ** 30
TEXT = {"model_type": "some_text_model", "image_token_id": 7}


def _vit_pack(d, sidecar=False, meta=False):
    w = {k: v.contiguous() for k, v in table(hf_tower()).items()}
    text = {"model.language_model.x": torch.zeros(2)}
    if sidecar:
        save_file(text, str(d / "model.safetensors"))
        save_file(w, str(d / "model-vision.safetensors"), metadata={"vision_config": json.dumps(VC)} if meta else None)
        if not meta:
            (d / "vision_config.json").write_text(json.dumps(VC))
        (d / "config.json").write_text(json.dumps(TEXT))
    else:
        save_file(w | text, str(d / "model.safetensors"))
        (d / "config.json").write_text(json.dumps({**TEXT, "vision_config": VC}))
    return str(d)


def _wire(monkeypatch, pack, free_gib):
    monkeypatch.setattr(caps, "free_vram_bytes", lambda dev=None: None if free_gib is None else int(free_gib * GIB))
    family, engine = types.SimpleNamespace(), types.SimpleNamespace()
    said = []
    why = base.wire(family, engine, pack, "cpu", log=said.append)
    return why, getattr(family, "vision", None), said


def _spans(v):
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    plan = v.plan(img)
    ids, spans = v.expand([1, v.image_token_id, 2], [plan])
    return ids, spans


def test_tight_vram_loads_on_demand_and_releases(tmp_path, monkeypatch):
    released = []
    monkeypatch.setattr(TV.TorchLeaf, "releaser", lambda self: lambda: released.append(1))
    why, v, said = _wire(monkeypatch, _vit_pack(tmp_path), 1.5)
    assert why is None and v.tower.DROPS and v.tower.tower is None and "on demand" in " ".join(said)
    assert not TV.TorchVitTower.DROPS                                        # the registered class is untouched
    built = []
    load = v.tower._load

    def watched():
        t = load()
        built.append(weakref.ref(t.all_lins()[0].w))
        return t

    v.tower._load = watched
    ids, spans = _spans(v)
    assert base.prepare_spans(spans, 0, len(ids)) == 1
    gc.collect()
    assert v.tower.tower is None and released and built[0]() is None          # nothing holds the placed weights
    h = torch.zeros(len(ids), VC["out_hidden_size"])
    assert base.overlay(h, spans, 0).abs().sum() > 0 and len(built) == 1      # cached rows: no reload
    v._rows.clear()
    base.overlay(h, spans, 0)                                                  # a row evicted: encoded again, and released again
    assert len(built) == 2 and v.tower.tower is None


def test_a_failed_encode_still_releases(tmp_path, monkeypatch):
    _, v, _ = _wire(monkeypatch, _vit_pack(tmp_path), 1.5)
    ids, spans = _spans(v)

    def boom(prep):
        v.tower._load()
        raise RuntimeError("boom")

    v.tower.encode = boom
    with pytest.raises(RuntimeError):
        base.prepare_spans(spans, 0, len(ids))
    assert v.tower.tower is None


@pytest.mark.parametrize("free", [None, 8.0])
def test_ample_vram_keeps_the_tower_resident(tmp_path, monkeypatch, free):
    why, v, _ = _wire(monkeypatch, _vit_pack(tmp_path), free)
    assert why is None and not v.tower.DROPS and v.tower.tower is not None
    ids, spans = _spans(v)
    base.prepare_spans(spans, 0, len(ids))
    assert v.tower.tower is not None


def test_no_room_even_on_demand_is_refused(tmp_path, monkeypatch):
    why, v, _ = _wire(monkeypatch, _vit_pack(tmp_path), 0.3)
    assert v is None and "VRAM" in why


@pytest.mark.parametrize("meta", [False, True])
def test_sidecar_attaches_a_tower_to_a_text_only_pack(tmp_path, monkeypatch, meta):
    from kyojin_core.weights.safetensors import open_set
    pack = _vit_pack(tmp_path, sidecar=True, meta=meta)
    infos, _ = open_set(pack)
    assert list(infos) == ["model.language_model.x"]                           # the text weight set never holds the sidecar
    why, v, _ = _wire(monkeypatch, pack, 1.5)
    assert why is None and v.kind == "qwen3_vl"
    ids, spans = _spans(v)
    assert base.prepare_spans(spans, 0, len(ids)) == 1


def test_without_the_sidecar_a_text_pack_stays_text_only(tmp_path):
    pack = _vit_pack(tmp_path, sidecar=True)
    (tmp_path / "model-vision.safetensors").unlink()
    assert base.vision_config(pack) is None


@pytest.mark.parametrize("embed", ["model.embed_tokens.weight", "model.language_model.embed_tokens.weight", "language_model.model.embed_tokens.weight"])
def test_patch_merger_sidecar_finds_the_embedding_by_canonical_name(tmp_path, monkeypatch, embed):
    w = {k: v.to(torch.bfloat16).contiguous() for k, v in _weights().items()}
    tok = w.pop("tok_embeddings.weight")
    save_file({embed: tok}, str(tmp_path / "model-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {embed: "model-00001.safetensors"}}))
    save_file(w, str(tmp_path / "model-vision.safetensors"))
    vc = dict(VENC, model_type="pixtral_mistral", out_hidden_size=DIM, norm_eps=1e-5)
    (tmp_path / "vision_config.json").write_text(json.dumps({"vision_config": vc, "image_token_id": VENC["image_token_id"]}))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "some_text_model"}))
    why, v, _ = _wire(monkeypatch, str(tmp_path), 1.5)
    assert why is None and v.tower.DROPS and not v.tower._placed
    assert vision.load(str(tmp_path), "cpu", log=lambda m: None).tower._placed      # ample: resident
    img = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    ids, spans = v.expand([1, v.image_token_id, 2], [v.plan(img)])
    base.prepare_spans(spans, 0, len(ids))
    assert not v.tower._placed and not v.tower.blocks
    rows = v.out(spans[0].plan).rows
    for r in tok[[BRK, END]].float():
        assert any(torch.allclose(x.float(), r, atol=1e-3) for x in rows)
