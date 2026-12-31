"""A dropping vision tower gives its device memory back after a failed encode or a half-done placement, and the Pixtral tensor index never
takes the token embedding from a drafter shard or from quantized storage. CPU."""
import gc
import json
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("PIL")

from safetensors.torch import save_file  # noqa: E402

from kyojin_core.backends.torch_vision import towers as TV  # noqa: E402
from kyojin_core.vision import base, pixtral_table  # noqa: E402
from tests.vision.test_on_demand_and_sidecar import _spans, _vit_pack, _wire  # noqa: E402
from tests.vision.test_pixtral import DIM, VENC, _weights  # noqa: E402

EMBED = "model.embed_tokens.weight"


def _pixtral_pack(d):
    w = {k: v.to(torch.bfloat16).contiguous() for k, v in _weights().items()}
    w[EMBED] = w.pop("tok_embeddings.weight")
    save_file(w, str(d / "model.safetensors"))
    vc = dict(VENC, model_type="pixtral_mistral", out_hidden_size=DIM, norm_eps=1e-5)
    (d / "config.json").write_text(json.dumps({"model_type": "some_text_model", "vision_config": vc, "image_token_id": VENC["image_token_id"]}))
    return str(d)


def _fail_placement_after(monkeypatch, n):
    placed, orig = [], TV.TorchLeaf.place

    def place(self, a, dtype):
        if len(placed) == n:
            raise RuntimeError("out of memory")
        out = orig(self, a, dtype).clone()
        placed.append(weakref.ref(out))
        return out

    monkeypatch.setattr(TV.TorchLeaf, "place", place)
    return placed


def _assert_nothing_placed(tower, placed):
    gc.collect()
    assert not tower._placed and not tower.blocks and not tower.tok_rows
    assert tower.patch_w is None and tower.ln_pre is None
    assert placed and all(r() is None for r in placed)


def test_release_clears_a_half_done_placement(tmp_path, monkeypatch):
    _, v, _ = _wire(monkeypatch, _pixtral_pack(tmp_path), 1.5)
    placed = _fail_placement_after(monkeypatch, 12)
    with pytest.raises(RuntimeError):
        v.tower._place()
    assert not v.tower._placed and v.tower.patch_w is not None and v.tower.blocks
    v.release()
    _assert_nothing_placed(v.tower, placed)


@pytest.mark.parametrize("entry", ["prepare_spans", "overlay"])
def test_a_placement_that_fails_in_a_request_leaves_nothing(tmp_path, monkeypatch, entry):
    _, v, _ = _wire(monkeypatch, _pixtral_pack(tmp_path), 1.5)
    ids, spans = _spans(v)
    placed = _fail_placement_after(monkeypatch, 12)
    with pytest.raises(RuntimeError) as err:                                 # the live exception must not pin the weights
        if entry == "prepare_spans":
            base.prepare_spans(spans, 0, len(ids))
        else:
            base.overlay(torch.zeros(len(ids), DIM), spans, 0)
    _assert_nothing_placed(v.tower, placed)
    assert err.value is not None


@pytest.mark.parametrize("entry", ["prepare_spans", "overlay"])
def test_an_encode_that_raises_after_placing_releases(tmp_path, monkeypatch, entry):
    _, v, _ = _wire(monkeypatch, _pixtral_pack(tmp_path), 1.5)
    ids, spans = _spans(v)
    held = []

    def boom(prep):
        v.tower._place()
        held.extend([weakref.ref(v.tower.patch_w), weakref.ref(v.tower.blocks[0]["wo"])])
        raise RuntimeError("bad image")

    v.tower.encode = boom
    with pytest.raises(RuntimeError):
        if entry == "prepare_spans":
            base.prepare_spans(spans, 0, len(ids))
        else:
            base.overlay(torch.zeros(len(ids), DIM), spans, 0)
    gc.collect()
    assert not v.tower._placed and not v.tower.blocks and v.tower.patch_w is None
    assert held and all(r() is None for r in held)


def test_a_failed_tower_build_still_frees_the_device_cache(tmp_path, monkeypatch):
    _, v, _ = _wire(monkeypatch, _vit_pack(tmp_path), 1.5)
    ids, spans = _spans(v)
    freed = []
    monkeypatch.setattr(TV.TorchLeaf, "free", lambda self: freed.append(1))
    monkeypatch.setattr(TV.TorchLeaf, "from_raw", staticmethod(lambda *a: (_ for _ in ()).throw(RuntimeError("out of memory"))))
    with pytest.raises(RuntimeError):
        base.prepare_spans(spans, 0, len(ids))
    assert v.tower.tower is None and freed == [1]
    v.release()
    assert freed == [1]                                                      # nothing left to give back


def _embed_pack(d, shards):
    for name, t in shards.items():
        save_file({EMBED: t}, str(d / name))
    return pixtral_table.TowerIndex(str(d), TV.TorchLeaf.from_raw)


@pytest.mark.parametrize("aux", ["model-mtp.safetensors", "model-draft-00001.safetensors", "model-vision.safetensors"])
def test_an_auxiliary_shard_never_replaces_the_text_embedding(tmp_path, aux):
    tbl = _embed_pack(tmp_path, {"model-00001.safetensors": torch.ones(4, 2), aux: torch.zeros(4, 2)})
    assert torch.equal(tbl.get(pixtral_table._EMBED, dense=True), torch.ones(4, 2))


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int32])
def test_a_quantized_embedding_is_not_read_as_dense(tmp_path, dtype):
    tbl = _embed_pack(tmp_path, {"model.safetensors": torch.ones(4, 2, dtype=dtype)})
    assert tbl.get(pixtral_table._EMBED, rows=[0, 1], dense=True) is None
    assert tbl.get(pixtral_table._EMBED).dtype == dtype                      # quantized tower tensors stay readable


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_a_float_embedding_is_read(tmp_path, dtype):
    tbl = _embed_pack(tmp_path, {"model.safetensors": torch.ones(4, 2, dtype=dtype)})
    assert tbl.get(pixtral_table._EMBED, rows=[0, 1], dense=True).shape == (2, 2)


def test_a_half_done_load_of_the_half_rope_tower_is_freed(tmp_path):
    save_file({"vision.a": torch.zeros(2), "vision.b": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    tower = TV.Rope2dVitTower.__new__(TV.Rope2dVitTower)                  # only what _load() and release() read
    tower.weights, tower._tower, tower._partial = str(tmp_path / "model.safetensors"), None, False
    loaded, freed = [], []

    def weight(a):
        if loaded:
            raise RuntimeError("out of memory")
        loaded.append(a)
        return a

    tower.weight, tower.free = weight, lambda: freed.append(1)
    with pytest.raises(RuntimeError):
        tower._load()
    tower.release()
    tower.release()
    assert tower._tower is None and freed == [1]


def test_oom_retry_releases_partial_weights_before_reclaim_then_succeeds(tmp_path, monkeypatch):
    _, v, _ = _wire(monkeypatch, _pixtral_pack(tmp_path), 1.5)
    ids, spans = _spans(v)
    orig_place = TV.TorchLeaf.place
    placed_first, fail_once, observed_in_reclaim = [], [True], []

    def place(self, a, dtype):
        if fail_once[0] and len(placed_first) == 12:
            fail_once[0] = False
            raise RuntimeError("CUDA out of memory")
        out = orig_place(self, a, dtype).clone()
        if fail_once[0]:
            placed_first.append(weakref.ref(out))
        return out

    monkeypatch.setattr(TV.TorchLeaf, "place", place)

    def reclaim():
        gc.collect()
        observed_in_reclaim.append((v.tower._placed, v.tower.patch_w is None, all(r() is None for r in placed_first)))
        yield

    v.reclaim = reclaim
    assert base.prepare_spans(spans, 0, len(ids)) == 1
    assert observed_in_reclaim == [(False, True, True)]
    assert not v.tower._placed and v.tower.patch_w is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm device")
def test_gpu_vram_returns_to_baseline_after_partial_placement_oom(tmp_path, monkeypatch):
    """Real GPU check: after a mid-placement OOM on a DROPS=True tower, GPU memory_allocated returns to baseline."""
    import types
    from kyojin_core.backends import caps
    pack = _pixtral_pack(tmp_path)
    monkeypatch.setattr(caps, "free_vram_bytes", lambda dev=None: int(1.5 * (2 ** 30)))
    family, engine = types.SimpleNamespace(), types.SimpleNamespace()
    assert base.wire(family, engine, pack, "cuda", log=lambda *_: None) is None
    v = family.vision
    assert v is not None and v.tower.DROPS
    ids, spans = _spans(v)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated()
    orig_place = TV.TorchLeaf.place
    count = [0]

    def place_boom(self, a, dtype):
        count[0] += 1
        if count[0] == 12:
            raise RuntimeError("CUDA out of memory")
        return orig_place(self, a, dtype)

    monkeypatch.setattr(TV.TorchLeaf, "place", place_boom)
    with pytest.raises(RuntimeError):
        base.prepare_spans(spans, 0, len(ids))
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    after_alloc = torch.cuda.memory_allocated()
    assert not v.tower._placed and v.tower.patch_w is None
    assert after_alloc <= base_alloc, f"VRAM leaked after partial placement OOM: {after_alloc - base_alloc} B"
