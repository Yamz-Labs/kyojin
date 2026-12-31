"""server/alloc.apply_default: the V1 CUDA allocator default (expandable_segments) is applied only on NVIDIA CUDA, only when asked
(DEFAULT 1), never over an explicit PYTORCH_CUDA_ALLOC_CONF / PYTORCH_ALLOC_CONF."""
from types import SimpleNamespace

from kyojin_core.server import alloc


def fake_torch(hip=None, cuda=True, accel=True, fail=False):
    got = []

    def setter(s):
        if fail:
            raise RuntimeError("unknown option")
        got.append(s)
    C = SimpleNamespace(_accelerator_setAllocatorSettings=setter) if accel else SimpleNamespace()
    t = SimpleNamespace(version=SimpleNamespace(hip=hip), cuda=SimpleNamespace(is_available=lambda: cuda, memory=SimpleNamespace(_set_allocator_settings=setter)), _C=C)
    return t, got


def test_applies_on_nvidia_when_asked():
    t, got = fake_torch()
    assert alloc.apply_default({}, t) == "expandable_segments:True" and got == ["expandable_segments:True"]
    t, got = fake_torch(accel=False)                                     # older torch: the cuda.memory setter
    assert alloc.apply_default({}, t) and got == ["expandable_segments:True"]


def test_never_over_an_explicit_setting():
    for env in ({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"},
                {"PYTORCH_ALLOC_CONF": "x"},
                ):
        t, got = fake_torch()
        assert alloc.apply_default(env, t) is None and got == []


def test_default_follows_the_gate_constant(monkeypatch):
    t, got = fake_torch()
    monkeypatch.setattr(alloc, "DEFAULT", "0")
    assert alloc.apply_default({}, t) is None and got == []
    monkeypatch.setattr(alloc, "DEFAULT", "1")
    assert alloc.apply_default({}, t) and got == ["expandable_segments:True"]


def test_applies_on_rocm_but_not_over_an_explicit_hip_setting():
    t, got = fake_torch(hip="6.4")
    assert alloc.apply_default({}, t) == "expandable_segments:True" and got == ["expandable_segments:True"]
    t, got = fake_torch(hip="6.4")
    assert alloc.apply_default({"PYTORCH_HIP_ALLOC_CONF": "x"}, t) is None and got == []


def test_not_without_a_device_or_when_rejected():
    for kw in ({"cuda": False}, {"fail": True}):
        t, got = fake_torch(**kw)
        assert alloc.apply_default({}, t) is None and got == []


def test_default_is_on_for_nvidia():
    t, got = fake_torch()
    assert alloc.DEFAULT == "1" and alloc.apply_default({}, t) and got == ["expandable_segments:True"]


def test_rocm_big_pack_skips_the_default(monkeypatch):
    monkeypatch.setattr(alloc, "_host_ram_bytes", lambda: 100 << 30)
    monkeypatch.setattr(alloc, "_pack_bytes", lambda m: 155 << 30)
    t, got = fake_torch(hip="7.1")
    assert alloc.apply_default({}, t, model="x") is None and got == []
    monkeypatch.setattr(alloc, "_pack_bytes", lambda m: 10 << 30)
    t, got = fake_torch(hip="7.1")
    r = alloc.apply_default({}, t, model="x")
    assert r in (None, "expandable_segments:True")                       # small pack: unchanged behaviour (caps decides)


def test_rocm_big_pack_gets_the_default_once_the_weights_are_loaded(monkeypatch):
    """the big-pack skip is a load-time rule (slab copies): serving without the setting fragments (hy4 256K served on the Strix box: 14-16 GiB
    reserved above the live tensors that empty_cache could not return -> box-memguard SIGKILL)"""
    monkeypatch.setattr(alloc, "_host_ram_bytes", lambda: 100 << 30)
    monkeypatch.setattr(alloc, "_pack_bytes", lambda m: 155 << 30)
    t, got = fake_torch(hip="7.1")
    assert alloc.apply_default({}, t, model="x") is None and got == []                       # load: skipped
    assert alloc.apply_default({}, t, model="x", loaded=True) == "expandable_segments:True" and got == ["expandable_segments:True"]
    for env in ({"PYTORCH_HIP_ALLOC_CONF": "x"},):          # the opt-out still wins after the load
        t, got = fake_torch(hip="7.1")
        assert alloc.apply_default(env, t, model="x", loaded=True) is None and got == []
