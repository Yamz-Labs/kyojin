"""the slot arena switch (graph/arena.enabled): KYOJIN_SLOT_ARENA=0 / 1 force it, unset follows the backend caps (CUDA / ROCm on, MLX / CPU off)."""
import dataclasses

from kyojin_core.backends import caps
from kyojin_core.graph import arena


def test_env_zero_turns_it_off_even_where_caps_say_on(monkeypatch):
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "0")
    monkeypatch.setattr(caps, "current", lambda *a, **k: dataclasses.replace(caps._TORCH_GPU_NV))
    assert arena.enabled() is False


def test_env_one_forces_it_on_where_caps_say_off(monkeypatch):
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    monkeypatch.setattr(caps, "current", lambda *a, **k: dataclasses.replace(caps._TORCH_CPU))
    assert arena.enabled() is True


def test_unset_follows_caps(monkeypatch):
    monkeypatch.delenv("KYOJIN_SLOT_ARENA", raising=False)
    monkeypatch.setattr(caps, "current", lambda *a, **k: caps._TORCH_GPU_NV)
    assert arena.enabled() is True
    monkeypatch.setattr(caps, "current", lambda *a, **k: caps._TORCH_GPU_AMD)
    assert arena.enabled() is True
    monkeypatch.setattr(caps, "current", lambda *a, **k: caps._TORCH_CPU)
    assert arena.enabled() is False


def test_speculative_rounds_follow_their_own_cap(monkeypatch):
    monkeypatch.delenv("KYOJIN_SLOT_ARENA", raising=False)
    for profile, on in ((caps._TORCH_GPU_NV, True), (caps._TORCH_GPU_AMD, False)):
        monkeypatch.setattr(caps, "current", lambda *a, profile=profile, **k: profile)
        assert arena.spec_enabled() is on
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    assert arena.spec_enabled() is True
