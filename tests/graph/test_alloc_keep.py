"""caps.alloc_keep (unified-memory ROCm iGPU): the caching allocator keeps its blocks while serving. The MoE prefill scratch stays, and the
per-chunk trim gives cached blocks back only when host RAM is really short (not on every chunk because the device's free memory is low)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.graph import sessions as S  # noqa: E402

GiB = 1 << 30


def test_profiles():
    assert caps._TORCH_GPU_AMD.alloc_keep
    assert not caps._TORCH_GPU_NV.alloc_keep and not caps._TORCH_CPU.alloc_keep and not caps._TORCH_CPU_AMD.alloc_keep


def _be():
    class B:
        _k1 = {"moe_pf_bufs": {("fused", "cuda:0", 8, 4, 2): "scratch", "other": 1}}
    return B()


@pytest.mark.parametrize("keep", [True, False])
def test_prefill_scratch_kept_only_on_alloc_keep(keep, monkeypatch):
    monkeypatch.setattr(S, "_alloc_keep", lambda: keep)
    be = _be()
    S._release_pf_scratch(be)
    assert ((("fused", "cuda:0", 8, 4, 2) in be._k1["moe_pf_bufs"]) is keep) and "other" in be._k1["moe_pf_bufs"]


@pytest.fixture
def tight_device(monkeypatch):
    """a resident pack: the device's own free memory is 1 of 124 GiB, 2 GiB cached in the allocator"""
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 10 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 8 * GiB)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1 * GiB, 124 * GiB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    return calls


@pytest.mark.parametrize("host_avail_gib,trims", [(15, False), (3, True)])
def test_alloc_keep_trims_on_host_ram_only(tight_device, monkeypatch, host_avail_gib, trims):
    monkeypatch.setattr(S, "_alloc_keep", lambda: True)
    monkeypatch.setattr(S, "_host_mem", lambda: (host_avail_gib * GiB, 124 * GiB))
    assert S.trim_alloc_cache() is trims and len(tight_device) == int(trims)


def test_device_rule_elsewhere_and_force(tight_device, monkeypatch):
    monkeypatch.setattr(S, "_host_mem", lambda: (60 * GiB, 124 * GiB))
    monkeypatch.setattr(S, "_alloc_keep", lambda: False)
    assert S.trim_alloc_cache() is True                                       # discrete / CUDA: the device rule, unchanged
    monkeypatch.setattr(S, "_alloc_keep", lambda: True)
    assert S.trim_alloc_cache(force=True) is True                             # force always trims
    assert S.trim_alloc_cache() is False
    assert len(tight_device) == 2


def test_host_mem_reads_meminfo():
    m = S._host_mem()
    assert m is None or (0 < m[0] <= m[1])


def test_alloc_keep_cached_cap(monkeypatch):
    """host RAM fine, but 12 GiB of cached-free blocks (> the 8 GiB cap): one trim; blocks a graph pool pins (cached stays) wait for another cap of growth"""
    calls, cached = [], [12 * GiB]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 50 * GiB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 50 * GiB + cached[0])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (1 * GiB, 124 * GiB))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    monkeypatch.setattr(S, "_alloc_keep", lambda: True)
    monkeypatch.setattr(S, "_host_mem", lambda: (60 * GiB, 124 * GiB))
    monkeypatch.setitem(S._TRIM, "floor", 0)
    assert S.trim_alloc_cache() is True and len(calls) == 1
    assert S.trim_alloc_cache() is False and len(calls) == 1          # still 12 GiB cached (pinned): floor = 20 GiB
    cached[0] = 21 * GiB
    assert S.trim_alloc_cache() is True and len(calls) == 2
    monkeypatch.setenv("KYOJIN_TRIM_CACHED_GIB", "0")
    cached[0] = 90 * GiB
    assert S.trim_alloc_cache() is False                              # off
    S._TRIM["floor"] = 0
