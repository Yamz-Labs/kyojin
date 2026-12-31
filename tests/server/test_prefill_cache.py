"""Dynamic MLX allocator-cache limit: 2 GiB during load + clear, temporary prefill raise, restore + clear."""
import pytest

from kyojin_core.engine import runtime_iface as RI
from kyojin_core.server import mlx_engine as ME
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta

G = 2 ** 30


class FakeMx:
    def __init__(self, active=170 * G, rec=240 * G):
        self.lim = None
        self.calls = []
        self.clears = 0
        self._active = active
        self._rec = rec
        RI._REGISTRY["mlx"] = self                 # the engine reaches the allocator through the runtime hooks

    def device_info(self):
        return {"max_recommended_working_set_size": self._rec}

    def active_bytes(self):
        return self._active

    def set_cache_limit(self, n):
        prev = self.lim or 0
        self.lim = int(n)
        self.calls.append(int(n))
        return prev

    def empty_cache(self):
        self.clears += 1


@pytest.fixture(autouse=True)
def reset_cache_globals(monkeypatch):
    monkeypatch.setitem(RI._REGISTRY, "mlx", None)
    monkeypatch.setattr(mlx_memory, "BASELINE", [None])        # a real load earlier in the run leaves this machine's own readings here, and the
    monkeypatch.setattr(mlx_memory, "PIECE", [0, 0])           # idle limit was then planned from them instead of the faked wired bytes
    mlx_memory.CACHE_GOV.clear()
    old_limit = mlx_memory.CACHE_LIMIT
    old_info = dict(mlx_meta.CACHE_INFO)
    yield
    mlx_memory.CACHE_GOV.clear()
    mlx_memory.CACHE_LIMIT = old_limit
    mlx_meta.CACHE_INFO.clear()
    mlx_meta.CACHE_INFO.update(old_info)


def test_load_cache_is_two_gib_independent_of_env(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_CACHE_GB", "8")
    fx = FakeMx()
    mlx_meta.begin_load_cache(fx)
    assert fx.lim == 2 * G
    assert fx.clears == 0
    mlx_meta.end_load_cache(fx)
    assert fx.clears == 1


def test_prefill_scope_raises_from_two_to_eight_and_restores(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_CACHE_GB", "2")
    fx = FakeMx()
    assert mlx_memory.apply_cache_after_load(fx, log=lambda *a: None, ctx_tokens=65536) == 2 * G
    assert fx.lim == 2 * G
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 29 * G)
    fx.calls.clear()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim == 8 * G
        assert fx.calls == [8 * G]
    assert fx.lim == 2 * G
    assert fx.calls == [8 * G, 2 * G]
    assert fx.clears == 1


def test_prefill_cache_follows_free_headroom(monkeypatch):
    mlx_memory.CACHE_LIMIT = 2 * G
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 8 * G)
    fx = FakeMx()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim == 4 * G                       # free - 4 GiB margin
    assert fx.lim == 2 * G


def test_prefill_cache_stays_low_without_headroom(monkeypatch):
    mlx_memory.CACHE_LIMIT = 2 * G
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 5 * G)   # free - margin < idle
    fx = FakeMx()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim is None                         # never even set
    assert fx.lim is None and fx.calls == [] and fx.clears == 0


def test_prefill_cache_stays_low_in_long_context(monkeypatch):
    mlx_memory.CACHE_LIMIT = 2 * G
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 29 * G)
    fx = FakeMx()
    with mlx_memory.prefill_cache_scope(fx, mlx_meta.CACHE_LONGCTX_TOKENS + 1):
        assert fx.lim is None
    assert fx.lim is None


def test_prefill_cache_never_lowers_a_larger_idle_limit(monkeypatch):
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    fx = FakeMx(active=40 * G)
    assert mlx_memory.apply_cache_after_load(fx, log=lambda *a: None, ctx_tokens=65536) == 16 * G
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 29 * G)
    fx.calls.clear()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim == 16 * G
    assert fx.calls == [] and fx.clears == 0


def test_large_model_idle_cache_scales_with_free_ram(monkeypatch):
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    fx = FakeMx(active=170 * G, rec=240 * G)                          # 70 GiB free after load -> top of the 2-8 GiB scale
    assert mlx_memory.apply_cache_after_load(fx, log=lambda *a: None, ctx_tokens=65536) == 8 * G
    assert mlx_meta.CACHE_INFO["cache_rule"] == "large model default 8 GiB idle (free-RAM scaled, 2-8 GiB)"


def test_large_model_defaults_to_two_gib_idle_and_prefill_raises(monkeypatch):
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    fx = FakeMx(active=170 * G, rec=180 * G)                          # 10 GiB free after load -> no headroom for more than 2 GiB
    assert mlx_memory.apply_cache_after_load(fx, log=lambda *a: None, ctx_tokens=65536) == 2 * G
    assert mlx_meta.CACHE_INFO["cache_rule"] == "large model default 2 GiB idle (free-RAM scaled, 2-8 GiB)"
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 29 * G)
    fx.calls.clear()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim == 8 * G
        assert fx.calls == [8 * G]
    assert fx.lim == 2 * G
    assert fx.calls == [8 * G, 2 * G]
    assert fx.clears == 1


def test_prefill_cache_respects_cache_gov_floor(monkeypatch):
    mlx_memory.CACHE_LIMIT = 2 * G
    mlx_memory.CACHE_GOV.update(base=16 * G, floor=2 * G, rec=240 * G, cur=2 * G)
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: 29 * G)
    fx = FakeMx()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim is None
    assert fx.lim is None


def test_prefill_cache_unknown_free_keeps_idle_limit(monkeypatch):
    mlx_memory.CACHE_LIMIT = 2 * G
    monkeypatch.setattr(mlx_memory, "free_unified_bytes", lambda mx=None: None)
    fx = FakeMx()
    with mlx_memory.prefill_cache_scope(fx, 8192):
        assert fx.lim is None
    assert fx.lim is None


class WiredMx(FakeMx):
    def cache_bytes(self):
        return 0


@pytest.mark.parametrize("wired, want", [(225 * G, 2 * G),          # weights + OS fill the RAM: the idle cache keeps only the load's own
                                         (130 * G, 8 * G)])         # room beside them: the automatic limit as before
def test_idle_cache_stays_under_the_wired_ceiling(monkeypatch, wired, want):
    monkeypatch.delenv("KYOJIN_MLX_CACHE_GB", raising=False)
    monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: wired)
    monkeypatch.setattr(mlx_memory, "_ram_bytes", lambda: 256 * G)
    fx = WiredMx(active=198 * G, rec=243 * G)
    assert mlx_memory.apply_cache_after_load(fx, log=lambda *a: None, ctx_tokens=65536) == want
    assert fx.lim == want
    assert mlx_memory.CACHE_GOV["base"] == mlx_memory.CACHE_GOV["cur"] == want
    assert mlx_memory.CACHE_GOV["floor"] <= want


def test_an_explicit_cache_limit_is_not_bounded(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_CACHE_GB", "8")
    monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: 225 * G)
    fx = WiredMx(active=198 * G, rec=243 * G)
    assert mlx_memory.apply_cache_after_load(fx, log=lambda *a: None, ctx_tokens=65536) == 8 * G
