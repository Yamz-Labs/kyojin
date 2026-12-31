"""CPU-only: auto idle-cache rule for large models (no MLX needed beyond importing the engine module)."""
from kyojin_core.server import mlx_engine as me
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta

G = 2 ** 30


def test_low_free_ram_keeps_2gib():
    assert mlx_meta.large_model_cache_bytes(0) == 2 * G
    assert mlx_meta.large_model_cache_bytes(10 * G) == 2 * G
    assert mlx_meta.large_model_cache_bytes(21 * G) == 2 * G  # 21-5 < 20 headroom


def test_ample_free_ram_scales_to_6_8gib():
    assert 6 * G <= mlx_meta.large_model_cache_bytes(30 * G) <= 8 * G
    assert mlx_meta.large_model_cache_bytes(400 * G) == 8 * G


def test_explicit_env_wins(monkeypatch):
    class MX:
        def __init__(s): s.lim = None
        def device_info(s): return {"max_recommended_working_set_size": 240 * G}
        def active_bytes(s): return 200 * G
        def set_cache_limit(s, v): s.lim = v; return 0
    monkeypatch.setattr(mlx_memory, "cache_limit_bytes", lambda: 3 * G)
    monkeypatch.setattr(me._flags, "value", lambda k, *a, **kw: "3" if k == "mlx_cache_gb" else None)
    mx = MX()
    from kyojin_core.engine import runtime_iface as RI
    monkeypatch.setitem(RI._REGISTRY, "mlx", mx)
    assert mlx_memory.apply_cache_after_load(mx, log=lambda *_: None) == 3 * G
    assert mx.lim == 3 * G
    monkeypatch.setattr(me._flags, "value", lambda k, *a, **kw: None)
    mlx_memory.apply_cache_after_load(mx, log=lambda *_: None)
    assert mx.lim == 8 * G
