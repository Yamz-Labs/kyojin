import pytest


@pytest.fixture(autouse=True)
def _mlx_alternating_ticks(monkeypatch):
    """the MLX fake-stepper traces here pin the alternating prefill / decode ticks; the mixed step has its own test (test_mlx_batch_mixed.py)"""
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", "0")


@pytest.fixture(autouse=True)
def _no_listen_preflight(monkeypatch):
    """the tests here run main() in process and stop before it listens: its port check must not depend on the ports of this machine
    (8080 busy, a low --port); the check has its own test (tests/test_ux.py)"""
    from kyojin_core.server import http
    monkeypatch.setattr(http, "listen_error", lambda host, port: None)
