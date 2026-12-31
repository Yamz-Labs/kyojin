"""CPU-only: memory-probe piece cap, wall-clock budget and heavy-weights skip (no MLX needed)."""
import pytest

from kyojin_core.server import mlx_engine as ME
from kyojin_core.server import mlx_meta


def test_piece_cap():
    assert mlx_meta.probe_piece(8192) == mlx_meta.PROBE_PIECE_CAP == 1024
    assert mlx_meta.probe_piece(512) == 512
    assert mlx_meta.probe_piece(0) == 1


def test_clock_aborts():
    t = [0.0]
    c = mlx_meta.ProbeClock(20, now=lambda: t[0])
    c.check()
    t[0] = 19.9
    c.check()
    t[0] = 20.5
    with pytest.raises(mlx_meta.ProbeBudgetExceeded):
        c.check()
    t[0] = 1e9
    mlx_meta.ProbeClock(0, now=lambda: t[0]).check()          # 0 = unbounded


def test_skip_when_weights_heavy():
    gib = 2 ** 30
    assert mlx_meta.probe_skip_reason(175 * gib, 256 * gib)
    assert mlx_meta.probe_skip_reason(100 * gib, 256 * gib) is None
    assert mlx_meta.probe_skip_reason(None, 256 * gib) is None
