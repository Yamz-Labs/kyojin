"""backends.mlx_buffers: the MLX command-buffer size env for serving (set before mlx.core is imported)."""
from kyojin_core.backends import mlx_buffers as MB

BIG, SMALL = 64 * 2 ** 30, 16 * 2 ** 30


def test_default_sets_100_ops_200_mb_on_a_large_machine():
    env = {}
    assert MB.apply(env, ram=BIG)
    assert env == {"MLX_MAX_OPS_PER_BUFFER": "100", "MLX_MAX_MB_PER_BUFFER": "200"}


def test_explicit_mlx_values_win():
    env = {"MLX_MAX_OPS_PER_BUFFER": "50", "MLX_MAX_MB_PER_BUFFER": "50"}
    MB.apply(env, ram=BIG)
    assert env["MLX_MAX_OPS_PER_BUFFER"] == "50" and env["MLX_MAX_MB_PER_BUFFER"] == "50"


def test_small_machine_keeps_mlx_defaults():
    env = {}
    assert not MB.apply(env, ram=SMALL) and env == {}



