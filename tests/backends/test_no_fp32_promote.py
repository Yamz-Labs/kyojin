"""hy4: capacity growth never doubles past max_ctx; the engram residual keeps the stream dtype."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.cuda import graph_decode as gd


def test_grow_state_capped_at_max_ctx():
    mc = 65536
    st = {"k": torch.zeros(mc + 16, 8, dtype=torch.float16), "n": 5, "max_ctx": mc}
    gd._grow_state(st, 5, mc + 20)
    assert st["k"].shape[0] == mc + 256            # past the planning context: whole pages, the rows admission bills (lane_cap), not 2x
    st2 = {"k": torch.zeros(1000, 8, dtype=torch.float16), "n": 5, "max_ctx": mc}
    gd._grow_state(st2, 5, 1001)
    assert st2["k"].shape[0] == 2000 and st2["k"].dtype == torch.float16
    st3 = {"k": torch.zeros(mc // 2 + 10, 8, dtype=torch.float16), "n": 5, "max_ctx": mc}
    gd._grow_state(st3, 5, mc // 2 + 11)
    assert st3["k"].shape[0] == mc + 16            # doubling clipped to max_ctx + 16, not 2x


def test_grow_state_without_max_ctx_doubles():
    st = {"k": torch.zeros(100, 4), "n": 3}
    gd._grow_state(st, 3, 101)
    assert st["k"].shape[0] == 200


def test_engram_tail_casts_to_stream_dtype():
    from kyojin_core.graph import mixer_math
    from kyojin_core.graph.ops import get_ops
    x = torch.ones(2, 3, 8, dtype=torch.float16)
    w = torch.ones(3, 8)
    y = mixer_math.engram_mix(get_ops("torch"), x, torch.ones(2, 32), kv_b=w.new_zeros(4, 8), gate=w, hc_scale=w[:, :1], pre_gamma=w[0],
                              valid=torch.ones(2, 1), hc=3, eps=1e-6)
    assert y.dtype == torch.float16
