"""the pieces of the packed KV job that both sides (and both torch device families) read: H32, the TQ key tiers, the fp16 slice count"""
import pytest

from kyojin_core.kv import tq_format as F


def test_tiers_match_the_row_by_row_definition():
    for L in (1, 3, 4, 100, 300, 5000):
        for T in (1, 2, 8):
            for window in (0, 16, 256):
                S, T0 = F.tiers(L, T, 4, window)
                assert S == min(4, L)
                first = L - T                                   # position of the oldest query row
                assert T0 == (L if window == 0 else max(S, first - window + 1))


def test_packed_rotation_is_the_sylvester_h32():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from kyojin_core.ext.attn_fn import triton_paged as tp
    h = torch.ones(1, 1)
    while h.shape[0] < 32:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    assert torch.equal(tp._get_h32(torch.device("cpu")), (h / 32 ** 0.5).to(torch.float16))
