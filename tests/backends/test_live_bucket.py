"""stepper.live_bucket: doubling by default; sub > 1 cuts each octave in equal steps, always >= n and <= the doubling bucket (CPU only)."""
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)


def test_live_bucket_doubling_and_sub():
    from kyojin_core.engine.scheduler import LIVE_MIN, live_bucket
    assert live_bucket(1) == LIVE_MIN == live_bucket(LIVE_MIN) and live_bucket(LIVE_MIN + 1) == 2 * LIVE_MIN
    assert live_bucket(8200) == 16384 and live_bucket(8200, 1) == 16384
    assert [live_bucket(n, 4) for n in (4097, 5120, 5121, 8192, 8193, 10240, 10241, 16384)] == [5120, 5120, 6144, 8192, 10240, 10240, 12288, 16384]
    for sub in (2, 4, 8):
        for n in range(1, 70000, 97):
            b = live_bucket(n, sub)
            assert n <= b <= live_bucket(n) and (b == LIVE_MIN or b % (LIVE_MIN // sub) == 0)
