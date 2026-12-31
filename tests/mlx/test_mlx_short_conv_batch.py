"""short_conv_batch on Metal: one launch reads every session's own history; rows, histories and rewind rows have the bits of one short_conv per session:
static and dynamic taps, two streams of one state, 1 and 3 rows, more sessions than one launch binds, one leaving and one joining."""
import io

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402

C, HEADS, K = 384, 2, 4


@pytest.fixture(autouse=True)
def _gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def _g(r, *s, dt=mx.float16):
    return mx.array(r.standard_normal(s).astype(np.float32)).astype(dt)


def _case(r, dynamic, dt=mx.float16):
    kw = dict(k=K, channels=2 * C, dynamic=dynamic, heads=HEADS)
    taps = {off: _g(r, C, K) for off in (0, C)}
    ins = lambda n: (_g(r, n, C, dt=dt),) + ((_g(r, n, HEADS * K),) if dynamic else ())                    # noqa: E731
    return kw, taps, ins


def _pair(be, kw, taps, ins, warm):
    a, b = (new_state_fixed(64)("c", {"kind": "conv", "channels": 2 * C}) for _ in range(2))
    for off in taps:
        for _ in range(warm):
            x = ins(1)
            for st in (a, b):
                mx.eval(be.short_conv(*x, state=st, off=off, taps=taps[off], **kw))
    return a, b


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("rows", [1, 3])
@pytest.mark.parametrize("n", [3, 18])
def test_one_launch_has_the_bits_of_one_call_per_session(n, rows, dynamic):
    r, be = np.random.default_rng(6), MLXBackend()
    kw, taps, ins = _case(r, dynamic)
    S = [_pair(be, kw, taps, ins, i % 6) for i in range(n)]                          # 0 .. 5 rows of history
    for turn in range(3):
        if turn == 1:
            S.pop(1)
        if turn == 2:
            S.append(_pair(be, kw, taps, ins, 2))
        N = len(S)
        for off in taps:
            x = ins(N * rows)
            got = be.short_conv_batch(*x, states=[b for _, b in S], rows=rows, off=off, taps=taps[off], **kw)
            want = mx.concatenate([be.short_conv(*(t[i * rows:(i + 1) * rows] for t in x), state=a, off=off, taps=taps[off], **kw) for i, (a, _) in enumerate(S)], 0)
            np.testing.assert_array_equal(np.array(got), np.array(want))
        for a, b in S:
            assert sorted(a) == sorted(b)
            for key in a:
                np.testing.assert_array_equal(np.array(a[key]), np.array(b[key]), err_msg=key)


def test_eight_sessions_send_the_launches_of_two():
    r, be, count = np.random.default_rng(0), MLXBackend(), {}
    kw, taps, ins = _case(r, False)
    for n in (2, 8):
        S = [_pair(be, kw, taps, ins, 2)[1] for _ in range(n)]
        y = be.short_conv_batch(*ins(n), states=S, rows=1, off=0, taps=taps[0], **kw)
        f = io.StringIO()
        mx.export_to_dot(f, y, *[s["h0"] for s in S])
        count[n] = f.getvalue().count("CustomKernel")
    assert count[2] == count[8] == 1, count


def test_histories_of_two_dtypes_run_one_by_one():
    r, be = np.random.default_rng(0), MLXBackend()
    kw, taps, ins = _case(r, False)
    _, _, wide = _case(r, False, mx.float32)
    S = [_pair(be, kw, taps, i, 1)[0] for i in (ins, wide)]
    assert be.short_conv_batch(*ins(2), states=S, rows=1, off=0, taps=taps[0], **kw) is None
