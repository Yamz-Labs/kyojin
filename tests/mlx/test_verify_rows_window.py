# SPDX-License-Identifier: MIT
"""verify rows over a position-indexed store: a sliding window reads only its span of keys, up to STEP_ROWS rows trace, both = the reference"""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks, _GqaKern  # noqa: E402
from kyojin_core.backends.mlx_mla import FixedMlaKV  # noqa: E402
from kyojin_core.graph.mla_state import STEP_ROWS  # noqa: E402
from kyojin_core.kv import window_policy as WP  # noqa: E402

H, KV, D, CAP, W = 8, 2, 64, 1024, 64


def _call(st, T, pos, seed, window):
    mx.random.seed(seed)
    q, k, v = (mx.random.normal((T, n * D)).astype(mx.float16) for n in (H, KV, KV))
    be = object.__new__(GqaGdnBlocks)
    return be.attn_gqa(q, k, v, pos, n_head=H, n_kv=KV, head_dim=D, window=window, state=st)


def _store(n):
    st = FixedMlaKV(CAP)
    for i in range(0, n, 256):
        T = min(256, n - i)
        mx.eval(_call(st, T, mx.arange(i, i + T), i, W))
    return st


@pytest.mark.parametrize("n", [3, 60, 500, CAP - 32])      # span clipped at the first key, inside, at the end of the store
@pytest.mark.parametrize("T", [1, 8, 9, 16, 32])
def test_the_span_equals_the_whole_store(n, T, monkeypatch):
    st, whole = _store(n), _store(n)
    cuts, real = [], _GqaKern.key_span
    monkeypatch.setattr(_GqaKern, "key_span", staticmethod(lambda x, lo, m: cuts.append(m) or real(x, lo, m)))
    pos = mx.arange(n, n + T)
    got = _call(st, T, pos, 7, W)
    mx.eval(got)
    assert cuts == ([WP.span_keys(W, T)] * 2 if T > 1 else [])      # one row: the live-length kernel starts at the window's first key itself
    monkeypatch.setattr(_GqaKern, "key_span", None)
    ref = _call(whole, T, pos, 7, W)
    assert float(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()) < 2e-3


@pytest.mark.parametrize("window", [0, W])
@pytest.mark.parametrize("T", [8, 9, STEP_ROWS])
def test_verify_rows_trace(T, window):
    st, ref = _store(100), _store(100)
    f = mx.compile(lambda p: _call(st, T, p, 3, window), inputs=st, outputs=st)
    got = f(mx.arange(100, 100 + T))
    want = _call(ref, T, mx.arange(100, 100 + T), 3, window)
    assert float(mx.abs(got.astype(mx.float32) - want.astype(mx.float32)).max()) < 2e-3
