# SPDX-License-Identifier: MIT
"""The register decode of the packed KV (ext/mlx/tq._DIR_SRC): same attention as the score path over the dequantized pool and as the plain kernel, at
every width, with a sink, tile edges, empty splits and several query rows; and the shapes the plan gives it."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import tq as Q  # noqa: E402
from kyojin_core.kv import packed_plan as PP  # noqa: E402


def _rows(r, *s):
    return mx.array(r.standard_normal(s).astype(np.float32)).astype(mx.float16)


@pytest.mark.parametrize("kb,vb,d,hq,hk,T,sink,n", [(4, 4, 128, 8, 2, 1, 4, 700), (5, 5, 128, 8, 2, 1, 0, 673), (6, 6, 128, 4, 4, 1, 4, 1000), (6, 4, 128, 8, 2, 1, 4, 353),
                                                    (4, 5, 128, 12, 2, 2, 4, 641), (6, 6, 128, 8, 2, 4, 40, 700), (4, 4, 256, 16, 2, 2, 4, 500), (5, 6, 256, 4, 2, 3, 0, 900)])
def test_direct_equals_the_score_path(monkeypatch, kb, vb, d, hq, hk, T, sink, n):
    mx.set_default_device(mx.gpu)                                            # tests/mlx/conftest.py pins the CPU and restores it after the test
    if not Q._nax_ok():
        pytest.skip("needs the matrix units")
    r = np.random.default_rng(3)
    c = Q.TQKVCache(kb, vb, sink, 64)
    c.update_and_fetch(_rows(r, 1, hk, n, d), _rows(r, 1, hk, n, d))
    q = _rows(r, 1, hq, T, d) * 4.0                                          # a peaked softmax: the running maximum moves between blocks
    seen, plan = [], PP.tq_decode_plan
    monkeypatch.setattr(PP, "tq_decode_plan", lambda *a, **k: seen.append(plan(*a, **k)) or seen[-1])
    monkeypatch.setattr(Q, "DIRECT_MIN", 1 << 30), monkeypatch.setattr(Q, "ROWS_MIN", 1 << 30)
    plain = c._decode(q, d ** -0.5)
    monkeypatch.setattr(Q, "DIRECT_MIN", 1), monkeypatch.setattr(Q, "ROWS_MIN", 1)
    direct = c._decode(q, d ** -0.5)
    assert [p["mode"] for p in seen] == ["plain", "direct"]
    ref = np.array(c.scored(q, d ** -0.5).astype(mx.float32))
    for y in (plain, direct):
        assert np.abs(np.array(y.astype(mx.float32)) - ref).max() <= 6e-3 * np.abs(ref).max()


def test_shapes_of_the_register_decode():
    mode = lambda hq, hk, T, d, n, kb=4, ok=True, **k: PP.tq_decode_plan(hq, hk, T, d, n, 4, 256, kb, kb, **{"rows_min": 2048, "matrix_ok": ok, "direct_min": 6144, **k})["mode"]
    assert mode(32, 8, 1, 128, 8192) == mode(32, 8, 4, 128, 8192, 6) == mode(16, 2, 2, 256, 8192) == "direct"
    assert mode(32, 8, 1, 128, 2048) == mode(32, 8, 1, 128, 8192, ok=False) == mode(16, 2, 1, 256, 8192) == mode(8, 4, 1, 64, 8192) == "plain"
    assert mode(16, 2, 2, 256, 8192, 6) == mode(32, 8, 8, 128, 8192) == mode(8, 4, 2, 64, 8192) == "matrix"      # threadgroup memory; more than 16 rows; half a code group per lane
