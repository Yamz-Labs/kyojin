"""Wiring tests (CPU, no Metal kernels executed): unseeded GPU pickers use ext.mlx.gumbel_sample for plain draws and spec
rejection; seeded / CPU / host rows keep the exact numpy-aligned inverse-CDF streams."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.ext.mlx import gumbel_sample as GS  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as RM  # noqa: E402
from kyojin_core.spec import sampler as RN  # noqa: E402


def _row(V=64, seed=0):
    return (np.random.default_rng(seed).standard_normal(V) * 2).astype(np.float32)


def test_unseeded_gpu_picker_uses_gumbel_sample_1row(monkeypatch):
    monkeypatch.setattr(RM, "_gpu_gumbel", lambda sp: sp.seed is None)
    calls = []

    def fake_sample_1row(lg, sp, key=None):
        calls.append((tuple(lg.shape), tuple(key)))
        return mx.array([int(key[0] & 7)], dtype=mx.uint32)

    monkeypatch.setattr(GS, "sample_1row", fake_sample_1row)
    d0 = RM.COUNTS["draws"]
    pk = RM.make_pick(Sampling(0.8, top_p=0.95))
    assert pk.gumbel is True and pk.host == 0
    x = mx.array(_row())
    a, b = pk(x), pk(mx.array(_row(seed=1)))
    assert isinstance(a, int) and a == (calls[0][1][0] & 7) and isinstance(b, int)
    assert len(calls) == 2 and calls[0][1] != calls[1][1]
    assert RM.COUNTS["draws"] - d0 == 2 and pk.host == 0


def test_picker_key_streams_are_32bit_pairs_and_six_column_rows(monkeypatch):
    monkeypatch.setattr(RM, "_gpu_gumbel", lambda sp: True)
    pk = RM.make_pick(Sampling(0.7))
    k1 = pk.next_key()
    assert len(k1) == 2 and all(0 <= int(v) < 2 ** 32 for v in k1)
    keys = pk.keys_for(range(4))
    assert keys.shape == (4, 6) and keys.dtype == np.uint32
    assert not keys[:, :4].any() and keys[:, 4:].any()
    assert np.array_equal(keys[[0, 1, 1]], pk.keys_for([0, 1, 1])) and k1 == tuple(keys[0, 4:])      # a key a position, the same until the text goes past it
    pk.took(2)
    assert np.array_equal(keys[2:], pk.keys_for(range(2)))
    pk.took(4)
    assert not np.array_equal(keys, pk.keys_for(range(4)))


def test_seeded_and_cpu_pickers_keep_exact_numpy_stream(monkeypatch):
    assert RM._gpu_gumbel(Sampling(0.7, seed=1)) is False       # the seed always selects the exact stream
    called = []
    monkeypatch.setattr(RM, "_gpu_gumbel", lambda sp: False)
    monkeypatch.setattr(GS, "sample_1row", lambda *a, **k: called.append(1))
    a = RM.make_pick(Sampling(0.7, top_p=0.9, seed=11))
    b = RN.make_pick(Sampling(0.7, top_p=0.9, seed=11))
    assert a.gumbel is False and called == []
    x = _row()
    assert a(mx.array(x)) == b(x)
    assert a.rng.random() == b.rng.random()                     # uniform streams stay aligned (the host rule shares pick.rng)


def test_fast_pick_falls_back_to_legacy_on_kernel_error(monkeypatch):
    monkeypatch.setattr(RM, "_gpu_gumbel", lambda sp: True)
    monkeypatch.setattr(GS, "sample_1row", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no kernel")))

    monkeypatch.setattr(RM, "target_probs", lambda *a, **k: mx.array([1.0], dtype=mx.float32))
    monkeypatch.setattr(RM, "sample_mx", lambda *a, **k: 13)
    pk = RM.make_pick(Sampling(0.7))
    d0 = RM.COUNTS["draws"]
    assert pk(mx.array(_row())) == 13 and pk.host == 0 and RM.COUNTS["draws"] - d0 == 1


def test_rejection_sample_uses_gumbel_reject_on_device(monkeypatch):
    seen = {}

    def fake_reject(logits, draft_ids, sp, keys):
        seen.update(shape=tuple(logits.shape), draft_ids=list(draft_ids),
                    keys_shape=tuple(np.asarray(keys).shape))
        R = len(draft_ids)
        return mx.array([[1, 5], [0, 99], [0, 77]], dtype=mx.uint32)[:R]

    monkeypatch.setattr(GS, "reject", fake_reject)
    pick = types.SimpleNamespace(gumbel=True, sp=Sampling(0.8), keys_for=lambda at: np.zeros((len(at), 6), dtype=np.uint32))
    v = types.SimpleNamespace(logits=[mx.array(np.zeros((3, 64), dtype=np.float32))])
    out = RM.SampledRows([pick]).tokens(v, [[10, 5, 6]], 0)  # next token 10, drafts 5 and 6
    assert out == [5, 99, 77]                                    # per-row target draws: accepted 5, reject 99, bonus 77
    assert seen == {"shape": (3, 64), "draft_ids": [5, 6, 0], "keys_shape": (3, 6)}


def test_rejection_sample_falls_back_for_host_rows_and_kernel_errors(monkeypatch):
    calls = []
    monkeypatch.setattr(RN, "host_row", lambda rows, drafts, pick, at=None: calls.append(len(drafts)) or [5, 42])
    pick = types.SimpleNamespace(gumbel=True, sp=Sampling(0.8), keys_for=lambda at: np.zeros((len(at), 6), dtype=np.uint32))
    vhost = types.SimpleNamespace(logits=[np.zeros((3, 16), dtype=np.float32)])
    assert RM.SampledRows([pick]).tokens(vhost, [[10, 5, 6]], 0) == [5, 42]   # host rows: the host rule
    assert calls == [2]
    monkeypatch.setattr(GS, "reject", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("kernel failed")))
    vdev = types.SimpleNamespace(logits=[mx.array(np.zeros((3, 16), dtype=np.float32))])
    assert RM.SampledRows([pick]).tokens(vdev, [[10, 5, 6]], 0) == [5, 42]   # device error: same fallback
    assert calls == [2, 2]
