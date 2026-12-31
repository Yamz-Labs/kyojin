# SPDX-License-Identifier: MIT
"""graph/token_guard: a logits row with no value above -inf (all NaN / -inf) never becomes token 0, on any sampling path."""
import numpy as np
import pytest

from kyojin_core.engine import pick as P
from kyojin_core.engine.request import Handle, Session
from kyojin_core.graph.token_guard import NON_FINITE_ERROR, NO_TOKEN, is_token, token_argmax
from kyojin_core.server.api import Sampling
from kyojin_core.spec import sampler as S

V = 9000                                        # above the Metal FAST_MIN_V: the 64-threadgroup draw
BAD = [float("nan"), float("-inf")]
LAWS = [Sampling(temperature=1.0, top_p=1.0, top_k=0), Sampling(temperature=1.0, top_p=0.9, top_k=0),
        Sampling(temperature=0.7, top_p=1.0, top_k=40), Sampling(temperature=1.0, top_p=1.0, top_k=0, min_p=0.05)]


class _Eng:
    def wake(self):
        pass


@pytest.mark.parametrize("tok", [NO_TOKEN, 0xFFFFFFFF])
def test_push_ends_the_reply_with_an_error(tok):
    s = Session(0, [1, 2], 4, Sampling(), frozenset(), Handle(_Eng()))
    assert s.push(tok) == "error" and s.error == NON_FINITE_ERROR
    assert s.n_gen == 0 and s.out == [] and s.handle.events.empty()


def test_is_token():
    assert is_token(0) and not is_token(NO_TOKEN) and not is_token(0xFFFFFFFF)


@pytest.mark.parametrize("bad", BAD)
def test_numpy_paths(bad):
    lg = np.full((2, 16), bad, dtype=np.float32)
    lg[1] = float("-inf")                      # a healthy row, all masked but one (a grammar's row)
    lg[1, 5] = 1.0
    assert token_argmax(lg).tolist() == [NO_TOKEN, 5]
    for sp in LAWS:
        rng = np.random.default_rng(0)
        assert S.sample_np(S.target_probs(lg[0], sp), rng) == NO_TOKEN
        assert S.host_row(lg[[0, 0]], [0], S.make_pick(sp)) == [NO_TOKEN]


@pytest.mark.parametrize("bad", BAD)
def test_torch_paths(bad):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import torch_sampler as TS
    lg = torch.full((2, 64), bad)
    lg[1] = float("-inf")                      # a healthy row, all masked but one (a grammar's row)
    lg[1, 5] = 1.0
    assert token_argmax(lg).tolist() == [NO_TOKEN, 5]
    assert P.pick_rows([None, None], [lg[0], lg[1]], S.target_probs, TS) == [NO_TOKEN, 5]
    for sp in LAWS:
        pk = S.make_pick(sp)
        assert pk(lg[0]) == NO_TOKEN
        assert P.pick_rows([pk, S.make_pick(sp)], [lg[0], lg[1]], S.target_probs, TS) == [NO_TOKEN, 5]
        assert S.target_row(lg, [0], pk, at=[0, 1]).tolist() == [NO_TOKEN, 5]
        assert S.target_row(lg, [0], pk).tolist()[0] == NO_TOKEN


@pytest.mark.parametrize("bad", BAD)
def test_mlx_paths(bad):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends import mlx_sampler as MS
    for v in (64, V):
        lg = mx.full((2, v), bad, dtype=mx.float16)
        lg[1] = float("-inf")
        lg[1, 5] = 1.0
        assert token_argmax(lg).tolist() == [NO_TOKEN, 5]
        for sp in LAWS:
            assert P.WaveSampler([sp, sp], S.target_probs, MS)(lg, [3, 3]).tolist() == [NO_TOKEN, 5]
            if not (hasattr(mx, "metal") and mx.metal.is_available()):
                continue
            from kyojin_core.ext.mlx import gumbel_sample as GS
            assert not is_token(int(GS.sample_1row(lg[0], sp, (1, 2)).item()))
            assert int(GS.sample_1row(lg[1], sp, (1, 2)).item()) == 5
            keys = np.arange(12, dtype=np.uint32)
            out = GS.reject(lg, [0, 0], sp, keys).tolist()
            assert not is_token(out[0][1]) and out[0][0] == 0 and out[1][1] == 5
            pk = S.make_pick(sp)
            assert not is_token(pk(lg[:1]))
            got = P.pick_rows([pk, S.make_pick(sp)], [lg[0], lg[1]], S.target_probs, MS)          # the kernel's token through the int32 cast
            assert got == [NO_TOKEN, 5]
