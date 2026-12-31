# SPDX-License-Identifier: MIT
"""Ragged mixed batch (decode rows next to prompt slices of different lengths) through the per-session block path of run_batch_mx on the real MLA-DSA
attention (window-only + compressed layers, small window): every lane's rows equal the same lane run alone through the ordinary chunked / decode path."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
sys.path.insert(0, os.path.dirname(__file__))

from test_mla_dsa_batch_prefill import _make_cfg, _make_weights  # noqa: E402

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.engine.decode_plan import compute_seg_offsets  # noqa: E402
from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache, MlaDsaState, MlxAttnMlaDsa  # noqa: E402

WIN = 8
RATIOS = [4, 0, 1, 1]            # encoder half (compressed + window-only) | decoder half (CED layout: midpoint 2, ratio 1)
D = 256


@pytest.fixture(params=["cpu", "gpu"])
def dev(request):
    if request.param == "gpu" and not mx.metal.is_available():
        pytest.skip("needs Metal")
    prev = mx.default_device()
    mx.set_default_device(mx.cpu if request.param == "cpu" else mx.gpu)
    yield request.param
    mx.set_default_device(prev)


def _cfg():
    c = _make_cfg()
    c.update(sliding_window=WIN, compress_ratios=list(RATIOS), kv_source_layer_ids=[0, 2], index_source_layer_ids=[0, 2], index_topk=4,
             num_hidden_layers=len(RATIOS))
    return c


def _layer_kw(cfg, i):
    kw, _ = _make_weights(cfg, 100 + i)
    r = RATIOS[i]
    kw["ratio"] = int(bool(r))
    if not r or i == 3:
        for k in [k for k in kw if k.startswith(("compressor", "indexer"))]:
            kw.pop(k)
    return kw


def _lane(cfg):
    cache = MlaDsaCache(len(RATIOS), RATIOS, WIN)
    sts = []
    for i in range(len(RATIOS)):
        s = MlaDsaState.__new__(MlaDsaState)
        s.spec, s.layer, s.n, s.attn, s.cache = {"mla_dsa": cfg, "layer": i}, i, 0, None, cache
        sts.append(s)
    return sts


def _alone(be, kws, sts, x):
    for i, kw in enumerate(kws):
        x = be.attn_mla_dsa(x, mx.arange(x.shape[0]), **kw, state=sts[i])
    return x


def _mixed(be, kws, lanes, xs):
    from kyojin_core.graph.batch import split_node
    """one ragged step: the lanes' row slices through graph.batch.split_node, layer after layer"""
    seg = [int(x.shape[0]) for x in xs]
    offs, NR = compute_seg_offsets(seg)
    pos = mx.arange(NR, dtype=mx.int32)
    cur = mx.concatenate(xs, axis=0)
    for i, kw in enumerate(kws):
        be._multi_lane = True                                  # what the walker sets around the per-session calls of an uncut pass
        cur = mx.concatenate(split_node(be, "attn_mla_dsa", [cur, pos], kw, list(zip(offs[:-1], offs[1:])), NR, pos, [ln[i] for ln in lanes]), axis=0)
        be._multi_lane = False
    return [cur[offs[k]:offs[k + 1]] for k in range(len(xs))]


@pytest.mark.parametrize("rounds", [
    # (lane, rows) per round; lane 3 is prefilled alone first (decode lane at position 21)
    [[20, 8, 5, 1], [1, 11, 13, 1], [3, 1, 1, 1]],
    [[5, 21, 8, 1], [9, 1, 20, 1], [1, 8, 1, 1]],
    [[70, 8, 5, 1], [1, 90, 13, 1], [3, 1, 70, 1], [1, 1, 1, 1]],
])
def test_ragged_mixed_equals_lane_alone(dev, rounds):
    cfg = _cfg()
    be = MlxAttnMlaDsa()
    kws = [_layer_kw(cfg, i) for i in range(len(RATIOS))]
    rng = np.random.default_rng(5)

    def rows(n):
        return mx.array((rng.standard_normal((n, D)) * 0.2).astype(np.float16))

    from kyojin_core.engine import ced as CED
    assert CED.ON and CED.plan(cfg) is not None                            # the production default: CED is live for this layout
    nl = len(rounds[0])
    ref, bat = [_lane(cfg) for _ in range(nl)], [_lane(cfg) for _ in range(nl)]
    pre = rows(75)                                                        # the last lane is a running decoder (75 rows read)
    _alone(be, kws, ref[-1], pre)
    _alone(be, kws, bat[-1], pre)
    for rd in rounds:
        xs = [rows(n) for n in rd]
        CED.set_on(False)                                                   # the exact ordinary path is the reference
        try:
            want = [_alone(be, kws, ref[k], xs[k]) for k in range(nl)]
        finally:
            CED.set_on(True)
        got = _mixed(be, kws, bat, xs)
        mx.eval(*want, *got)
        for k in range(nl):
            assert got[k].shape == want[k].shape
            assert np.allclose(np.array(got[k], dtype=np.float32), np.array(want[k], dtype=np.float32), atol=1e-3, rtol=1e-3), (k, rd)


class _ResBE(MlxAttnMlaDsa):
    def add(self, x, a):
        return (x[-a.shape[0]:] if a.shape[0] != x.shape[0] else x) + a          # the solo CED residual: the stream keeps the branch's tail rows


def _graph_run(be, kws, lanes, xs, head):
    """one ragged run_batch_mx forward over the lanes (attn + residual per layer); returns (per-lane output rows, head rows seen by the last node)"""
    seen = {}
    nodes = []
    for i, kw in enumerate(kws):
        nodes.append(SimpleNamespace(id=f"a{i}", block="attn_mla_dsa", params=kw, weights={}, ins=[f"x{i}", "pos"], outs=[f"a{i}"], state=f"kv{i}"))
        nodes.append(SimpleNamespace(id=f"r{i}", block="add", params={}, weights={}, ins=[f"x{i}", f"a{i}"], outs=[f"x{i + 1}"], state=None))
    g = SimpleNamespace(nodes=nodes, outputs=[f"x{len(kws)}"])
    ex_of = lambda ln: SimpleNamespace(g=g, be=be, w=lambda n: None, _wplan=None, _prog=None, patch=None, _node_aware=False, capture=None,
                                       hook=lambda n, vals: seen.update(head=vals.get("head_rows")), state={f"kv{i}": ln[i] for i in range(len(kws))},
                                       _submitter=lambda every=0: None)
    execs = [ex_of(ln) for ln in lanes]
    seg = [int(x.shape[0]) for x in xs]
    offs0, NR = compute_seg_offsets(seg)
    h = mx.array([offs0[k + 1] - 1 for k in range(len(xs))], dtype=mx.int32) if head == "ends" else head
    caps: dict = {}
    toks = list(range(NR))
    out = BD.run_batch_mx([SimpleNamespace(ex=e) for e in execs], toks, list(range(NR)), None, caps=caps, inputs={"x0": mx.concatenate(xs, axis=0)},
                          out=f"x{len(kws)}", head=h, seg_lens=seg)
    offs, _ = compute_seg_offsets(caps.get("__seg__", seg))
    return [out[offs[k]:offs[k + 1]] for k in range(len(xs))], seen.get("head"), offs


def _solo(be, kws, sts, x):
    for i, kw in enumerate(kws):
        x = be.add(x, be.attn_mla_dsa(x, mx.arange(x.shape[0]), **kw, state=sts[i]))
    return x


@pytest.mark.parametrize("head", ["last", "ends"])
@pytest.mark.parametrize("rounds", [
    [[20, 8, 5, 1], [1, 11, 13, 1], [3, 1, 1, 1]],
    [[5, 21, 8, 1], [9, 1, 20, 1], [1, 8, 1, 1]],
    [[70, 8, 5, 1], [1, 90, 13, 1], [3, 1, 70, 1], [1, 1, 1, 1]],
    [[40, 40, 40, 1], [16, 9, 17, 1]],
])
def test_ragged_ced_per_lane_equals_solo_ced(dev, rounds, head):
    """each lane of a multi-lane forward is cut to its CED tail alone: its rows equal the same lane run solo through the CED path (decode rows never cut)"""
    from kyojin_core.engine import ced as CED
    cfg = _cfg()
    be = _ResBE()
    kws = [_layer_kw(cfg, i) for i in range(len(RATIOS))]
    rng = np.random.default_rng(7)
    rows = lambda n: mx.array((rng.standard_normal((n, D)) * 0.2).astype(np.float16))
    assert CED.ON and CED.plan(cfg) is not None
    nl = len(rounds[0])
    ref, bat = [_lane(cfg) for _ in range(nl)], [_lane(cfg) for _ in range(nl)]
    pre = rows(75)
    _solo(be, kws, ref[-1], pre)
    _solo(be, kws, bat[-1], pre)
    cut_seen = False
    for rd in rounds:
        xs = [rows(n) for n in rd]
        want = [_solo(be, kws, ref[k], xs[k]) for k in range(nl)]
        got, hd, offs = _graph_run(be, kws, bat, xs, head)
        mx.eval(*want, *got)
        for k in range(nl):
            cut_seen |= got[k].shape[0] < rd[k]
            assert got[k].shape == want[k].shape, (k, rd)
            assert np.allclose(np.array(got[k], dtype=np.float32), np.array(want[k], dtype=np.float32), atol=1e-3, rtol=1e-3), (k, rd)
            assert rd[k] > WIN or got[k].shape[0] == rd[k]                    # short slices and decode rows are not cut
        if head == "ends":
            assert hd.tolist() == [offs[k + 1] - 1 for k in range(nl)]       # head rows follow the cut segments
        assert [bat[k][0].n for k in range(nl)] == [ref[k][0].n for k in range(nl)]
    assert cut_seen
