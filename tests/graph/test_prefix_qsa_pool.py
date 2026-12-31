# SPDX-License-Identifier: MIT
"""Prefix reuse on a hybrid pool whose full-attention layer is fed by a QSA indexer (qwen4_exp / flashnext shape): GDN recurrent slots + a row-counter KV + the
block-pooled indexer state. Tiny random model on TorchRef (CPU); every reuse path must equal a fresh full prefill, and the indexer's row counter must follow the KV's."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_ref as TR  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.graph.spec import Node  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from tests.graph.test_prefix_snapshot import D, QCFG, V, _qweights, _toks  # noqa: E402

IH, IHD, RATIO, BUDGET = 2, 8, 4, 4


def _weights():
    base = _qweights()
    g = torch.Generator().manual_seed(7)
    extra = {"layers.3.attn.indexer.qk.weight": torch.randn(IH * IHD + IHD, D, generator=g) * 0.3,
             "layers.3.attn.indexer.q_norm.weight": torch.zeros(IHD), "layers.3.attn.indexer.k_norm.weight": torch.zeros(IHD)}
    return lambda n: extra[n] if n in extra else base(n)


def _graph():
    g = build(QCFG, None)
    g.states["qsa3"] = {"kind": "qsa"}
    i = next(k for k, n in enumerate(g.nodes) if n.id == "l3.attn")
    qsa = Node("l3.qsa", "qsa_indexer", ("l3.x", "pos"), ("l3.allow",),
               {"n_head": IH, "head_dim": IHD, "budget": BUDGET, "compress_ratio": RATIO, "rope_dim": 4, "rope_base": 1e4, "eps": 1e-6},
               {"qk": "layers.3.attn.indexer.qk.weight", "q_norm": "layers.3.attn.indexer.q_norm.weight", "k_norm": "layers.3.attn.indexer.k_norm.weight"}, "qsa3")
    att = g.nodes[i]
    g.nodes[i] = Node(att.id, att.block, (*att.ins, "l3.allow"), att.outs, att.params, att.weights, att.state, att.tags)
    g.nodes.insert(i, qsa)
    return g


def _pool(chunk=16):
    return SessionPool(_graph(), TorchRef(), _weights(), new_state, max_ctx=512, max_sessions=1, chunk=chunk)


def _run(pool, sid, ids, n=6):
    lg = pool.prefill(sid, ids)
    out = [int(lg.argmax())]
    for _ in range(n):
        out.append(int(pool.decode_round({sid: out[-1]})[sid].argmax()))
    return out


def _counters(pool, sid):
    st = pool.sess[sid]["ex"].state
    return int(st["kv3"]["k"].shape[0]), int(st["qsa3"]["n"])


def test_the_indexer_counter_follows_the_kv_after_a_full_prefill():
    p = _pool()
    s = p.open()
    p.prefill(s, _toks(60, 1))
    assert _counters(p, s) == (60, 60)


@pytest.mark.parametrize("cut", [40, 44])
def test_reuse_at_a_marked_cut_equals_a_full_prefill(cut):
    a = _toks(90, 2)
    p = _pool()
    s = p.open()
    p.prefill(s, a[:cut])
    assert SI.mark_prefix(p.sess[s], a[:cut], lead=True) > 0
    out = _run(p, s, a[cut:], 6)
    fed = (a + out)[:p.sess[s]["pos"]]
    b = a[:cut + 3] + _toks(20, 3)                                             # shares only a leading part of the kept prompt
    n = p.reuse_prefix(s, b, fed)
    assert n == cut, n
    assert _counters(p, s) == (cut, cut)
    got = _run(p, s, b[n:], 6)
    assert _counters(p, s)[0] == _counters(p, s)[1] == len(b) + 6
    ref = _pool()
    assert got == _run(ref, ref.open(), b, 6)


def _mixed(p, plan):
    """plan = [(sid, ids, want)]: one step_mixed forward"""
    return p.step_mixed(plan)


def test_clone_then_mixed_slices_keep_the_indexer_on_the_kv():
    a = _toks(100, 5)
    p = SessionPool(_graph(), TorchRef(), _weights(), new_state, max_ctx=512, max_sessions=8, chunk=16)
    s = p.open()
    p.prefill(s, a[:64])
    assert SI.mark_prefix(p.sess[s], a[:64], lead=True) > 0
    p.prefill(s, a[64:90])
    SI.mark_prefix(p.sess[s], a[:90])
    fed = a[:90]
    for cut in (64, 90, 70):
        b = a[:cut + 3] + _toks(25, 9 + cut)
        d = p.open()
        n = p.clone_prefix(s, d, b, fed)
        assert n > 0, (cut, n)
        assert _counters(p, d) == (n, n), (cut, n, _counters(p, d))
        rest = b[n:]
        o = p.open()
        p.prefill(o, _toks(30, 77))
        while rest:                                                    # slices of the prompt next to a decoding row
            k = min(len(rest), 22 if len(rest) > 25 else 3)
            lg = p.step_mixed([(d, rest[:k], k == len(rest)), (o, [5], True)])
            rest = rest[k:]
            assert _counters(p, d)[0] == _counters(p, d)[1], (cut, _counters(p, d))
        ref = _pool()
        r = ref.open()
        lr = ref.prefill(r, b)
        assert int(lg[d].argmax()) == int(lr.argmax()), cut
        p.close(d)
        p.close(o)
