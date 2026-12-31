"""run_batch(keep_rows=True) on a graph WITH a row_select node before the drafter tap (GLM "hn", Qwen4Exp "xr"): a mixed step's taps cover every row of
every segment (the MTP head feeds on a whole prefill slice), while the head still returns only the head_idx rows. Without keep_rows the taps are cut to
the head rows, the server's batch engine then drops every slot's drafter (box GLM 4u: drafter=yes at admission, drafters=0 on every tick)."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402

V, D = 11, 4


class FakeBe:
    def embed(self, tokens, **k):
        return torch.nn.functional.one_hot(tokens % D, D).float() * (tokens[:, None].float() + 1)

    def row_select(self, x, rows, **k):
        return x[-1:] if rows == "last" else x

    def mean_streams(self, x, **k):
        return x * 2.0

    def lm_head(self, h, **k):
        return torch.stack([h.sum(-1) * (j + 1) for j in range(V)], -1)


def _ex():
    nodes = [NS(id="emb", block="embed", params={}, weights={}, ins=["tokens"], outs=["x"], state=None),
             NS(id="head_rows", block="row_select", params={}, weights={}, ins=["x", "head_rows"], outs=["xr"], state=None),
             NS(id="fin", block="mean_streams", params={}, weights={}, ins=["xr"], outs=["hn"], state=None),
             NS(id="head", block="lm_head", params={"vocab": V, "softcap": 0.0}, weights={}, ins=["hn"], outs=["logits"], state=None)]
    return NS(g=NS(nodes=nodes, outputs=("logits", "hn")), be=FakeBe(), w=lambda name: None, state={})


TOKS = torch.tensor([5, 6, 1, 2, 3, 4, 9])                          # session 0: 1 decode row, session 1: 1 row, session 2: a 5-row prompt slice
POS = torch.arange(7)
HEAD = [0, 1, 6]


def _ref():
    be = FakeBe()
    hn = be.mean_streams(be.embed(TOKS))
    return hn, be.lm_head(hn)


def test_without_keep_rows_taps_are_head_rows_only():
    o = run_batch([_ex(), _ex(), _ex()], seg_lens=[1, 1, 5], head_idx=HEAD, tokens=TOKS, pos=POS)
    hn, lg = _ref()
    assert o["hn"].shape[0] == len(HEAD)                              # the cut the drafter cannot use
    assert torch.equal(o["logits"], lg[HEAD])


def test_keep_rows_taps_every_row_head_rows_unchanged():
    o = run_batch([_ex(), _ex(), _ex()], seg_lens=[1, 1, 5], head_idx=HEAD, keep_rows=True, tokens=TOKS, pos=POS)
    hn, lg = _ref()
    assert o["hn"].shape[0] == TOKS.numel() and torch.equal(o["hn"], hn)
    assert o["logits"].shape == (len(HEAD), V) and torch.equal(o["logits"], lg[HEAD])


def test_pool_keeps_rows_only_with_a_tapping_head(monkeypatch):
    p = SessionPool.__new__(SessionPool)
    p.spec_head = None
    assert not p._keep_rows()
    p.spec_head = (lambda: None, ("hn",))
    assert p._keep_rows()
    p.spec_head = (lambda: None, ())
    assert not p._keep_rows()
