"""run_batch with seg_lens + head_idx on a graph WITHOUT a row_select node (Qwen3.5 style: embed -> ... -> lm_head): the head sees only the requested rows,
logits come back as [len(head_idx), V], never as S x V (a flat reshape of that read garbage token ids on the Qwen server)."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402

V, D = 11, 4


class FakeBe:
    def embed(self, tokens, **k):
        return torch.nn.functional.one_hot(tokens % D, D).float() * (tokens[:, None].float() + 1)

    def lm_head(self, h, **k):
        return torch.stack([h.sum(-1) * (j + 1) for j in range(V)], -1)


def _ex():
    nodes = [NS(id="emb", block="embed", params={}, weights={}, ins=["tokens"], outs=["x"], state=None),
             NS(id="head", block="lm_head", params={"vocab": V, "softcap": 0.0}, weights={}, ins=["x"], outs=["logits"], state=None)]
    return NS(g=NS(nodes=nodes, outputs=("logits",)), be=FakeBe(), w=lambda name: None, state={})


def test_head_rows_only_when_graph_has_no_row_select():
    ex = [_ex(), _ex(), _ex()]
    toks = torch.tensor([5, 6, 1, 2, 3, 4, 9])                     # session 0: 1 decode row, session 1: 1 row, session 2: a 5-row prompt slice
    pos = torch.arange(7)
    full = FakeBe().lm_head(FakeBe().embed(toks))
    out = run_batch(ex, seg_lens=[1, 1, 5], head_idx=[0, 1, 6], tokens=toks, pos=pos)["logits"]
    assert out.shape == (3, V)
    assert torch.equal(out, full[[0, 1, 6]])
    solo = run_batch(ex[:2], tokens=toks[:2], pos=pos[:2])["logits"]  # the pure decode batch is unchanged: one logits row per session
    assert solo.shape == (2, V) and torch.equal(solo, full[:2])


class StateBe(FakeBe):
    """a k-pool-indexer-like stateful block whose per-session output width is that session's context (allow [T, n + T]), read by the
    session's own attention-like block"""

    def kpool_indexer(self, x, *, state, **k):
        T = x.shape[0]
        n = state.setdefault("n", 0)
        m = torch.zeros(T, n + T, dtype=torch.bool)
        m[:, :n + T] = True
        return m

    def attn_mla(self, x, allow, *, state, **k):
        T = x.shape[0]
        n = state["n"]
        assert allow.shape == (T, n + T), (allow.shape, T, n)                      # this session's own mask, never a neighbour's rows
        state["n"] = n + T
        return x + float(n)


def _ex_state(n0):
    nodes = [NS(id="emb", block="embed", params={}, weights={}, ins=["tokens"], outs=["x"], state=None),
             NS(id="idx", block="kpool_indexer", params={}, weights={}, ins=["x"], outs=["allow"], state="kp"),
             NS(id="att", block="attn_mla", params={}, weights={}, ins=["x", "allow"], outs=["y"], state="kv"),
             NS(id="head", block="lm_head", params={"vocab": V, "softcap": 0.0}, weights={}, ins=["y"], outs=["logits"], state=None)]
    kp = {"n": n0}
    return NS(g=NS(nodes=nodes, outputs=("logits",)), be=StateBe(), w=lambda name: None, state={"kp": kp, "kv": kp})


@pytest.mark.parametrize("n0s,segs", [((8189, 8150, 8150), (1, 46, 46)), ((3, 3), (1, 1)), ((5, 9), (2, 3))])
def test_stateful_outputs_of_per_session_width_stay_per_session(n0s, segs):
    ex = [_ex_state(n) for n in n0s]
    N = sum(segs)
    toks = torch.arange(N) % 7
    pos = torch.arange(N)
    heads = [sum(segs[:i + 1]) - 1 for i in range(len(segs))]
    out = run_batch(ex, seg_lens=list(segs), head_idx=heads, tokens=toks, pos=pos)["logits"]
    assert out.shape == (len(segs), V)
    want = []
    for i, (n, T) in enumerate(zip(n0s, segs)):
        e = FakeBe().embed(toks[heads[i]:heads[i] + 1]) + float(n)
        want.append(FakeBe().lm_head(e)[0])
    assert torch.allclose(out, torch.stack(want))
    assert [e.state["kv"]["n"] for e in ex] == [n + T for n, T in zip(n0s, segs)]
