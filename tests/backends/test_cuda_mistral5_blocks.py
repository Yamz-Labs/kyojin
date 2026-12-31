"""Mistral-5-form blocks (moe_latent, stream_read, stream_write, token_indexer) on the CUDA backend: registered, equal to the TorchRef oracle on toy
shapes (CPU device, no GPU needed), and eager-only for graph capture. The real model needs ~63 GB VRAM: no served run on a 24 GB card."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.cuda.backend import CudaBackend
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.backend import Backend

BLOCKS = ("moe_latent", "stream_read", "stream_write", "token_indexer")


@pytest.fixture(scope="module")
def be():
    return CudaBackend("cpu"), TorchRef("cpu")


def test_blocks_are_overridden_not_unsupported():
    for b in BLOCKS:
        assert getattr(CudaBackend, b) is not getattr(Backend, b), b


def test_stream_read_write_match_oracle(be):
    c, r = be
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, torch.bfloat16):
        x = torch.randn(5, 4, 16, generator=g).to(dt)
        u = torch.randn(5, 16, generator=g).to(dt)
        lg, nm, wr, rt = (torch.randn(n, generator=g) for n in (4, 16, 4, 4))
        assert torch.equal(c.stream_read(x, eps=1e-6, logit=lg, norm=nm), r.stream_read(x, eps=1e-6, logit=lg, norm=nm))
        assert torch.equal(c.stream_write(x, u, max_forget=0.5, write=wr, retention=rt), r.stream_write(x, u, max_forget=0.5, write=wr, retention=rt))


def _idx_args(g, D=16, H=2, d=8):
    return dict(n_head=H, head_dim=d, top_k=3, eps=1e-6, q_norm=torch.randn(D, generator=g), q_norm_bias=torch.randn(D, generator=g),
                wq=torch.randn(H * d, D, generator=g), wk=torch.randn(d, D, generator=g), k_norm=torch.randn(d, generator=g),
                k_norm_bias=torch.randn(d, generator=g), wts=torch.randn(H, D, generator=g))


def test_token_indexer_matches_oracle_and_streams_state(be):
    c, r = be
    g = torch.Generator().manual_seed(1)
    a = _idx_args(g)
    sc, sr = {}, {}
    for T, p0 in ((2, 0), (6, 2), (1, 8)):                    # first call sees <= top_k keys (None), then top-k allow masks, then a decode row
        x = torch.randn(T, 16, generator=g)
        pos = torch.arange(p0, p0 + T)
        oc, orf = c.token_indexer(x, pos, state=sc, **a), r.token_indexer(x, pos, state=sr, **a)
        assert (oc is None) == (orf is None)
        if oc is not None:
            assert torch.equal(oc, orf)
            assert int(oc[-1].sum()) == 3                       # each row keeps exactly top_k keys
    assert sc["ik"].shape[0] == 9 and torch.equal(sc["ik"], sr["ik"])
    assert c.token_indexer(torch.randn(1, 16, generator=g), torch.tensor([0]), **a) is None   # state omitted: a fresh one, no crash


@pytest.mark.parametrize("norm", [True, False])
def test_moe_latent_matches_oracle(be, norm):
    c, r = be
    g = torch.Generator().manual_seed(2)
    D, L, F, E, T = 16, 8, 12, 4, 5
    x = torch.randn(T, D, generator=g)
    sel = torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(T)])
    w = torch.rand(T, 2, generator=g)
    kw = dict(act="swiglu", n_expert=E, latent_in=torch.randn(L, D, generator=g), latent_out=torch.randn(D, L, generator=g),
              down=torch.randn(E, L, F, generator=g), gate=torch.randn(E, F, L, generator=g), up=torch.randn(E, F, L, generator=g),
              latent_norm=torch.randn(L, generator=g) if norm else None, latent_eps=1e-6)
    got, ref = c.moe_latent(x, sel, w, **kw), r.moe_latent(x, sel, w, **kw)
    assert got.shape == x.shape and torch.allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_plan_graph_captures_these_blocks(monkeypatch):
    from types import SimpleNamespace as NS
    c = CudaBackend("cpu")
    g = lambda b: NS(nodes=[NS(block=b, state="s", params={}, weights={}, id="n", ins=[], outs=[])], required_blocks=lambda: {b}, outputs=[])      # noqa: E731
    c.plan_graph(g("token_indexer"))
    assert c._graph_ok is True
    monkeypatch.setenv("KYOJIN_HIP_GRAPH_IDX", "0")             # growing keys: eager
    c.plan_graph(g("token_indexer"))
    assert c._graph_ok is False
    lat = g("moe_latent")
    lat.nodes[0].state = None
    c.plan_graph(lat)
    assert c._graph_ok is True