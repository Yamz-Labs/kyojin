"""attn_kernels.AttnKernels.attn_mla_batch (graph/batch.run_batch `<block>_batch` hook): the MLA absorb products of N sessions run as ONE bmm
each (q_nope @ W_UK^T, o_lat @ W_UV^T) while every session keeps its own attention core and state. CPU: the Triton attn_rows kernel is
replaced by a torch reference with its contract (keys [lo, hi) of the session cache, values = the first `da` dims of a key row)."""
from types import SimpleNamespace

import pytest
pytest.importorskip("torch")
import torch

pytest.importorskip("torch")
from kyojin_core.backends import attn_kernels as A, torch_mla_ops as TM
pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef


class BE(A.AttnKernels, TorchRef):
    pass


def attn_rows_ref(q, sets, scale, sink=None, da=None, **_):
    (K, lo, hi, _n), = sets
    T, H, _ = q.shape
    out = torch.empty(T, H, da, dtype=torch.float32)
    for t in range(T):
        k = K[int(lo[t]):int(hi[t])].float()
        s = torch.einsum("hd,nd->hn", q[t].float(), k) * scale
        if sink is not None:
            s = torch.cat([s, sink.float()[:, None]], -1)
        p = torch.softmax(s, -1)
        if sink is not None:
            p = p[:, :-1]
        out[t] = p @ k[:, :da]
    return out


H, R, NOPE, P, VD = 16, 128, 16, 8, 16
KW = dict(n_head=H, kv_lora=R, rope_dim=P, window=0, hd=NOPE + P, vd=VD)


@pytest.fixture
def be(monkeypatch):
    monkeypatch.setattr(A, "select", lambda *a, **k: "triton")
    monkeypatch.setattr(A, "triton_attn", SimpleNamespace(attn_rows=attn_rows_ref))
    monkeypatch.setattr(A, "glue", None)
    b = BE()
    b._mla_absorb_f16 = False
    return b


def sessions(be, lens, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = {"k_b": torch.randn(H, R, NOPE, generator=g) * 0.1, "v_b": torch.randn(H, VD, R, generator=g) * 0.1}
    states = []
    for n in lens:                                                   # each session reads its own context through the per-session path
        st = {"max_ctx": 64}
        for t0 in range(0, n, 4):
            T = min(4, n - t0)
            be.attn_mla(torch.randn(T, H * (NOPE + P), generator=g), torch.randn(T, R + P, generator=g), torch.arange(t0, t0 + T), **KW, **w, state=st)
        states.append(st)
    return w, states, g


def clone(states):
    return [{k: (v.clone() if torch.is_tensor(v) else v) for k, v in s.items()} for s in states]


@pytest.mark.parametrize("M", [1, 3, 8])
def test_batch_equals_per_session(be, monkeypatch, M):
    lens = [5, 9, 13, 2]
    w, states, g = sessions(be, lens)
    N = len(lens)
    q = torch.randn(N * M, H * (NOPE + P), generator=g)
    kva = torch.randn(N * M, R + P, generator=g)
    pos = torch.tensor([n + j for n in lens for j in range(M)])
    ref_states, bat_states = clone(states), clone(states)
    ref = torch.cat([be.attn_mla(q[r * M:(r + 1) * M], kva[r * M:(r + 1) * M], pos[r * M:(r + 1) * M], **KW, **w, state=ref_states[r]) for r in range(N)])

    calls = []
    real = TM.bmm_abs
    monkeypatch.setattr(TM, "bmm_abs", lambda x, wt: calls.append(tuple(x.shape)) or real(x, wt))
    out = be.attn_mla_batch(q, kva, pos, **KW, **w, states=bat_states, rows=M)
    assert out is not None and out.shape == ref.shape
    torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)
    assert calls == [(H, N * M, NOPE), (H, N * M, R)]                # two absorb bmm for the whole batch (was 2 per session)
    for a, b in zip(ref_states, bat_states):                         # every session's cache got exactly its own rows
        assert a["n"] == b["n"] and torch.equal(a["k"][:a["n"]], b["k"][:b["n"]])


def test_declines(be, monkeypatch):
    w, states, g = sessions(be, [3, 4])
    q, kva, pos = torch.randn(2, H * (NOPE + P), generator=g), torch.randn(2, R + P, generator=g), torch.tensor([3, 4])
    assert be.attn_mla_batch(q, kva, pos, **KW, **w, states=clone(states), rows=1, rope_mode="neox") is None   # a rope over the nope dims
    assert be.attn_mla_batch(q[:1], kva[:1], pos[:1], **KW, **w, states=clone(states)[:1], rows=1) is None    # one session: nothing to share
    monkeypatch.setattr(A, "select", lambda *a, **k: "torch")
    assert be.attn_mla_batch(q, kva, pos, **KW, **w, states=clone(states), rows=1) is None


def test_run_batch_uses_the_hook(be):
    """graph/batch.run_batch looks the hook up by block name: `attn_mla` + `_batch`"""
    assert getattr(be, "attn_mla" + "_batch", None) is not None
