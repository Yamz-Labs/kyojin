"""Token-level sparse GQA prefill (rocm/kernels/gqa_token_gather over the MLA gather kernel): vs the dense-mask softmax over the same selected keys,
and the attn_gqa branch (gather kernel) vs the dense CK / SDPA path. GPU tests need a ROCm device with hipcc."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.qsa_allow import KeyAllow  # noqa: E402
_HIP = torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))



needs_hip = pytest.mark.skipif(not _HIP, reason="ROCm device required")


def _case(T=300, N=2500, Ks=256, H=16, seed=0, hd=256, kv=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = (torch.randn(T, H, hd, device="cuda", generator=g) * 0.5).half()
    K = (torch.randn(kv, N, hd, device="cuda", generator=g) * 0.5).half()
    V = torch.randn(kv, N, hd, device="cuda", generator=g).half()
    pos = torch.arange(N - T, N, device="cuda")
    idx = torch.stack([torch.cat([torch.randperm(int(p) + 1, device="cuda", generator=g)[:Ks], torch.zeros(max(0, Ks - int(p) - 1), dtype=torch.long, device="cuda")]) for p in pos.tolist()])
    valid = torch.arange(Ks, device="cuda")[None, :] < (pos[:, None] + 1).clamp(max=Ks)
    return q, K, V, idx, valid, N


def _dense(q, K, V, idx, valid, N):
    T, H, _ = q.shape
    m = torch.zeros(T, N, dtype=torch.bool, device=q.device)
    r, c = valid.nonzero(as_tuple=True)
    m[r, idx[r, c]] = True
    s = torch.einsum("tkgd,knd->tkgn", q.double().view(T, K.shape[0], -1, q.shape[-1]), K.double()) / q.shape[-1] ** 0.5
    s = s.masked_fill(~m[:, None, None], float("-inf")).softmax(-1)
    return torch.einsum("tkgn,knd->tkgd", s, V.double()).reshape(q.shape)


@needs_hip
@pytest.mark.parametrize("H,hd,kv", [(16, 256, 1), (64, 128, 1), (64, 64, 1), (32, 128, 1), (32, 384, 1), (64, 128, 4), (32, 256, 2)])
def test_gather_matches_dense(H, hd, kv):
    from kyojin_core.backends.rocm.kernels import gqa_token_gather as TG
    q, K, V, idx, valid, N = _case(H=H, hd=hd, kv=kv)
    assert TG.covers(H, kv, hd, K, q.device)
    o = TG.prefill(q, K, V, KeyAllow(idx, valid, N), N, hd ** -0.5)
    ref = _dense(q, K, V, idx, valid, N)
    assert (o.double() - ref).abs().max().item() < 1.5e-3


@needs_hip
@pytest.mark.parametrize("H,hd", [(16, 256), (32, 128), (64, 64), (32, 384)])          # 1 to 4 key slices a lane: rows straight to registers; 6: through LDS
def test_kv_kernel_rows_of_every_length(H, hd):
    """rows of every length the kernel sees: none, around the 16-key tile and around the halves of its id ring"""
    from kyojin_core.backends.rocm.kernels import dsa_lat_gather_pf as G
    counts = [0, 1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 257, 700]
    T, N = len(counts), 900
    q, K, V, _, _, _ = _case(T=T, N=N, Ks=1, H=H, hd=hd, seed=H + hd)
    g = torch.Generator(device="cuda").manual_seed(7)
    idx = torch.zeros(T, max(counts), dtype=torch.long, device="cuda")
    for r, c in enumerate(counts):
        idx[r, :c] = torch.randperm(N, device="cuda", generator=g)[:c].sort().values
    cnt = torch.tensor(counts, dtype=torch.int32, device="cuda")
    valid = torch.arange(idx.shape[1], device="cuda")[None] < cnt[:, None]
    assert G.covers_shape(H, hd, hd, q.device)
    o = G.kv_attn(q, K, V, idx.to(torch.int32), cnt, hd ** -0.5)
    ref = _dense(q[1:], K, V, idx[1:], valid[1:], N)
    assert (o[1:].double() - ref).abs().max().item() < 1.5e-3
    assert not o[0].any()


@needs_hip
def test_sorted_rows_padding_last():
    from kyojin_core.backends.rocm.kernels import gqa_token_gather as TG
    idx = torch.tensor([[5, 2, 9, 0]], device="cuda")
    valid = torch.tensor([[True, True, False, False]], device="cuda")
    ki, cnt = TG.sorted_rows(idx, valid, 10)
    assert ki[0, :2].tolist() == [2, 5] and int(cnt[0]) == 2


def test_accelerator_rows_hand_over_ids():
    import types
    from kyojin_core.backends import torch_tokidx as TK
    ids = lambda T, cuda, streamed: bool(TK.KEYS.compact(types.SimpleNamespace(shape=(T, 1, 1), is_cuda=cuda), 9, 2, streamed))
    assert all(ids(T, True, s) and not ids(T, False, s) for T in (1, 8, 17, 4096) for s in (False, True))
