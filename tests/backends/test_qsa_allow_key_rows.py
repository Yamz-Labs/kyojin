"""Key-id selections (KeyAllow, RowIndexAllow) over the packed KV store: they go to the sparse block kernel (blocks of one row, no tail),
for one row and several, as one selection or one per session. CPU: the selection itself and the torch path; GPU: kernel == torch path."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.qsa_allow import KeyAllow, RowIndexAllow  # noqa: E402
from kyojin_core.kv import qc_rows, qc_sparse, qc_static as QC  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm device")


def _ids(T, n0, W, dev="cpu", seed=1):
    """[T, W] int32 ascending key ids <= the row's own position, -1 padded"""
    g = torch.Generator().manual_seed(seed)
    ids = torch.full((T, W), -1, dtype=torch.int32)
    for t in range(T):
        c = torch.randperm(n0 + t, generator=g)[: W // 2 + t]
        c = torch.cat([c, torch.tensor([n0 + t])]).sort().values
        ids[t, : c.numel()] = c.int()
    return ids.to(dev)


def _state(nkv, hd, n, kb, vb, dev):
    torch.manual_seed(0)
    st = {}
    QC.alloc(st, n + 64, nkv, hd, kb, vb, dev)
    if dev == "cpu":
        for k, s, bits in (("kk", "sk", kb), ("vv", "sv", vb)):
            words, scales = qc_rows.quant_rows_ref(torch.randn(n, nkv * hd), bits)
            st[k][0, :n] = words
            st[s][0, :n] = scales
    else:
        QC.write(st, torch.randn(n, nkv * hd, device=dev).half() * 2, torch.randn(n, nkv * hd, device=dev).half(), 0, n_kv=nkv, head_dim=hd)
    return st


def _allows(kind, ids, n):
    if kind == "row_index":
        return RowIndexAllow(ids)
    if kind == "key_allow":
        return KeyAllow.of_ids(ids, n)
    return [KeyAllow.of_ids(ids[t:t + 1, : ids.shape[1] - 8 * (t % 2)], n) for t in range(ids.shape[0])]      # one per session, unequal widths


KINDS = ["row_index", "key_allow", "per_session"]


def _trimmed(ids):
    """unequal widths cut the last ids of the odd rows: the same cut for the reference"""
    ids = ids.clone()
    ids[1::2, -8:] = -1
    return ids


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("T", [1, 5, 16])
def test_selection_is_one_row_blocks_without_a_tail(kind, T):
    ids = _ids(T, 100, 48)
    idx, valid, pos, k, tail = qc_sparse.sel_args(_allows(kind, ids, 100 + T), T)
    want = _trimmed(ids) if kind == "per_session" else ids
    assert k == 1 and tail is False and pos.shape == (T,)
    assert [idx[t][valid[t]].tolist() for t in range(T)] == [r[r >= 0].tolist() for r in want]


def test_prompt_rows_and_masks_keep_their_routes():
    assert qc_sparse.sel_args(RowIndexAllow(_ids(17, 100, 48)), 17) is None
    assert qc_sparse.sel_args(RowIndexAllow(_ids(2, 100, 48)), 3) is None
    assert qc_sparse.sel_args(torch.ones(1, 10, dtype=torch.bool), 1) is None


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("T", [1, 5])
def test_torch_path_ignores_padding(kind, T):
    """KeyAllow clamps its padding ids to 0: they must not count as key 0"""
    n0 = 40
    st, ids = _state(2, 64, n0 + T, 8, 8, "cpu"), _ids(T, n0, 48)
    q = torch.randn(T, 8 * 64, generator=torch.Generator().manual_seed(4))
    dense = RowIndexAllow(_trimmed(ids) if kind == "per_session" else ids).to_dense_mask(n0 + T)
    got, want = (qc_rows.attend_sel(st, q, n0, a, n_head=8, n_kv=2, head_dim=64) for a in (_allows(kind, ids, n0 + T), dense))
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), float((got - want).abs().max())


@gpu
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("nh,nkv,hd", [(24, 2, 256), (32, 8, 128), (8, 8, 128)])
@pytest.mark.parametrize("T,W", [(1, 48), (1, 2048), (4, 512), (16, 2048)])
def test_kernel_matches_torch_path(monkeypatch, kind, nh, nkv, hd, T, W):
    pytest.importorskip("triton")
    n0 = 3001
    st = _state(nkv, hd, n0 + T, 8, 8, "cuda")
    q = torch.randn(T, nh * hd, device="cuda")
    allow = _allows(kind, _ids(T, n0, W, "cuda"), n0 + T)
    assert qc_sparse.sel_args(allow, T) is not None and qc_sparse.covers(st, nh, nkv, hd, 1, q.device)
    fast = qc_rows.attend_sel(st, q, n0, allow, n_head=nh, n_kv=nkv, head_dim=hd)
    monkeypatch.setattr(qc_sparse, "covers", lambda *a, **k: False)
    monkeypatch.setattr(qc_rows, "ROWIDX_GATHER_T", 16)
    ref = qc_rows.attend_sel(st, q, n0, allow, n_head=nh, n_kv=nkv, head_dim=hd)
    err = float((fast - ref).norm() / ref.norm())
    print(f"rel_err {kind} {nh}x{hd} T{T} W{W}: {err:.2e}")
    assert err <= 2e-3, err
