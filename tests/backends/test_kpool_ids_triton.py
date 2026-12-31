"""triton_kpool_ids (GPU path of PoolRows.key_lists) == the torch path, ids and shape bit-exact: realistic k-pool selections (score
top-k of the visible closed pools, both select_tail modes) and adversarial ones (blocks at / above the row's own block, beyond n_tot // k,
untaken entries, n_tot not a multiple of k, empty selection)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)

from kyojin_core.backends import triton_kpool_ids as tk  # noqa: E402
from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402

dev = "cuda"


def _torch_path(order, take, pos, k, sel, n_tot):
    r = PoolRows(order.cpu(), take.cpu(), pos.cpu(), k, sel, n_tot).key_lists()
    return r[0].to(dev), r[1].to(dev)


def _check(order, take, pos, k, sel, n_tot):
    i0, c0 = _torch_path(order, take, pos, k, sel, n_tot)
    r = tk.direct_indices(order, take, pos, k, sel, n_tot)
    assert r is not None
    i1, c1 = r
    assert i1.dtype == i0.dtype == torch.int32 and c1.dtype == c0.dtype == torch.int32
    assert i1.shape == i0.shape, (i1.shape, i0.shape)
    assert torch.equal(c1, c0)
    assert torch.equal(i1, i0)


@pytest.mark.parametrize("sel", [True, False])
@pytest.mark.parametrize("T,n,k,C", [(64, 0, 4, 511), (257, 1000, 4, 511), (1024, 16384, 4, 511), (300, 4096, 4, 64), (200, 333, 2, 100),
                                     (128, 5000, 8, 255), (96, 2049, 4, 1)])
def test_realistic_selection(sel, T, n, k, C):
    g = torch.Generator().manual_seed(T * 7 + n + k + C)
    n_tot = n + T
    P = n_tot // k
    pos = n + torch.arange(T)
    gend = torch.arange(P) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if sel else (gend[None] <= pos[:, None])
    sc = torch.rand(T, P, generator=g).masked_fill(~vis, float("-inf"))
    order = sc.topk(min(C, P), dim=1).indices
    take = torch.isfinite(sc.gather(1, order))
    _check(order.to(dev), take.to(dev), pos.to(dev), k, sel, n_tot)


@pytest.mark.parametrize("sel", [True, False])
@pytest.mark.parametrize("k", [2, 4, 8])
def test_adversarial_blocks(sel, k):
    g = torch.Generator().manual_seed(k + 10 * sel)
    T, n = 513, 777
    n_tot = n + T + (k - 1)                                              # not a multiple of k: a partial last block beyond n_tot // k
    P = n_tot // k
    pos = torch.sort(torch.randint(0, n_tot, (T,), generator=g)).values
    C = min(300, P + 3)
    order = torch.stack([torch.randperm(P + 3, generator=g)[:C] for _ in range(T)])   # unique per row, incl. own / above-own / >= P blocks
    own = (pos // k)[:, None]
    order[:, :2] = torch.cat([own, own + 1], 1).clamp(max=P + 2)         # the own block and the next one always present (dups removed below)
    for t in range(T):                                                   # keep rows unique
        u, seen = [], set()
        for b in order[t].tolist():
            while b in seen:
                b = (b + 1) % (P + 3)
            seen.add(b); u.append(b)
        order[t] = torch.tensor(u)
    take = torch.rand(T, C, generator=g) < 0.8
    _check(order.to(dev), take.to(dev), pos.to(dev), k, sel, n_tot)


def test_empty_selection_and_dtypes():
    T, n, k = 70, 100, 4
    pos = (n + torch.arange(T)).to(dev)
    order = torch.empty(T, 0, dtype=torch.long, device=dev)
    take = torch.empty(T, 0, dtype=torch.bool, device=dev)
    _check(order, take, pos, k, True, n + T)
    _check(order, take, pos, k, False, n + T)
    o32 = torch.randint(0, (n + T) // k, (T, 9), device=dev, dtype=torch.int32)
    o32 = torch.stack([torch.randperm((n + T) // k, device=dev)[:9] for _ in range(T)]).to(torch.int32)
    _check(o32, torch.ones(T, 9, dtype=torch.bool, device=dev), pos, k, True, n + T)


def test_block_allow_routes_to_the_gpu_path(monkeypatch):
    calls = []
    real = tk.direct_indices
    monkeypatch.setattr(tk, "direct_indices", lambda *a: calls.append(1) or real(*a))
    T, n, k = 64, 512, 4
    pos = (n + torch.arange(T)).to(dev)
    order = torch.stack([torch.randperm((n + T) // k, device=dev)[:20] for _ in range(T)])
    ba = PoolRows(order, torch.ones_like(order, dtype=torch.bool), pos, k, True, n + T)
    idx, cnt = ba.key_lists()
    assert calls == [1] and idx.is_cuda and idx.dtype == torch.int32
