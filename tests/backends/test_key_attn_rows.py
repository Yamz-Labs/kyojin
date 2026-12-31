"""Decode rows of a key-indexed attention (backends/torch_key_attn_rows, ext/csrc/key_attn.cu) against the fp32 reference of graph/tokidx and graph/ops.key_attend."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_key_attn_rows as KR  # noqa: E402
from kyojin_core.backends import tokidx_static as TS  # noqa: E402
from kyojin_core.backends import torch_tokidx as TT  # noqa: E402
from kyojin_core.graph import tokidx as TI  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.graph.qsa_allow import KeyAllow  # noqa: E402

O = get_ops("torch")


def test_ids_stand_for_idx_and_valid():
    a = KeyAllow.of_ids(torch.tensor([[1, 4, -1]], dtype=torch.int32), 6)
    assert a.idx.tolist() == [[1, 4, 0]] and a.valid.tolist() == [[True, True, False]]
    assert a.to_dense_mask().tolist() == [[False, True, False, False, True, False]]


@pytest.fixture
def gpu():
    if not torch.cuda.is_available() or KR.lib() is None:
        pytest.skip("needs a GPU and the kernel library")
    return torch.Generator("cuda").manual_seed(5)


def _sessions(g, lens, d):
    out = []
    for n in lens:
        st = {}
        TT.KEYS.append(O, st, torch.randn(n, d, generator=g, device="cuda"), torch.arange(n, device="cuda"))
        out.append(st)
    return out


@pytest.mark.parametrize("K", [1, 3, 7, 8, 64, 2048])
@pytest.mark.parametrize("lens,T", [((2100,), 1), ((5000,), 4), ((2060, 3000, 9000), 1), ((2500, 2200), 4), (tuple(range(2100, 2900, 100)), 1), (tuple(range(2100, 3100, 100)), 4)])
def test_rank_is_the_reference_selection(gpu, lens, T, K):
    H, d, n = 4, 128, len(lens)
    sts, refs = _sessions(gpu, lens, d), []
    r = lambda *s: torch.randn(*s, generator=gpu, device="cuda")
    for step in range(2):                                             # the second step reads the rows the first one wrote
        q, k, w = r(n * T, H, d), r(n * T, d), r(n * T, H)
        pos = torch.cat([torch.arange(m + step * T, m + (step + 1) * T, device="cuda") for m in lens])
        old = [st["ik"].clone() for st in sts]
        got = TT.KEYS.few_rows(O, sts, q, k, w, pos, K)
        assert got is not None
        for i, a in enumerate(got):
            at = slice(i * T, (i + 1) * T)
            keys = torch.cat([old[i], k[at]])
            assert torch.equal(sts[i]["ik"], keys) and torch.equal(sts[i]["ipos"], torch.arange(len(keys), device="cuda"))
            read = keys.half().float() if TT._HIP else keys
            sc = (torch.einsum("thd,nd->thn", q[at].double(), read.double()).relu() * w[at].double()[:, :, None]).sum(1)
            sc = sc.masked_fill(torch.arange(len(keys), device="cuda")[None] > pos[at][:, None], float("-inf"))
            want = sc.sort(dim=-1, descending=True, stable=True).indices[:, :K].sort(-1).values    # ties (all weights negative: scores of 0) to the earlier key
            miss = (~(a.idx[:, :, None] == want[:, None, :]).any(-1)).sum()
            assert a.valid.all() and int(miss) <= (1 if K == 2048 else 0)          # one near tie at the edge: fp32 against fp64
            assert (a.idx.diff(dim=1) > 0).all()


def test_rows_of_one_buffer_are_one_set():
    a, b = object(), object()
    rows = [(a, None, None, 7, 0), (a, None, None, 8, 1), (a, None, None, 9, 2), (b, None, None, 10, 0), (b, None, None, -1, 0)]
    assert [x[3:] for x in KR.score_sets(rows, 8)] == [[7, 0, 0, 3], [10, 0, 3, 1], [-1, 0, 4, 1]]
    assert [x[3:] for x in KR.score_sets(rows[:3], 2)] == [[7, 0, 0, 2], [9, 2, 2, 1]]


@pytest.mark.parametrize("n", [2050, 2303, 2304, 9001])
@pytest.mark.parametrize("H,d,T", [(4, 128, 8), (3, 64, 5), (6, 32, 2), (5, 256, 3), (2, 512, 4), (4, 256, 8), (1, 128, 1), (8, 128, 8), (8, 128, 16)])
def test_equal_scores_go_to_the_lower_id(gpu, n, H, d, T):
    """keys drawn from 5 rows of small integers: exact scores, almost all tied"""
    draw = lambda *s: torch.randint(-3, 4, s, generator=gpu, device="cuda").float()
    pool, K = draw(5, d), 900
    st = {}
    TT.KEYS.append(O, st, pool[torch.randint(0, 5, (n,), generator=gpu, device="cuda")], torch.arange(n, device="cuda"))
    old = st["ik"].clone()
    q, k, w, pos = draw(T, H, d), pool[torch.arange(T, device="cuda") % 5], draw(T, H), torch.arange(n, n + T, device="cuda")
    got = TT.KEYS.few_rows(O, [st], q, k, w, pos, K)[0]
    keys = torch.cat([old, k])
    assert torch.equal(st["ik"], keys) and torch.equal(st["ipos"], torch.arange(n + T, device="cuda"))
    sc = (torch.einsum("thd,nd->thn", q, keys).relu() * w[:, :, None]).sum(1)
    sc = sc.masked_fill(torch.arange(n + T, device="cuda")[None] > pos[:, None], float("-inf"))
    assert torch.equal(got.idx, sc.sort(dim=-1, descending=True, stable=True).indices[:, :K].sort(-1).values)


@pytest.mark.parametrize("K", [5, 100])
def test_static_buffer_ranks_the_same_keys(gpu, K):
    d, n = 128, 300
    st = {"ikbuf": torch.randn(4096, d, generator=gpu, device="cuda"), "n": n}
    keys = st["ikbuf"][:n].clone()
    q, k, w = (torch.randn(*s, generator=gpu, device="cuda") for s in ((1, 4, d), (1, d), (1, 4)))
    a = TS.KEYS.few_rows(O, [st], q, k, w, torch.tensor([n], device="cuda"), K)[0]
    sc = (torch.einsum("hd,nd->hn", q[0], torch.cat([keys, k])).relu() * w[0][:, None]).sum(0)
    assert st["n"] == n + 1 and torch.equal(st["ikbuf"][n], k[0]) and torch.equal(a.idx[0], sc.sort(descending=True, stable=True).indices[:K].sort().values)


@pytest.mark.parametrize("R,Hq,Hkv,D,K", [(1, 16, 1, 256, 2048), (8, 16, 1, 256, 2048), (3, 32, 8, 128, 100), (2, 40, 2, 64, 7), (1, 8, 2, 512, 65), (4, 6, 3, 128, 1), (40, 8, 1, 128, 100)])
@pytest.mark.parametrize("new", [True, False])
def test_attend_is_the_gathered_reference(gpu, R, Hq, Hkv, D, K, new):
    r = lambda *s: torch.randn(*s, generator=gpu, device="cuda").half()
    caps = [2200 + 64 * i for i in range(R)]
    ks, vs, q, kn, vn = [r(Hkv, c, D) for c in caps], [r(Hkv, c, D) for c in caps], r(R, Hq, D), r(R, Hkv * D), r(R, Hkv * D)
    pos = torch.tensor([c - 5 for c in caps], device="cuda")
    ids = torch.stack([torch.randperm(c - 5, generator=gpu, device="cuda")[:K].sort().values for c in caps]).int()
    ids[:, -1] = pos.int()                                               # the row's own key, written by the same launch
    if K > 5:
        ids[-1, K // 2:] = -1
    kr, vr = [k.clone() for k in ks], [v.clone() for v in vs]
    for i in range(R if new else 0):
        kr[i][:, pos[i]], vr[i][:, pos[i]] = kn[i].view(Hkv, D), vn[i].view(Hkv, D)
    assert KR.attends(q, ks, vs, K)
    y = KR.attend(q, list(ids), [(k, v, k.stride(1), k.stride(0)) for k, v in zip(ks, vs)], D ** -0.5, n_kv=Hkv, new=(kn, vn) if new else None, pos=pos)
    for i in range(R):
        ref = O.key_attend(q[i:i + 1], kr[i].transpose(0, 1), vr[i].transpose(0, 1), ids[i:i + 1].clamp(min=0).long(), ids[i:i + 1] >= 0, D ** -0.5, None)
        assert torch.allclose(y[i].float(), ref[0].float(), atol=2e-3, rtol=2e-3)
        assert torch.equal(ks[i], kr[i]) and torch.equal(vs[i], vr[i])


def test_a_row_without_a_key_is_zero(gpu):
    k = torch.ones(1, 10, 64, device="cuda").half()
    y = KR.attend(torch.ones(1, 4, 64, device="cuda").half(), torch.full((1, 9), -1, dtype=torch.int32, device="cuda"), [(k, k, 64, 640)], 1.0, n_kv=1)
    assert not y.any()


def _slice(T, N, Ks, H, kv, D, seed=0):
    g = torch.Generator("cuda").manual_seed(seed)
    half = lambda *s: torch.randn(*s, device="cuda", generator=g).half()
    q, K, V = half(T, H, D), half(kv, N + 64, D), half(kv, N + 64, D)
    last = torch.arange(N - T, N, device="cuda")[:, None]
    r = torch.rand(T, N, device="cuda", generator=g).masked_fill(torch.arange(N, device="cuda")[None] > last, -1)
    v, idx = r.topk(min(Ks, N), 1)
    return q, K, V, idx, v >= 0


def _dense_slice(q, K, V, idx, ok, N):
    T, H, D = q.shape
    kv = K.shape[0]
    m = torch.zeros(T, N, dtype=torch.bool, device="cuda").scatter_(1, idx, ok)
    s = torch.einsum("tkgd,knd->tkgn", q.double().view(T, kv, H // kv, D), K[:, :N].double()) * D ** -0.5
    p = s.masked_fill(~m[:, None, None], float("-inf")).softmax(-1).nan_to_num(0)
    return torch.einsum("tkgn,knd->tkgd", p, V[:, :N].double()).reshape(T, H, D)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("N", [90, 5000, 70001])
def test_slice_ids_ascend_with_the_empty_slots_last(N):
    from kyojin_core.backends import torch_key_attn_rows as KR
    _, _, _, idx, ok = _slice(40, N, 2048, 1, 1, 64)
    ids, cnt = KR.sorted_ids(idx, ok, N)
    want = torch.where(ok, idx, N).sort(1).values
    assert torch.equal(cnt.long(), ok.sum(1)) and torch.equal(ids.long(), torch.where(want < N, want, 0))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA required")
@pytest.mark.parametrize("T,N,Ks,H,kv,D", [(40, 900, 256, 16, 1, 256), (64, 64, 33, 16, 1, 256), (33, 3000, 2048, 24, 2, 128), (20, 700, 100, 8, 1, 64), (17, 2100, 2048, 48, 1, 128)])
def test_slice_reads_its_keys_in_place(T, N, Ks, H, kv, D):
    """against the fp64 softmax over the same keys: the rounding of the dense-mask attention, a key that is not selected never read (inf in the store)"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    q, K, V, idx, ok = _slice(T, N, Ks, H, kv, D)
    want = _dense_slice(q, K, V, idx, ok, N)
    used = torch.zeros(K.shape[1], dtype=torch.bool, device="cuda")
    used[idx[ok]] = True
    K[:, ~used] = float("inf")
    V[:, ~used] = float("inf")
    assert KR.prompts(q, K, V, kv, N)
    got = KR.prompt(q, K, V, KeyAllow(idx, ok, N), N, D ** -0.5)
    assert (got.double() - want).abs().max().item() < 1.1e-3 and (got.double() - want).pow(2).mean().sqrt().item() < 1.2e-4


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA required")
def test_slice_row_without_a_key_gives_zero():
    from kyojin_core.backends import torch_key_attn_rows as KR
    q, K, V, idx, ok = _slice(20, 300, 64, 16, 1, 128)
    ok = ok.clone()
    ok[3] = False
    y = KR.prompt(q, K, V, KeyAllow(idx, ok, 300), 300, 128 ** -0.5)
    assert not y[3].any() and y[4].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_streamed_selection_hands_its_ids_to_the_attention():
    """pick_rows (ascending ids, then -1) gives the attention the rows sorted_ids makes of the same set"""
    from kyojin_core.backends import tokidx_stream as ST
    g = torch.Generator(device="cuda").manual_seed(5)
    T, N, K = 96, 20000, 256
    q, ik, w = (torch.randn(*s, device="cuda", generator=g) for s in ((T, 4, 128), (N, 128), (T, 4)))
    ipos, pos = torch.arange(N, device="cuda"), torch.arange(N - T, N, device="cuda")
    pos[:3] = torch.tensor([0, 9, 255], device="cuda")                  # rows that see fewer keys than K
    a = KeyAllow.of_ids(ST.pick_rows(q, ik, w, pos, ipos, K), N)
    got, want = KR.listed(a.ids), KR.sorted_ids(a.idx, a.valid, N)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    assert got[1][:4].tolist() == [1, 10, 256, 256]


def test_eight_heads_of_128_over_eight_rows_have_arena_kernels(gpu):
    """8 verify rows x 8 index heads x 128 = the 8192 query elements a set of rows holds"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    assert KR.indexes(8, 128, 64, 8) and not KR.indexes(8, 128, 64, 9)
