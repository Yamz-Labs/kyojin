"""The launch plan of backends/torch_key_attn_rows on a mocked kernel library (CPU): row tables of 8, one launch each, up to KR.TABLES of them, and a prompt slice over a store past
the id bitmap of ext/csrc/key_attn.cu. The kernels themselves: tests/backends/test_key_attn_rows.py (GPU)."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_key_attn_rows as KR  # noqa: E402
from kyojin_core.graph.qsa_allow import KeyAllow  # noqa: E402

LIMITS = [8, 8192, 512, 8192, 32, 262144, 256]          # ka_limit 0 .. 6


@pytest.fixture
def calls(monkeypatch):
    out = []
    so = types.SimpleNamespace(**{n: n for n in ("ka_score_launch", "ka_attend_launch", "ka_ids_launch", "ka_prompt_launch")})
    monkeypatch.setattr(KR, "lib", lambda: (so, LIMITS))
    monkeypatch.setattr(KR, "launch", lambda fn, *a, **k: out.append((fn, a)))
    monkeypatch.setattr(KR.caps, "on_accel", lambda x: True)
    monkeypatch.setattr(KR, "_HIP", False)
    return out


def _stores(R, Hkv=1, D=64):
    ks = [torch.zeros(Hkv, 32, D, dtype=torch.float16) for _ in range(R)]
    return ks, [k.clone() for k in ks]


@pytest.mark.parametrize("R,parts", [(1, [1]), (8, [8]), (9, [8, 1]), (16, [8, 8]), (17, [8, 8, 1]), (40, [8] * 5)])
def test_attend_cuts_its_rows_into_tables(calls, R, parts):
    ks, vs = _stores(R)
    q, new = torch.zeros(R, 4, 64, dtype=torch.float16), (torch.zeros(R, 64), torch.zeros(R, 64))
    assert KR.attends(q, ks, vs, 9)
    ids = torch.zeros(R, 9, dtype=torch.int32)
    out = KR.attend(q, list(ids), [(k, v, 64, 2048) for k, v in zip(ks, vs)], 0.125, n_kv=1, new=new, pos=torch.arange(R))
    assert [a[1] for _, a in calls] == parts
    first = 0
    for (_, a), n in zip(calls, parts):
        table, q_, kn, vn, at, pm, pl, pv, o = a[0], a[3], a[4], a[5], a[6], *a[12:]
        assert all(t.shape[0] == n and t.is_contiguous() for t in (q_, kn, vn, at, pm, pl, pv, o))
        assert o.data_ptr() == out[first:].data_ptr() and at.tolist() == list(range(first, first + n))
        assert [table[i].k for i in range(n)] == [k.data_ptr() for k in ks[first:first + n]]
        first += n


def test_rows_past_the_tables_are_not_taken(calls, monkeypatch):
    R = 8 * KR.TABLES + 1
    ks, vs = _stores(R)
    assert not KR.attends(torch.zeros(R, 4, 64), ks, vs, 9)


@pytest.mark.parametrize("R,T,sets", [(8, 1, [8]), (16, 1, [8, 8]), (16, 4, [4]), (12, 1, [8, 4])])
def test_score_cuts_the_sets_and_keeps_the_rows_whole(calls, R, T, sets):
    buffers = [object() for _ in range(R // T)]
    ptrs = {id(b): torch.zeros(1) for b in buffers}
    rows = [(ptrs[id(b)], None, None, -1, t) for b in buffers for t in range(T)]
    sc = KR.score(torch.zeros(R, 4, 64), torch.zeros(R, 64), torch.zeros(R, 4), torch.arange(R), rows, 32)
    assert [a[1] for _, a in calls] == sets and sc.shape == (R, 32)
    assert [a[0][i].r0 for _, a in calls for i in range(a[1])] == list(range(0, R, T))
    for _, a in calls:
        assert a[6].data_ptr() == sc.data_ptr() and all(t.shape[0] == R for t in a[2:7])


@pytest.mark.parametrize("N,by_kernel", [(262144, True), (262145, False)])
def test_prompt_past_the_id_bitmap_sorts_with_torch(calls, N, by_kernel):
    T = 24
    q = torch.zeros(T, 4, 64, dtype=torch.float16)
    K, V = torch.zeros(1, 32, 64, dtype=torch.float16), torch.zeros(1, 32, 64, dtype=torch.float16)
    idx = torch.tensor([[N - 1, 5, 3, 7]]).repeat(T, 1)
    ok = torch.tensor([[True, True, False, True]]).repeat(T, 1)
    aligned = K.data_ptr() % 16 == 0 and V.data_ptr() % 16 == 0
    assert KR.prompts(q, K, V, 1, N) == aligned
    KR.prompt(q, K, V, KeyAllow(idx, ok, N), N, 0.125)
    assert [f for f, _ in calls] == (["ka_ids_launch"] if by_kernel else []) + ["ka_prompt_launch"]
    if not by_kernel:
        ids, cnt = calls[-1][1][5], calls[-1][1][6]
        assert ids.dtype == cnt.dtype == torch.int32 and ids[0].tolist() == [5, 7, N - 1, 0] and cnt.tolist() == [3] * T
