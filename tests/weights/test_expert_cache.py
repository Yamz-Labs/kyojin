"""Expert cache: LRU policy, hit/miss accounting, byte-exact offloaded vs resident toy MoE output (numpy, temp files only)."""
import numpy as np
import pytest

from kyojin_core.weights.expert_cache import ExpertCache, ExpertStore, write_store

D, H, E, K = 16, 24, 12, 3


def _experts(seed=0):
    r = np.random.default_rng(seed)
    return [(r.standard_normal((H, D)).astype(np.float32), r.standard_normal((D, H)).astype(np.float32)) for _ in range(E)]


def _pack(ex):
    return [np.concatenate([a.reshape(-1), b.reshape(-1)]).view(np.uint8) for a, b in ex]


def _unpack(buf):
    f = buf.view(np.float32)
    return f[:H * D].reshape(H, D), f[H * D:].reshape(D, H)


def _store(tmp_path, header=0):
    blobs = _pack(_experts())
    p = str(tmp_path / "experts.bin")
    size = write_store(p, blobs, header=header)
    return ExpertStore(p, E, size, header=header), size


def _moe(x, logits, get):
    """toy top-K MoE; get(ids)->{e: (w1, w2)}; fixed expert order so the float sums are identical"""
    top = np.argsort(-logits, axis=1, kind="stable")[:, :K]
    w = np.take_along_axis(logits, top, 1)
    w = np.exp(w - w.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    ws = get(top)
    out = np.zeros_like(x)
    for t in range(x.shape[0]):
        for j in range(K):
            w1, w2 = ws[int(top[t, j])]
            out[t] += w[t, j] * (w2 @ np.maximum(w1 @ x[t], 0))
    return out, top


@pytest.mark.parametrize("header", [0, 128])
def test_offloaded_equals_resident_byte_exact(tmp_path, header):
    st, size = _store(tmp_path, header)
    res = {i: e for i, e in enumerate(_experts())}
    cache = ExpertCache(st, budget_bytes=4 * size)                 # 4 of 12 experts resident
    r = np.random.default_rng(1)
    for _ in range(20):
        x = r.standard_normal((1, D)).astype(np.float32)
        lg = r.standard_normal((1, E)).astype(np.float32)
        ref, _ = _moe(x, lg, lambda ids: {int(e): res[int(e)] for e in np.unique(ids)})
        got, _ = _moe(x, lg, lambda ids: {e: _unpack(b) for e, b in cache.get_many(ids).items()})
        assert ref.tobytes() == got.tobytes()
    assert cache.stats.misses > 0 and cache.stats.evictions > 0
    assert cache.resident_bytes <= 4 * size


def test_lru_order_and_accounting(tmp_path):
    st, size = _store(tmp_path)
    c = ExpertCache(st, budget_bytes=3 * size)
    for e in (0, 1, 2):
        c.get(e)
    assert (c.stats.hits, c.stats.misses, c.stats.evictions) == (0, 3, 0)
    c.get(0)                                                        # 0 becomes most recent; LRU is now 1
    c.get(3)                                                        # evicts 1
    assert c.resident == [2, 0, 3] and c.stats.evictions == 1
    c.get(1)                                                        # miss again, evicts 2
    assert c.resident == [0, 3, 1]
    s = c.stats
    assert (s.hits, s.misses, s.evictions, s.bytes_read) == (1, 5, 2, 5 * size)
    assert s.hit_rate == pytest.approx(1 / 6)


def test_pinned_never_evicted(tmp_path):
    st, size = _store(tmp_path)
    c = ExpertCache(st, budget_bytes=3 * size, pinned=(7,))
    assert c.stats.misses == 0 and c.resident == [7]
    for e in range(7):
        c.get(e)
    assert 7 in c.resident and len(c.resident) == 3
    with pytest.raises(ValueError):
        ExpertCache(st, budget_bytes=size, pinned=(1, 2))


def test_get_many_rejects_working_set_over_budget(tmp_path):
    st, size = _store(tmp_path)
    c = ExpertCache(st, budget_bytes=3 * size)
    with pytest.raises(MemoryError):
        c.get_many([0, 1, 2, 3])


def test_get_many_hits_survive_misses(tmp_path):
    st, size = _store(tmp_path)
    c = ExpertCache(st, budget_bytes=3 * size)
    for e in (0, 1, 2):
        c.get(e)
    out = c.get_many([2, 5, 0])
    assert set(out) == {2, 5, 0} and sorted(c.resident) == [0, 2, 5]
    assert c.stats.evictions == 1


def test_store_validation(tmp_path):
    st, size = _store(tmp_path)
    with pytest.raises(IndexError):
        st.read(E)
    with pytest.raises(ValueError):
        ExpertStore(st.path, E + 1, size)


def test_zipf_hit_rate_rises_with_budget(tmp_path):
    st, size = _store(tmp_path)
    r = np.random.default_rng(3)
    p = 1.0 / np.arange(1, E + 1)
    p /= p.sum()
    seq = r.choice(E, size=400, p=p)
    rates = []
    for frac in (2, 6, 12):
        c = ExpertCache(st, budget_bytes=frac * size)
        for e in seq:
            c.get(int(e))
        rates.append(c.stats.hit_rate)
    assert rates[0] < rates[1] < rates[2] and rates[2] > 0.95
