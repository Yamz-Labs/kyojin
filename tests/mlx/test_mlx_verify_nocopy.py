"""Wave 2 (MLX spec verify, CPU): truncate-capable snapshots stay light (no KV clone / no live pool reference) and the greedy verify argmax is
collective in one sync. Covers state_iface light snapshots for object states, MlaDsa cache light rewind/restore bit-exact parity against its
full clone, and the one-eval Stepper.verify_argmax path."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.engine import state_kinds  # noqa: F401  (registers kinds)
from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache
from kyojin_core.backends.mlx_stepper import Stepper
from kyojin_core.spec.state_iface import snapshot_states


def _arrays_equal(x, y):
    if x is None or y is None:
        return x is None and y is None
    return np.array_equal(np.array(x), np.array(y)) and x.dtype == y.dtype and x.shape == y.shape


def _peek(slots, i):
    return getattr(slots, "raw_get")(i)


class MlaDsaState:
    def __init__(self, cache, layer=0, n=0):
        self.cache, self.layer, self.n = cache, layer, n


def test_snapshot_states_light_uses_object_snapshot_light_without_clone():
    class FakeCache:
        def __init__(self):
            self._light_verify = False
            self.clone_calls = 0

        def clone(self):
            self.clone_calls += 1
            return MlaDsaCache(1, (4,), 8)

    cache = FakeCache()
    st = MlaDsaState(cache, 0, 17)
    full = snapshot_states({"s": st})
    assert full["s"]["n"] == 17 and "cache" in full["s"] and cache.clone_calls == 1
    cache.clone_calls = 0
    light = snapshot_states({"s": st}, light=True)
    assert light["s"] == {"n": 17}
    assert cache.clone_calls == 0 and cache._light_verify is True


def _pre_cache(p0, seed):
    rng = np.random.default_rng(seed)
    n_layers, ratio, w, hd = 2, 4, 8, 3
    c = MlaDsaCache(n_layers, (ratio, ratio), w)
    c.offset = p0
    new = {}
    for i in range(n_layers):
        c.window[i] = mx.array(rng.normal(size=(1, w, hd)).astype(np.float32))
        n_comp = p0 // ratio
        if n_comp > 0:
            c.compress[i] = mx.array(rng.normal(size=(1, n_comp, hd)).astype(np.float32))
            c.keys[i] = mx.array(rng.normal(size=(1, n_comp, hd)).astype(np.float32))
        slot = p0 % ratio
        kv = np.zeros((1, ratio, hd), dtype=np.float32)
        sc = np.full((1, ratio, hd), -np.inf, dtype=np.float32)
        if slot:
            kv[:, :slot] = rng.normal(size=(1, slot, hd)).astype(np.float32)
            sc[:, :slot] = rng.normal(size=(1, slot, hd)).astype(np.float32)
        c.kv_state[i] = mx.array(kv)
        c.score_state[i] = mx.array(sc)
        new[i] = (rng.normal(size=(1, 8, hd)).astype(np.float32), rng.normal(size=(1, 8, hd)).astype(np.float32))
    return c, new


def _apply_verify(c, p0, M, new):
    """simulate one M-row verify pass at p0: window overwrite, compressed rows when ratio blocks close, partial kv_state update."""
    ratio, w = c.compress_ratios[0], c.window_size
    idxs = mx.arange(p0, p0 + M, dtype=mx.int32) % w
    for i in range(c.n_layers):
        kv_new, sc_new = new[i]
        ring = c.window[i][...]
        ring[:, idxs, :] = mx.array(kv_new[:, :M, :])
        c.window[i] = ring
        start_block, end_block = p0 // ratio, (p0 + M) // ratio
        if end_block > start_block:
            add = mx.array(kv_new[:, :end_block - start_block, :] + 0.5)
            c.compress[i] = add if c.compress[i] is None else mx.concatenate([c.compress[i], add], axis=1)
            c.keys[i] = add if c.keys[i] is None else mx.concatenate([c.keys[i], add], axis=1)
        end = p0 + M
        tail = end % ratio
        kv = np.zeros((1, ratio, 3), dtype=np.float32)
        sc_s = np.full((1, ratio, 3), -np.inf, dtype=np.float32)
        if tail:
            kv[:, :tail] = kv_new[:, M - tail:M, :]
            sc_s[:, :tail] = sc_new[:, M - tail:M, :]
        c.kv_state[i] = mx.array(kv)
        c.score_state[i] = mx.array(sc_s)
        c._verify_comp_kv[i] = mx.array(kv_new)
        c._verify_comp_sc[i] = mx.array(sc_new)
    c.offset = p0 + M
    c._verify_p0 = p0
    c._verify_M = M
    c._rewound_snap_id = None


def _compare(a, b):
    assert a.offset == b.offset
    for i in range(a.n_layers):
        for f in ("window", "compress", "keys", "kv_state", "score_state"):
            assert _arrays_equal(getattr(a, f)[i], getattr(b, f)[i]), (f, i)


def _pair(p0):
    a, new_a = _pre_cache(p0, 11 + p0)
    b, new_b = _pre_cache(p0, 11 + p0)
    for i in new_a:
        np.testing.assert_array_equal(new_a[i][0], new_b[i][0])
        np.testing.assert_array_equal(new_a[i][1], new_b[i][1])
    return a, b, new_a


@pytest.mark.parametrize("p0", [6, 8])
@pytest.mark.parametrize("keep", [0, 1, 2, 3, 4])
def test_mla_dsa_light_rewind_bit_exact_with_full_snapshot(p0, keep):
    M = 4
    a, b, new = _pair(p0)
    full_snap = b.clone()
    a._light_verify = True
    a.record_light_verify(p0, M, 1)
    _apply_verify(a, p0, M, new)
    _apply_verify(b, p0, M, new)
    assert b.rewind_from(full_snap, p0, keep) is True
    assert a.rewind_from_light({"n": p0}, p0, keep) is True
    _compare(a, b)
    # next appends stay bit-identical
    for c in (a, b):
        c.append_compressed(0, mx.ones((1, 1, 3), dtype=mx.float32))
        c.append_index_keys(0, mx.ones((1, 1, 3), dtype=mx.float32))
    _compare(a, b)


def _pre_cache_packed(p0, seed):
    from kyojin_core.backends.mlx_mla_dsa import _DSA
    from kyojin_core.ext.mlx import fp4pool as _FP

    rng = np.random.default_rng(seed)
    n_layers, ratio, w, hd = 2, 4, 8, 32
    c = MlaDsaCache(n_layers, (ratio, ratio), w)
    c.offset = p0
    new = {}
    n_comp = p0 // ratio
    for i in range(n_layers):
        c.window[i] = mx.array(rng.normal(size=(1, w, hd)).astype(np.float32))
        if n_comp > 0:
            pool = _DSA.fq4_pool(mx.array(rng.normal(size=(1, n_comp, hd)).astype(np.float16)))
            idx = _DSA.fq4_keys(mx.array(rng.normal(size=(1, n_comp, hd)).astype(np.float16))).astype(mx.float16)
            c.append_compressed(i, pool)
            c.append_index_keys(i, idx)
            assert isinstance(_peek(c.compress, i), _FP._Pk) and isinstance(_peek(c.keys, i), _FP._Pk)
        slot = p0 % ratio
        kv = np.zeros((1, ratio, hd), dtype=np.float32)
        sc = np.full((1, ratio, hd), -np.inf, dtype=np.float32)
        if slot:
            kv[:, :slot] = rng.normal(size=(1, slot, hd)).astype(np.float32)
            sc[:, :slot] = rng.normal(size=(1, slot, hd)).astype(np.float32)
        c.kv_state[i] = mx.array(kv)
        c.score_state[i] = mx.array(sc)
        new[i] = (rng.normal(size=(1, 8, hd)).astype(np.float32), rng.normal(size=(1, 8, hd)).astype(np.float32))
    return c, new


def _apply_verify_packed(c, p0, M, new):
    from kyojin_core.backends.mlx_mla_dsa import _DSA

    ratio, w = c.compress_ratios[0], c.window_size
    idxs = mx.arange(p0, p0 + M, dtype=mx.int32) % w
    for i in range(c.n_layers):
        kv_new, sc_new = new[i]
        ring = c.window[i][...]
        ring[:, idxs, :] = mx.array(kv_new[:, :M, :])
        c.window[i] = ring
        n_add = (p0 + M) // ratio - p0 // ratio
        for j in range(n_add):
            row = mx.array(kv_new[:, j:j + 1, :].astype(np.float16))
            c.append_compressed(i, _DSA.fq4_pool(row))
            c.append_index_keys(i, _DSA.fq4_keys(row).astype(mx.float16))
        end = p0 + M
        tail = end % ratio
        kv = np.zeros((1, ratio, 32), dtype=np.float32)
        sc_s = np.full((1, ratio, 32), -np.inf, dtype=np.float32)
        if tail:
            kv[:, :tail] = kv_new[:, M - tail:M, :]
            sc_s[:, :tail] = sc_new[:, M - tail:M, :]
        c.kv_state[i] = mx.array(kv)
        c.score_state[i] = mx.array(sc_s)
        c._verify_comp_kv[i] = mx.array(kv_new)
        c._verify_comp_sc[i] = mx.array(sc_new)
    c.offset = p0 + M
    c._verify_p0 = p0
    c._verify_M = M
    c._rewound_snap_id = None


@pytest.mark.parametrize("p0", [6, 8])
@pytest.mark.parametrize("keep", [0, 1, 2, 3, 4])
def test_mla_dsa_packed_light_rewind_matches_full_and_stays_packed(p0, keep):
    from kyojin_core.ext.mlx import fp4pool as _FP

    M = 4
    a, new_a = _pre_cache_packed(p0, 21 + p0)
    b, new_b = _pre_cache_packed(p0, 21 + p0)
    for i in new_a:
        np.testing.assert_array_equal(new_a[i][0], new_b[i][0])
        np.testing.assert_array_equal(new_a[i][1], new_b[i][1])
    full_snap = b.clone()
    a._light_verify = True
    a.record_light_verify(p0, M, 1)
    _apply_verify_packed(a, p0, M, new_a)
    _apply_verify_packed(b, p0, M, new_b)
    before = {}
    for c, tag in ((a, "a"), (b, "b")):
        for i in range(c.n_layers):
            for f in ("compress", "keys"):
                raw = _peek(getattr(c, f), i)
                before[(tag, f, i)] = (raw.codes, raw.scales) if raw is not None else None
    assert b.rewind_from(full_snap, p0, keep) is True
    assert a.rewind_from_light({"n": p0}, p0, keep) is True
    for i in range(a.n_layers):
        for f in ("compress", "keys"):
            ea, eb = _peek(getattr(a, f), i), _peek(getattr(b, f), i)
            assert type(ea) is type(eb), (f, i, type(ea), type(eb))
            if ea is not None:
                assert isinstance(ea, _FP._Pk), (f, i, type(ea))
                assert (ea.n, ea.tn) == (eb.n, eb.tn), (f, i, ea.n, eb.n, ea.tn, eb.tn)
                ba, bb = before[("a", f, i)], before[("b", f, i)]
                assert ba is not None and bb is not None
                assert ea.codes is ba[0] and ea.scales is ba[1], (f, i, "light rewind unpacked/repacked packed slots")
                if keep > 0:
                    assert eb.codes is bb[0] and eb.scales is bb[1], (f, i, "full rewind repacked")
    _compare(a, b)
    for c in (a, b):
        c.append_compressed(0, mx.ones((1, 1, 32), dtype=mx.float16))
        c.append_index_keys(0, mx.ones((1, 1, 32), dtype=mx.float16))
    _compare(a, b)


@pytest.mark.parametrize("p0", [6, 8])
def test_mla_dsa_packed_light_restore_matches_full(p0):
    from kyojin_core.ext.mlx import fp4pool as _FP

    M = 4
    a, new_a = _pre_cache_packed(p0, 31 + p0)
    b, new_b = _pre_cache_packed(p0, 31 + p0)
    full_snap = b.clone()
    a._light_verify = True
    a.record_light_verify(p0, M, 1)
    _apply_verify_packed(a, p0, M, new_a)
    _apply_verify_packed(b, p0, M, new_b)
    before = {}
    for c, tag in ((a, "a"), (b, "b")):
        for i in range(c.n_layers):
            for f in ("compress", "keys"):
                raw = _peek(getattr(c, f), i)
                before[(tag, f, i)] = (raw.codes, raw.scales) if raw is not None else None
    b.restore_from(full_snap)
    assert a.restore_from_light({"n": p0}) is True
    for i in range(a.n_layers):
        for f in ("compress", "keys"):
            ea = _peek(getattr(a, f), i)
            if ea is not None:
                assert isinstance(ea, _FP._Pk), (f, i, type(ea))
                assert ea.tn == 0
                ba = before[("a", f, i)]
                assert ba is not None and ea.codes is ba[0] and ea.scales is ba[1], (f, i, "light restore unpacked/repacked packed slots")
    _compare(a, b)


@pytest.mark.parametrize("p0", [6, 8])
def test_mla_dsa_light_restore_bit_exact_with_full_snapshot(p0):
    M = 4
    a, b, new = _pair(p0)
    full_snap = b.clone()
    a._light_verify = True
    a.record_light_verify(p0, M, 1)
    _apply_verify(a, p0, M, new)
    _apply_verify(b, p0, M, new)
    b.restore_from(full_snap)
    assert a.restore_from_light({"n": p0}) is True
    _compare(a, b)


class _TinyEx:
    def __init__(self):
        self.E = mx.array(np.eye(8, dtype=np.float32))
        self.state = {"x": mx.zeros((1,), dtype=mx.float32)}

    def run(self, tokens, pos, head_rows="last"):
        self.state["x"] = self.state["x"] + 1.0
        lg = self.E[tokens]
        return {"logits": lg if head_rows == "all" else lg[-1:]}


@pytest.mark.parametrize("compile", [False, True])
def test_stepper_verify_argmax_one_eval_and_greedy_parity(compile, monkeypatch):
    st = Stepper(_TinyEx(), compile=compile, chunk=8)
    st.prefill([0, 1, 2, 3])
    ids = [1, 4, 2, 7, 0]
    st.verify_argmax(ids)                                              # trace / warm the bucket
    calls = []
    real_eval = mx.eval

    def count_eval(*a, **k):
        calls.append(a)
        return real_eval(*a, **k)

    monkeypatch.setattr(mx, "eval", count_eval)
    got = st.verify_argmax(ids)
    assert got == ids                                                  # E is identity: row argmax == input token
    assert len(calls) == 1


def _pre_cache_ds41(p0, seed, ratios=(0, 2, 2, 1, 1), window=8, hd=32):
    from kyojin_core.backends.mlx_mla_dsa import _DSA

    rng = np.random.default_rng(seed)
    c = MlaDsaCache(len(ratios), ratios, window)
    c.offset = p0
    new = {}
    for i, r in enumerate(ratios):
        c.window[i] = mx.array(rng.normal(size=(1, window, hd)).astype(np.float32))
        if r > 0:
            nc = p0 // r
            if nc:
                c.append_compressed(i, _DSA.fq4_pool(mx.array(rng.normal(size=(1, nc, hd)).astype(np.float16))))
                c.append_index_keys(i, _DSA.fq4_keys(mx.array(rng.normal(size=(1, nc, hd)).astype(np.float16))).astype(mx.float16))
            if r > 1:
                slot = p0 % r
                kv = np.zeros((1, r, hd), dtype=np.float32)
                sc = np.full((1, r, hd), -np.inf, dtype=np.float32)
                if slot:
                    kv[:, :slot] = rng.normal(size=(1, slot, hd))
                    sc[:, :slot] = rng.normal(size=(1, slot, hd))
                c.kv_state[i] = mx.array(kv)
                c.score_state[i] = mx.array(sc)
        new[i] = (rng.normal(size=(1, 8, hd)).astype(np.float32), rng.normal(size=(1, 8, hd)).astype(np.float32))
    mx.eval(c.window, *[x for x in c.kv_state if x is not None], *[x for x in c.score_state if x is not None])
    return c, new


def _apply_verify_ds41(c, p0, M, new, ratios):
    from kyojin_core.backends.mlx_mla_dsa import _DSA

    width = c.window_size
    idxs = mx.arange(p0, p0 + M, dtype=mx.int32) % width

    def packed_row(rows):
        arr = rows.astype(mx.float16)
        return _DSA.fq4_pool(arr), _DSA.fq4_keys(arr).astype(mx.float16)

    for i, r in enumerate(ratios):
        kvn, scn = mx.array(new[i][0]), mx.array(new[i][1])
        ring = c.window[i][...]
        ring[:, idxs, :] = mx.array(kvn[:, :M, :])
        c.window[i] = ring
        if r == 0:
            continue
        if r == 1:
            for j in range(M):
                p, k = packed_row(kvn[:, j:j + 1, :])
                c.append_compressed(i, p)
                c.append_index_keys(i, k)
            continue
        c._verify_comp_kv[i] = mx.array(kvn)
        c._verify_comp_sc[i] = mx.array(scn)
        n_add = (p0 + M) // r - p0 // r
        for j in range(n_add):
            p, k = packed_row(kvn[:, j:j + 1, :])
            c.append_compressed(i, p)
            c.append_index_keys(i, k)
        end = p0 + M
        block_start = end - end % r
        snap_blk = p0 - p0 % r
        kv_rows, sc_rows = [], []
        for pos in range(block_start, block_start + r):
            if pos < p0:
                j = pos - snap_blk
                kv_rows.append(c.kv_state[i][:, j:j + 1, :])
                sc_rows.append(c.score_state[i][:, j:j + 1, :])
            elif pos < end:
                j = pos - p0
                kv_rows.append(kvn[:, j:j + 1, :])
                sc_rows.append(scn[:, j:j + 1, :])
            else:
                kv_rows.append(mx.zeros((1, 1, kvn.shape[-1]), mx.float32))
                sc_rows.append(mx.full((1, 1, scn.shape[-1]), -mx.inf, mx.float32))
        c.kv_state[i] = mx.concatenate(kv_rows, axis=1)
        c.score_state[i] = mx.concatenate(sc_rows, axis=1)
    c.offset = p0 + M
    c._verify_p0 = p0
    c._verify_M = M
    c._rewound_snap_id = None


@pytest.mark.parametrize("p0", [6, 8, 317])
def test_ds41_ratio_mixed_multiround_light_rewind_matches_full(p0, monkeypatch):
    """Repeated draft -> reject -> light rewind -> verify on DS4.1 ratio-mixed FP4 pool (0/2/1) with prefix snapshot segments."""
    from kyojin_core.ext.mlx import fp4pool as _FP

    monkeypatch.setattr(_FP, "SEG", 4)
    ratios = (0, 2, 2, 1, 1)
    a, _ = _pre_cache_ds41(p0, 101 + p0, ratios)
    b, _ = _pre_cache_ds41(p0, 101 + p0, ratios)
    prefix_snaps = [a.clone(), b.clone()]                              # populate live segment metadata like a prefix snapshot
    rng = np.random.default_rng(900 + p0)
    for _ in range(12):
        M = int(rng.integers(2, 9))
        keep = int(rng.integers(0, M + 1))
        cur = a.offset
        new = {i: (rng.normal(size=(1, 8, 32)).astype(np.float32), rng.normal(size=(1, 8, 32)).astype(np.float32)) for i in range(len(ratios))}
        full_snap = b.clone()
        a._light_verify = True
        a.record_light_verify(cur, M, 1)
        _apply_verify_ds41(a, cur, M, new, ratios)
        _apply_verify_ds41(b, cur, M, new, ratios)
        if keep < M:
            assert b.rewind_from(full_snap, cur, keep) is True
            if not a.rewind_from_light({"n": cur}, cur, keep):
                assert a.restore_from_light({"n": cur}) is True
        _compare(a, b)
    row = mx.ones((1, 1, 32), dtype=mx.float16)
    for c in (a, b):
        for i, r in enumerate(ratios):
            if r > 0:
                c.append_compressed(i, row)
                c.append_index_keys(i, row)
    _compare(a, b)
    assert prefix_snaps
