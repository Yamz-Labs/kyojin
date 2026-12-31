# SPDX-License-Identifier: MIT
"""Parity + memory semantics of the compressed KV pool / index keys wired into MlaDsaCache (fp4pool slots, COW prefix snapshots)."""
from __future__ import annotations

import copy

import pytest
pytest.importorskip("mlx")
import mlx.core as mx

from kyojin_core.backends.mlx_mla_dsa import _DSA
from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache, MlaDsaState, _SHARED
from kyojin_core.ext.mlx import fp4pool as FP


def _pool_rows(n, d, seed=0):
    mx.random.seed(seed)
    return _DSA.fq4_pool(mx.random.normal((1, n, d)).astype(mx.float16))


def _key_rows(n, d=64, seed=1):
    mx.random.seed(seed)
    x = mx.random.normal((1, n, d)).astype(mx.float16)
    return _DSA.fq4_keys(x).astype(mx.float16)


def _dense_ref(chunks):
    return mx.concatenate(chunks, axis=1)


def test_packed_append_read_bit_exact_and_memory_compressed():
    c = MlaDsaCache(2, [2, 1], 4)
    p_chunks = [_pool_rows(n, 64, seed=10 + i) for i, n in enumerate((7, 9, 263))]
    k_chunks = [_key_rows(n, 64, seed=20 + i) for i, n in enumerate((7, 9, 263))]
    ref_p, ref_k = _dense_ref(p_chunks), _dense_ref(k_chunks)
    for p, k in zip(p_chunks, k_chunks):
        c.append_compressed(0, p)
        c.append_index_keys(0, k)
    out_p, out_k = c.compress[0], c.keys[0]
    mx.eval(out_p, out_k)
    assert isinstance(c.compress.raw(0), FP._Pk)
    assert isinstance(c.keys.raw(0), FP._Pk)
    assert mx.array_equal(out_p, ref_p).item()
    assert mx.array_equal(out_k, ref_k).item()
    # reads never build or keep a dense mirror in MlaDsaCache slots
    assert c.compress.raw(0).mirror is None and c.keys.raw(0).mirror is None
    r = FP.retained_walk(c)
    dense_bytes = ref_p.nbytes + ref_k.nbytes
    assert r["mirror"] == 0
    assert r["counted"] * 3 < dense_bytes                    # ~4.375 bpv vs fp16 => > 3.6x smaller


def test_tiny_dense_tail_checks_t1_appends_in_batches_and_drops():
    c = MlaDsaCache(1, [2], 4)
    first = _pool_rows(4, 64, seed=60)
    c.append_compressed(0, first)
    fk = _key_rows(4, 64, seed=61)
    c.append_index_keys(0, fk)
    p_ref, k_ref = [first], [fk]
    for t in range(600):
        pr = _pool_rows(1, 64, seed=100 + t)
        kr = _key_rows(1, 64, seed=1000 + t)
        p_ref.append(pr)
        k_ref.append(kr)
        c.append_compressed(0, pr)
        c.append_index_keys(0, kr)
    ep, ek = c.compress.raw_get(0), c.keys.raw_get(0)
    assert isinstance(ep, FP._Pk) and isinstance(ek, FP._Pk)
    assert ep.mirror is None and ek.mirror is None and ep.memo is None and ek.memo is None
    assert ep.tn == 600 % 256 and ek.tn == 600 % 256                  # 256-row boundary checks dropped the earlier tails
    assert FP.HITS["tail_check"] >= 4                                # pool + keys checked twice each
    assert FP.HITS["tail_dense"] == 0
    r = FP.retained_walk(c)
    assert r["mirror"] == 0 and r["memo"] == 0
    assert r["tail"] <= 2 * 256 * 64 * 2                              # two 256-row tail buffers, ~64 KiB total
    mx.eval(c.compress.raw(0), c.keys.raw(0))
    assert c.compress.raw_get(0).tail is None and c.compress.raw_get(0).tn == 0
    ref_p, ref_k = _dense_ref(p_ref), _dense_ref(k_ref)
    vp, vk = c.compress_view(0), c.keys_view(0)
    assert isinstance(vp, FP.PackedView) and vp.forced_packed and not vk.forced_packed
    assert vp.n == ref_p.shape[1] and vk.n == ref_k.shape[1]
    assert mx.array_equal(vp.dense(), ref_p).item() and mx.array_equal(vk.dense(), ref_k).item()
    assert c.compress.raw_get(0).mirror is None and c.keys.raw_get(0).mirror is None   # .dense() stays transient (no depthflat mirror)
    assert vp[:1, :10].forced_packed and vp[:1, :10].n == 10


def test_tail_off_grid_converts_to_exact_dense_at_verdict():
    c = MlaDsaCache(1, [1], 4)
    good = _pool_rows(4, 64, seed=70)
    c.append_compressed(0, good)
    assert isinstance(c.compress.raw_get(0), FP._Pk)
    mx.random.seed(71)
    bad = mx.random.normal((1, 1, 64)).astype(mx.float16)             # off the fp4 grid
    c.append_compressed(0, bad)
    assert isinstance(c.compress.raw_get(0), FP._Pk)                 # T=1 append enters the fast tail without a host sync
    c.compress._settle(0)
    assert isinstance(c.compress.raw_get(0), mx.array)               # batch verdict: off grid -> exact dense layer
    ref = mx.concatenate([good, bad], axis=1)
    assert mx.array_equal(c.compress[0], ref).item()


def test_packed_view_compact_remap_matches_dense():
    from kyojin_core.ext.mlx import cdecpack as CD
    c = MlaDsaCache(1, [2], 4)
    p = _pool_rows(12, 64, seed=80)
    c.append_compressed(0, p)
    mx.eval(c.compress[0])
    view, dense = c.compress_view(0), c.compress[0]
    idx = mx.array([[0, 2, -1, 3], [4, 1, 5, 99]], dtype=mx.int32)
    rows, remap = CD.compact(view, idx)
    mx.eval(rows, remap)
    assert rows.shape[0] == 1 and rows.shape[2] == 64
    flat_i, flat_r = idx.reshape(-1), remap.reshape(-1)
    for j in range(8):
        i, r = int(flat_i[j]), int(flat_r[j])
        if 0 <= i < view.n:
            assert r >= 0 and mx.array_equal(rows[0, r], dense[0, i]).item()
        else:
            assert r == -1


def test_prefill_sized_append_stays_packed_without_dense_readback():
    c = MlaDsaCache(1, [1], 4)
    a = _pool_rows(300, 64, seed=72)
    c.append_compressed(0, a)
    b = _pool_rows(300, 64, seed=73)
    c.append_compressed(0, b)
    e = c.compress.raw_get(0)
    assert isinstance(e, FP._Pk) and e.tail is None and e.tn == 0 and e.memo is None and e.mirror is None
    assert mx.array_equal(c.compress_view(0).dense(), mx.concatenate([a, b], axis=1)).item()


def test_off_grid_dense_fallback_stays_exact():
    c = MlaDsaCache(1, [1], 4)
    mx.random.seed(7)
    x = mx.random.normal((1, 20, 64)).astype(mx.float16)
    y = mx.random.normal((1, 20, 64)).astype(mx.float16)
    c.append_compressed(0, x)
    c.append_index_keys(0, y)
    mx.eval(c.compress[0], c.keys[0])
    assert isinstance(c.compress.raw(0), mx.array)
    assert isinstance(c.keys.raw(0), mx.array)
    assert mx.array_equal(c.compress[0], x).item() and mx.array_equal(c.keys[0], y).item()


def test_prefix_snapshot_segments_are_shared_and_immutable(monkeypatch):
    monkeypatch.setattr(FP, "SEG", 4)
    c = MlaDsaCache(1, [1], 4)
    head = _pool_rows(10, 64, seed=30)
    hk = _key_rows(10, 64, seed=31)
    c.append_compressed(0, head)
    c.append_index_keys(0, hk)
    snap1 = c.clone()
    e1 = snap1.compress.raw(0)
    assert isinstance(e1, FP.SegSnapPk) and len(e1.segs) >= 2
    # append more to the live cache; older snapshot segments stay shared and unchanged
    tail = _pool_rows(8, 64, seed=32)
    tk = _key_rows(8, 64, seed=33)
    c.append_compressed(0, tail)
    c.append_index_keys(0, tk)
    snap2 = c.clone()
    e2 = snap2.compress.raw(0)
    assert isinstance(e2, FP.SegSnapPk)
    assert e1.segs[0] is e2.segs[0]
    assert snap1.compress.raw(0).segs[0] is e2.segs[0]
    assert mx.array_equal(snap1.compress[0], head).item()
    assert mx.array_equal(snap1.keys[0], hk).item()
    assert mx.array_equal(snap2.compress[0], mx.concatenate([head, tail], axis=1)).item()
    assert mx.array_equal(snap2.keys[0], mx.concatenate([hk, tk], axis=1)).item()
    # restore into a fresh live cache: thawed to a live _Pk, same bits, independent from the snapshot
    d = MlaDsaCache(1, [1], 4)
    d.restore_from(snap1)
    assert isinstance(d.compress.raw(0), FP._Pk) and isinstance(d.keys.raw(0), FP._Pk)
    assert mx.array_equal(d.compress[0], head).item() and mx.array_equal(d.keys[0], hk).item()
    more = _pool_rows(3, 64, seed=34)
    mk = _key_rows(3, 64, seed=35)
    d.append_compressed(0, more)
    d.append_index_keys(0, mk)
    assert mx.array_equal(d.compress[0], mx.concatenate([head, more], axis=1)).item()
    assert mx.array_equal(d.keys[0], mx.concatenate([hk, mk], axis=1)).item()
    assert mx.array_equal(snap1.compress[0], head).item()       # snapshot untouched by restore/append


def test_packed_rewind_and_followup_append():
    c = MlaDsaCache(1, [1], 4)
    p = _pool_rows(8, 64, seed=40)
    k = _key_rows(8, 64, seed=41)
    c.append_compressed(0, p)
    c.append_index_keys(0, k)
    snap = c.clone()
    c._verify_p0, c._verify_M = 0, 8
    assert c.rewind_from(snap, 0, 3)
    assert c.offset == 3
    assert isinstance(c.compress.raw(0), FP._Pk) and isinstance(c.keys.raw(0), FP._Pk)
    assert mx.array_equal(c.compress[0], p[:, :3]).item()
    assert mx.array_equal(c.keys[0], k[:, :3]).item()
    p2, k2 = _pool_rows(2, 64, seed=42), _key_rows(2, 64, seed=43)
    c.append_compressed(0, p2)
    c.append_index_keys(0, k2)
    assert mx.array_equal(c.compress[0], mx.concatenate([p[:, :3], p2], axis=1)).item()
    assert mx.array_equal(c.keys[0], mx.concatenate([k[:, :3], k2], axis=1)).item()


def test_state_deepcopy_snapshot_restore_roundtrip():
    _SHARED["last"], _SHARED["cache"] = -1, None
    st = MlaDsaState({"layer": 0, "mla_dsa": {"compress_ratios": [2, 1], "sliding_window": 4}})
    p = _pool_rows(12, 64, seed=50)
    k = _key_rows(12, 64, seed=51)
    st.cache.offset = 12
    st.cache.append_compressed(0, p)
    st.cache.append_index_keys(0, k)
    snap = copy.deepcopy(st)
    assert mx.array_equal(snap.cache.compress[0], p).item()
    # mutate live after snapshot; snapshot stays isolated
    st.cache.append_compressed(0, _pool_rows(4, 64, seed=52))
    assert mx.array_equal(snap.cache.compress[0], p).item()
    restored = copy.deepcopy(snap)
    assert restored.cache.offset == 12
    assert isinstance(restored.cache.compress.raw(0), FP._Pk)
    assert mx.array_equal(restored.cache.compress[0], p).item()
    assert mx.array_equal(restored.cache.keys[0], k).item()
    assert isinstance(snap.cache.compress.raw(0), FP.SegSnapPk)
    _SHARED["last"], _SHARED["cache"] = -1, None


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_prompt_attention_decodes_a_reused_pool_once_same_bits(monkeypatch):
    """attn_prefill over a packed pool: the transient dense decode (rows read many times) and the decode in the gather give the same bits"""
    from kyojin_core.ext.mlx import attn_prefill as AP, fp4pack as F4, pfnomirror as PNF
    if not AP.available():
        pytest.skip("no NAX matmul on this GPU")
    T, H, D, N, W = 128, 64, 512, 300, 128
    codes, scales = F4.pack(_pool_rows(512, D)[0], 16, True)
    assert mx.array_equal(PNF.dense_rows(codes, scales, N)[:N], F4.unpack(codes[:N], scales[:N], 16, True, mx.float16))
    view = FP.PackedView(codes[None], scales[None], N, mx.float16, None, 16, True, True, slots=object)
    q = (mx.random.normal((1, H, T, D), key=mx.random.key(2)) * 0.5).astype(mx.float16)
    window = (mx.random.normal((1, W + T, D), key=mx.random.key(3)) * 0.5).astype(mx.float16)
    idxs = mx.random.randint(0, N, (1, T, 96), key=mx.random.key(4))
    run = lambda: AP.sparse_attention(q, window, view, idxs, 0.0442, mx.zeros((H,)), W)
    calls, real = [], PNF.dense_rows
    monkeypatch.setattr(PNF, "dense_rows", lambda *a: calls.append(a[2]) or real(*a))
    once = run()
    monkeypatch.setattr(AP, "POOL_DENSE_BYTES", 0)
    in_copy = run()
    assert calls == [N]
    assert mx.array_equal(once, in_copy)


def test_rows_with_their_stored_form_append_without_a_host_read(monkeypatch):
    """the fake quant hands its (codes, scales) on: the codes and dense bits of the checked append, and no read-back on any append (first, long chunk, one row)"""
    mx.set_default_device(mx.gpu)                      # the stored form comes from the Metal kernel; the autouse fixture puts the device back
    rows, keys = [], []
    for i, n in enumerate((8, 300, 1)):
        mx.random.seed(80 + i)
        x = mx.random.normal((1, n, 64)).astype(mx.float16)
        rows.append(_DSA.fq4_pool_packed(x))
        keys.append(_DSA.fq4_keys_packed(x))
    assert all(packed is not None for _, packed in rows + keys)
    checked, carried = MlaDsaCache(1, [2], 4), MlaDsaCache(1, [2], 4)
    for (p, _), (k, _) in zip(rows, keys):
        checked.append_compressed(0, p)
        checked.append_index_keys(0, k)

    def read(_):
        raise AssertionError("host read on an append of carried rows")

    with monkeypatch.context() as m:
        m.setattr(mx.array, "__bool__", read)
        for (p, pc), (k, kc) in zip(rows, keys):
            carried.append_compressed(0, p, pc)
            carried.append_index_keys(0, k, kc)
    for name in ("compress", "keys"):
        a, b = getattr(checked, name), getattr(carried, name)
        ea, eb = a.raw(0), b.raw(0)
        assert isinstance(eb, FP._Pk) and eb.n == 309 and eb.tail is None
        assert mx.array_equal(ea.codes[:, :309], eb.codes[:, :309]).item() and mx.array_equal(ea.scales[:, :309], eb.scales[:, :309]).item()
        assert mx.array_equal(a[0].view(mx.uint16), b[0].view(mx.uint16)).item()


def test_a_block_that_rounds_twice_keeps_its_carried_form():
    """a subnormal E4M3 scale: packing the rounded rows again does not give them back, the form of the first round trip does"""
    mx.set_default_device(mx.gpu)                      # the stored form comes from the Metal kernel; the autouse fixture puts the device back
    x = mx.zeros((1, 1, 16), dtype=mx.float16) + 1.6 * 6 * 2.0 ** -9
    v, packed = _DSA.fq4_pool_packed(x)
    c = MlaDsaCache(1, [2], 4)
    c.append_compressed(0, v, packed)
    assert isinstance(c.compress.raw(0), FP._Pk)
    assert mx.array_equal(c.compress[0], v).item()
    assert not mx.array_equal(FP.fp4pack.round_trip(v, 16, True)[2], v).item()
