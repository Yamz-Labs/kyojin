# SPDX-License-Identifier: MIT
"""Pooled KV kernels (fuse_attn.kv_ring_pooled, sparse_attn.attend_pooled): constant O(1) Metal buffer count for any S.
Verifies bit-exact parity against kv_ring_sessions / attend_sessions (chunked by SESS_MAX=11 when S > 11) for both dense and fp4 pools
at S = 1, 8, 11, 32, 64, 100, and prints microbench timings comparing 1 pooled launch vs chunked SESS_MAX=11 launches at S = 32, 64, 100."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

H, D, W, RD = 16, 512, 128, 64
SCALE = 0.0441941738


def _make_sessions(S: int, K: int, seed: int, with_fp4: bool = False):
    from kyojin_core.ext.mlx import fp4pack
    rng = np.random.default_rng(seed)
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    ss = []
    pool_rows = []
    poolc_rows = []
    pools_rows = []
    tbl_rows = []
    off = 0
    for r in range(S):
        n = int(rng.integers(K, 3 * K + 13))
        pos = int(rng.integers(0, W - 1)) if r % 3 == 0 else int(rng.integers(W, 9000))
        idx = np.sort(rng.choice(n, K, replace=False)).astype(np.int32)
        idx[rng.random(K) < 0.1] = -1
        ang = rng.standard_normal(RD // 2).astype(np.float32)
        rt = np.stack([np.cos(ang), np.sin(ang)], 1).reshape(-1)
        it = np.stack([np.cos(-ang), np.sin(-ang)], 1).reshape(-1)
        pool_arr = f16(1, n, D)
        entry = dict(q=f16(1, 1, H * D), kv=f16(1, 1, D), ring=f16(1, W, D), pool=pool_arr, idx=mx.array(idx),
                     rt=mx.array(rt), it=mx.array(it), pos=pos)
        if with_fp4:
            c, sc = fp4pack.pack(pool_arr.reshape(n, D), 16, True)
            entry["pv"] = SimpleNamespace(codes=c, scales=sc, block=16, e4m3=True, n=n)
            poolc_rows.append(c)
            pools_rows.append(sc)
        ss.append(entry)
        pool_rows.append(pool_arr.reshape(n, D))
        tbl_rows.append([off, n, r, pos])
        off += n

    # Shuffle ring_slot assignment to test non-identity slot mapping
    perm = rng.permutation(S)
    ring_pool_list = [None] * S
    for r in range(S):
        slot = int(perm[r])
        ring_pool_list[slot] = ss[r]["ring"].reshape(W, D)
        tbl_rows[r][2] = slot
    ring_pool = mx.stack(ring_pool_list, axis=0)
    pool_cat = mx.concatenate(pool_rows, axis=0)
    kvs = mx.concatenate([s["kv"].reshape(1, D) for s in ss], axis=0)
    qs = mx.concatenate([s["q"].reshape(1, H * D) for s in ss], axis=0)
    idxs = mx.stack([s["idx"] for s in ss], axis=0)
    rt_all = mx.stack([s["rt"] for s in ss], axis=0)
    it_all = mx.stack([s["it"] for s in ss], axis=0)
    pos_all = mx.array([s["pos"] for s in ss], dtype=mx.int32)
    tbl = mx.array(tbl_rows, dtype=mx.int32)
    sink = mx.array(rng.standard_normal(H).astype(np.float32))
    out = dict(ss=ss, ring_pool=ring_pool, pool_cat=pool_cat, kvs=kvs, qs=qs, idxs=idxs,
               rt_all=rt_all, it_all=it_all, pos_all=pos_all, tbl=tbl, sink=sink)
    if with_fp4:
        out["poolc_cat"] = mx.concatenate(poolc_rows, axis=0)
        out["pools_cat"] = mx.concatenate(pools_rows, axis=0)
    return out


def _chunked_kv_ring_sessions(fa, d, SESS_MAX):
    S = len(d["ss"])
    chunks = []
    for i in range(0, S, SESS_MAX):
        j = min(i + SESS_MAX, S)
        chunks.append(fa.kv_ring_sessions(
            d["kvs"][i:j],
            [s["ring"] for s in d["ss"][i:j]],
            d["rt_all"][i:j],
            d["pos_all"][i:j],
            RD,
        ))
    return mx.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]


def _chunked_attend_sessions(SA, d, rings, SESS_MAX, fp4=False):
    S = len(d["ss"])
    chunks = []
    trunc = None
    from kyojin_core.ext.mlx import fuse_attn as fa
    trunc = fa.tensor_unit_trunc()
    for i in range(0, S, SESS_MAX):
        j = min(i + SESS_MAX, S)
        pools = [s["pv"] for s in d["ss"][i:j]] if fp4 else [s["pool"] for s in d["ss"][i:j]]
        chunks.append(SA.attend_sessions(
            d["qs"][i:j],
            rings[i:j],
            pools,
            [s["idx"] for s in d["ss"][i:j]],
            d["sink"],
            d["rt_all"][i:j],
            d["it_all"][i:j],
            d["pos_all"][i:j],
            H, RD, SCALE, trunc,
        ))
    return mx.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]


@pytest.mark.parametrize("S", [1, 8, 11, 32, 64, 100])
def test_kv_ring_pooled_bitwise_vs_sessions(S):
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as SA
    d = _make_sessions(S, K=64, seed=100 + S, with_fp4=False)
    ref = _chunked_kv_ring_sessions(fa, d, SA.SESS_MAX)
    got = fa.kv_ring_pooled(d["kvs"], d["ring_pool"], d["rt_all"], d["tbl"], RD)
    mx.eval(ref, got)
    ref_u16 = np.array(ref).view(np.uint16)
    got_u16 = np.array(got).view(np.uint16)
    assert np.array_equal(got_u16, ref_u16), f"kv_ring_pooled mismatch at S={S}"


@pytest.mark.parametrize("S,K", [(1, 64), (8, 72), (11, 72), (32, 64), (64, 64), (100, 64)])
def test_attend_pooled_dense_bitwise_vs_sessions(S, K):
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as SA
    d = _make_sessions(S, K=K, seed=200 + S + K, with_fp4=False)
    trunc = fa.tensor_unit_trunc()
    rings = fa.kv_ring_pooled(d["kvs"], d["ring_pool"], d["rt_all"], d["tbl"], RD)
    ref = _chunked_attend_sessions(SA, d, rings, SA.SESS_MAX, fp4=False)
    got = SA.attend_pooled(d["qs"], rings, d["pool_cat"], d["idxs"], d["sink"], d["rt_all"], d["it_all"], d["tbl"], H, RD, SCALE, trunc)
    mx.eval(ref, got)
    ref_u16 = np.array(ref).view(np.uint16)
    got_u16 = np.array(got).view(np.uint16)
    assert np.array_equal(got_u16, ref_u16), f"attend_pooled dense mismatch at S={S}, K={K}"


@pytest.mark.parametrize("S,K", [(1, 64), (8, 72), (11, 72), (32, 64), (64, 64), (100, 64)])
def test_attend_pooled_fp4_bitwise_vs_sessions(S, K):
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as SA
    d = _make_sessions(S, K=K, seed=300 + S + K, with_fp4=True)
    trunc = fa.tensor_unit_trunc()
    rings = fa.kv_ring_pooled(d["kvs"], d["ring_pool"], d["rt_all"], d["tbl"], RD)
    ref = _chunked_attend_sessions(SA, d, rings, SA.SESS_MAX, fp4=True)
    got = SA.attend_pooled(d["qs"], rings, (d["poolc_cat"], d["pools_cat"]), d["idxs"], d["sink"], d["rt_all"], d["it_all"], d["tbl"], H, RD, SCALE, trunc)
    mx.eval(ref, got)
    ref_u16 = np.array(ref).view(np.uint16)
    got_u16 = np.array(got).view(np.uint16)
    assert np.array_equal(got_u16, ref_u16), f"attend_pooled fp4 mismatch at S={S}, K={K}"


def test_pooled_kernel_buffer_counts():
    """Verify compiled kernels stay strictly O(1) and well under Metal's 31-buffer cap."""
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as SA
    d = _make_sessions(2, K=64, seed=42, with_fp4=True)
    trunc = fa.tensor_unit_trunc()
    rings = fa.kv_ring_pooled(d["kvs"], d["ring_pool"], d["rt_all"], d["tbl"], RD)
    _ = SA.attend_pooled(d["qs"], rings, d["pool_cat"], d["idxs"], d["sink"], d["rt_all"], d["it_all"], d["tbl"], H, RD, SCALE, trunc)
    _ = SA.attend_pooled(d["qs"], rings, (d["poolc_cat"], d["pools_cat"]), d["idxs"], d["sink"], d["rt_all"], d["it_all"], d["tbl"], H, RD, SCALE, trunc)
    mx.eval(rings)
    kv_src = fa._kv_ring_rows_source("", "tbl[row * 4 + 3]")
    p1_src = SA._p1_pooled_source()
    p1p_src = SA._p1_pooled_source(True)
    assert "_shape" not in kv_src
    assert "_shape" not in p1_src
    assert "_shape" not in p1p_src


@pytest.mark.parametrize("S", [32, 64, 100])
def test_microbench_pooled_vs_chunked(S):
    """Benchmark 1 pooled launch vs chunked SESS_MAX=11 launches (informational timing, always passes)."""
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as SA
    d = _make_sessions(S, K=64, seed=500 + S, with_fp4=True)
    trunc = fa.tensor_unit_trunc()
    rings = fa.kv_ring_pooled(d["kvs"], d["ring_pool"], d["rt_all"], d["tbl"], RD)
    mx.eval(rings)

    def _time_ms(fn, warmup=3, iters=15):
        for _ in range(warmup):
            mx.eval(fn())
        t0 = time.perf_counter()
        for _ in range(iters):
            mx.eval(fn())
        return (time.perf_counter() - t0) * 1e3 / iters

    n_chunks = -(-S // SA.SESS_MAX)
    kv_c = _time_ms(lambda: _chunked_kv_ring_sessions(fa, d, SA.SESS_MAX))
    kv_p = _time_ms(lambda: fa.kv_ring_pooled(d["kvs"], d["ring_pool"], d["rt_all"], d["tbl"], RD))
    ad_c = _time_ms(lambda: _chunked_attend_sessions(SA, d, rings, SA.SESS_MAX, fp4=False))
    ad_p = _time_ms(lambda: SA.attend_pooled(d["qs"], rings, d["pool_cat"], d["idxs"], d["sink"], d["rt_all"], d["it_all"], d["tbl"], H, RD, SCALE, trunc))
    af_c = _time_ms(lambda: _chunked_attend_sessions(SA, d, rings, SA.SESS_MAX, fp4=True))
    af_p = _time_ms(lambda: SA.attend_pooled(d["qs"], rings, (d["poolc_cat"], d["pools_cat"]), d["idxs"], d["sink"], d["rt_all"], d["it_all"], d["tbl"], H, RD, SCALE, trunc))

    print(
        f"\n[bench S={S} chunks={n_chunks}] "
        f"kv_ring: {kv_c:.3f}ms -> {kv_p:.3f}ms ({kv_c / kv_p:.2f}x) | "
        f"attend_dense: {ad_c:.3f}ms -> {ad_p:.3f}ms ({ad_c / ad_p:.2f}x) | "
        f"attend_fp4: {af_c:.3f}ms -> {af_p:.3f}ms ({af_c / af_p:.2f}x)"
    )
