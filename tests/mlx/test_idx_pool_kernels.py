# SPDX-License-Identifier: MIT
"""Pooled indexer scoring kernels (idx_score.scores_pooled): constant O(1) Metal buffer count for any S.
Verifies bit-exact parity against scores_sessions over dense keys / (codes, scales) pairs (chunked by SESS_MAX=9 when S > 9)
for both dense and packed fp4 keys, with and without cand_pool, at S = 1, 8, 9, 32, 64, 100.
Prints microbench timings comparing 1 pooled launch vs chunked SESS_MAX=9 launches at S = 32, 64, 100."""
import time

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)


def _make_idx_sessions(S: int, seed: int, masked: bool = False, packed: bool = False):
    from kyojin_core.ext.mlx import fp4pack
    rng = np.random.default_rng(seed)
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    ns = tuple(int(rng.integers(65, 3000)) for _ in range(S))
    qs = f16(S, 32, 128)
    ws = f16(S, 32)
    keys_list = []
    codes_list = []
    scales_list = []
    cands_list = [] if masked else None
    tbl_rows = []
    off = 0
    for r, n in enumerate(ns):
        cap = n + int(rng.integers(0, 40))
        k = f16(cap, 128)
        keys_list.append(k)
        if packed:
            c, sc = fp4pack.pack(k, 32, False)
            codes_list.append(c)
            scales_list.append(sc)
        if masked:
            cm = mx.array(np.repeat(rng.random(-(-n // 8)) < 0.7, 8)[:cap])
            if cm.shape[0] < cap:
                cm = mx.concatenate([cm, mx.zeros((cap - cm.shape[0],), dtype=mx.bool_)], axis=0)
            cands_list.append(cm)
        tbl_rows.append([off, n, off if masked else 0, 0])
        off += cap
    keys_pool = mx.concatenate(keys_list, axis=0)
    cand_pool = mx.concatenate(cands_list, axis=0) if masked else None
    tbl = mx.array(tbl_rows, dtype=mx.int32)
    lens = mx.array(list(ns), dtype=mx.int32)
    out = dict(
        S=S, ns=ns, max_n=max(ns), qs=qs, ws=ws,
        keys_list=keys_list, keys_pool=keys_pool,
        cands_list=cands_list, cand_pool=cand_pool,
        tbl=tbl, lens=lens,
    )
    if packed:
        out["codes_list"] = codes_list
        out["scales_list"] = scales_list
        out["cod_pool"] = mx.concatenate(codes_list, axis=0)
        out["sca_pool"] = mx.concatenate(scales_list, axis=0)
    return out


def _chunked_scores_sessions(IS, d, packed: bool):
    S = d["S"]
    step = IS.SESS_MAX
    rows = []
    for i in range(0, S, step):
        j = min(i + step, S)
        cands = d["cands_list"][i:j] if d["cands_list"] is not None else None
        keys = list(zip(d["codes_list"][i:j], d["scales_list"][i:j])) if packed else d["keys_list"][i:j]
        sc, tm = IS.scores_sessions(d["qs"][i:j], d["ws"][i:j], keys, d["lens"][i:j], d["ns"][i:j], cands)
        rows.append((sc, tm, j - i))
    return rows


def _assert_bitwise_parity(got_sc, got_tm, ref_chunks, ns, label: str):
    mx.eval(got_sc)
    for sc, _, _ in ref_chunks:
        mx.eval(sc)
    got_np = np.array(got_sc)
    r = 0
    for sc, tm, cnt in ref_chunks:
        ref_np = np.array(sc)
        for u in range(cnt):
            n = ns[r]
            g = got_np[r * got_tm : r * got_tm + n]
            f = ref_np[u * tm : u * tm + n]
            assert np.array_equal(g.view(np.uint16), f.view(np.uint16)), (
                f"{label} mismatch at row={r}, n={n}, max_diff={np.max(np.abs(g.astype(np.float32) - f.astype(np.float32)))}"
            )
            r += 1


@pytest.mark.parametrize("S", [1, 8, 9, 32, 64, 100])
@pytest.mark.parametrize("masked", [False, True])
def test_scores_pooled_dense_bitwise_vs_sessions(S, masked):
    from kyojin_core.ext.mlx import idx_score as IS
    d = _make_idx_sessions(S, seed=1000 + 2 * S + int(masked), masked=masked, packed=False)
    ref = _chunked_scores_sessions(IS, d, packed=False)
    got, tm = IS.scores_pooled(d["qs"], d["ws"], d["keys_pool"], d["tbl"], d["max_n"], cand_pool=d["cand_pool"])
    _assert_bitwise_parity(got, tm, ref, d["ns"], f"dense S={S} masked={masked}")


@pytest.mark.parametrize("S", [1, 8, 9, 32, 64, 100])
@pytest.mark.parametrize("masked", [False, True])
def test_scores_pooled_packed_bitwise_vs_sessions(S, masked):
    from kyojin_core.ext.mlx import idx_score as IS
    d = _make_idx_sessions(S, seed=2000 + 2 * S + int(masked), masked=masked, packed=True)
    ref = _chunked_scores_sessions(IS, d, packed=True)
    got, tm = IS.scores_pooled(d["qs"], d["ws"], (d["cod_pool"], d["sca_pool"]), d["tbl"], d["max_n"], cand_pool=d["cand_pool"])
    _assert_bitwise_parity(got, tm, ref, d["ns"], f"packed S={S} masked={masked}")


def test_scores_pooled_buffer_counts(monkeypatch):
    """the pooled indexer kernels bind O(1) buffers (dense NAX 5, dense 6, packed 7 with the output) with no _shape argument"""
    from kyojin_core.ext.mlx import idx_score as IS
    built, real = [], IS.KN._kern

    def kern(key, name, ins, outs, source, header=None, **kw):
        built.append((len(ins) + len(outs), source() if callable(source) else source))
        return real(key, name, ins, outs, source, header, **kw)
    monkeypatch.setattr(IS.KN, "_kern", kern)
    d = _make_idx_sessions(2, seed=42, masked=True, packed=True)
    g1, _ = IS.scores_pooled(d["qs"], d["ws"], d["keys_pool"], d["tbl"], d["max_n"], cand_pool=None)
    g2, _ = IS.scores_pooled(d["qs"], d["ws"], d["keys_pool"], d["tbl"], d["max_n"], cand_pool=d["cand_pool"])
    g3, _ = IS.scores_pooled(d["qs"], d["ws"], (d["cod_pool"], d["sca_pool"]), d["tbl"], d["max_n"], cand_pool=d["cand_pool"])
    mx.eval(g1, g2, g3)
    assert [n for n, _ in built] == [5 if IS._nax() else 6, 6, 7]
    assert not any("_shape" in src for _, src in built)


@pytest.mark.parametrize("S", [32, 64, 100])
def test_microbench_scores_pooled_vs_chunked(S):
    """Benchmark 1 pooled launch vs chunked SESS_MAX=9 launches (informational timing, always passes)."""
    from kyojin_core.ext.mlx import idx_score as IS
    d_unmasked = _make_idx_sessions(S, seed=3000 + S, masked=False, packed=True)
    d_masked = _make_idx_sessions(S, seed=4000 + S, masked=True, packed=True)

    def _time_ms(fn, warmup=3, iters=15):
        for _ in range(warmup):
            res = fn()
            mx.eval(*(r[0] for r in res) if isinstance(res, list) else (res[0],))
        t0 = time.perf_counter()
        for _ in range(iters):
            res = fn()
            mx.eval(*(r[0] for r in res) if isinstance(res, list) else (res[0],))
        return (time.perf_counter() - t0) * 1e3 / iters

    n_chunks = -(-S // IS.SESS_MAX)
    dn_c = _time_ms(lambda: _chunked_scores_sessions(IS, d_unmasked, packed=False))
    dn_p = _time_ms(lambda: IS.scores_pooled(d_unmasked["qs"], d_unmasked["ws"], d_unmasked["keys_pool"], d_unmasked["tbl"], d_unmasked["max_n"]))
    dm_c = _time_ms(lambda: _chunked_scores_sessions(IS, d_masked, packed=False))
    dm_p = _time_ms(lambda: IS.scores_pooled(d_masked["qs"], d_masked["ws"], d_masked["keys_pool"], d_masked["tbl"], d_masked["max_n"], cand_pool=d_masked["cand_pool"]))
    pn_c = _time_ms(lambda: _chunked_scores_sessions(IS, d_unmasked, packed=True))
    pn_p = _time_ms(lambda: IS.scores_pooled(d_unmasked["qs"], d_unmasked["ws"], (d_unmasked["cod_pool"], d_unmasked["sca_pool"]), d_unmasked["tbl"], d_unmasked["max_n"]))
    pm_c = _time_ms(lambda: _chunked_scores_sessions(IS, d_masked, packed=True))
    pm_p = _time_ms(lambda: IS.scores_pooled(d_masked["qs"], d_masked["ws"], (d_masked["cod_pool"], d_masked["sca_pool"]), d_masked["tbl"], d_masked["max_n"], cand_pool=d_masked["cand_pool"]))

    print(
        f"\n[bench S={S} chunks={n_chunks}] "
        f"dense_nomask: {dn_c:.3f}ms -> {dn_p:.3f}ms ({dn_c / dn_p:.2f}x) | "
        f"dense_mask: {dm_c:.3f}ms -> {dm_p:.3f}ms ({dm_c / dm_p:.2f}x) | "
        f"packed_nomask: {pn_c:.3f}ms -> {pn_p:.3f}ms ({pn_c / pn_p:.2f}x) | "
        f"packed_mask: {pm_c:.3f}ms -> {pm_p:.3f}ms ({pm_c / pm_p:.2f}x)"
    )
