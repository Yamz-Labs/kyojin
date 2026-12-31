"""Bit-identical test: dsa_attend.attend_sessions with fp4 PackedView pools must match the fp4 attend row-for-row."""
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.mark.parametrize("dense", [(), (2, 3, 4)], ids=["packed", "mixed"])
def test_attend_sessions_packed_matches_attend_packed(dense):
    """mixed: some sessions store their pool dense; the packed ones are not unpacked for it and every row keeps its bits and its place"""
    import types
    from kyojin_core.ext.mlx import cdecpack
    import numpy as np
    from kyojin_core.ext.mlx import sparse_attn as DA, fp4pack

    rng = np.random.default_rng(7)
    S, W, D, H, RD, K = 6, 128, 512, 64, 64, 64
    scale = D ** -0.5
    q = mx.array(rng.standard_normal((S, H * D)).astype(np.float16) * 0.2)
    rings = mx.array(rng.standard_normal((S, W, D)).astype(np.float16) * 0.2)
    sink = mx.array(rng.standard_normal((H,)).astype(np.float32) * 0.1)
    rt = mx.array(rng.standard_normal((S, RD)).astype(np.float32) * 0.5)
    it = mx.array(rng.standard_normal((S, RD)).astype(np.float32) * 0.5)
    pos = mx.array([150 + 13 * i for i in range(S)], dtype=mx.int32)

    pools, idxs, refs = [], [], []
    for i in range(S):
        n_valid = 80 + 17 * i
        cap = n_valid + 32
        raw = mx.array(rng.standard_normal((1, cap, D)).astype(np.float16) * 0.2)
        codes, scales = fp4pack.pack(raw, 16, True)
        pv = types.SimpleNamespace(codes=codes, scales=scales, n=n_valid, dtype=mx.float16, block=16, e4m3=True)
        idx = mx.array(rng.integers(0, n_valid, size=(K,), dtype=np.int32))
        if i % 2 == 0:
            idx = mx.concatenate([idx[:-5], mx.full((5,), -1, dtype=mx.int32)])
        if i in dense:                                               # the same rows, held as fp16
            held = fp4pack.unpack(codes, scales, 16, True, mx.float16)[:, :n_valid]
            pools.append(held)
            refs.append(DA.attend(q[i:i + 1].reshape(1, 1, H * D), rings[i:i + 1], held, idx, sink, rt[i], it[i], pos[i:i + 1], H, RD, scale, False).reshape(H, D))
            idxs.append(idx)
            continue
        pools.append(pv)
        idxs.append(idx)
        ref = DA.attend(q[i:i + 1].reshape(1, 1, H * D), rings[i:i + 1], codes[:, :n_valid],
                               idx, sink, rt[i], it[i], pos[i:i + 1], H, RD, scale, False, scales[:, :n_valid])
        refs.append(ref.reshape(H, D))

    unpacked = cdecpack.HITS["rows"]
    got = DA.attend_sessions(q, rings, pools, idxs, sink, rt, it, pos, H, RD, scale, False)
    ref_all = mx.stack(refs, axis=0)
    mx.eval(got, ref_all)
    diff = float(mx.max(mx.abs(got.astype(mx.float32) - ref_all.astype(mx.float32))).item())
    assert diff == 0.0, f"max abs diff {diff}"
    assert cdecpack.HITS["rows"] == unpacked

