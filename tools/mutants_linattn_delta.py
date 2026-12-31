"""Mutants of kyojin_core/ext/mlx/linattn_delta.py: each must push the error vs the fp32 reference above test_linattn_delta_mlx.TOL (GPU, NAX Macs).
usage: gpulock mac python tools/mutants_linattn_delta.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.gpu)
from kyojin_core.ext.mlx import linattn_delta as L  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "mlx"))
import test_linattn_delta_mlx as TL  # noqa: E402

MUTANTS = [  # (name, kernel, old, new)
    ("gamma exclusive prefix", "prep", "simd_prefix_inclusive_sum", "simd_prefix_exclusive_sum"),
    ("QK strict lower (no diagonal)", "prep", "AT_NAX(QK_tile, _i) *= (_c.y >= _c.x) ? dec", "AT_NAX(QK_tile, _i) *= (_c.y > _c.x) ? dec"),
    ("A with diagonal", "prep", "(_c.y > _c.x) ? AT_NAX(KK_tile", "(_c.y >= _c.x) ? AT_NAX(KK_tile"),
    ("Horner 3 steps", "prep", "step < 15", "step < 3"),
    ("Tinv without decay", "prep", "SCALE_TRI_NAX(Tinv_tile, gamma)", ""),
    ("V without beta", "scan", "SCALE_BETA_NAX(V_tile, bt);", ""),
    ("K S^T without e^gamma", "scan", "SCALE_BETA_NAX(KS_tile, eg);", ""),
    ("no Tinv on the residual", "scan", "MM16x16x16(V_tile, 0, M_tile, false, 0, D_tile, false, 0);", "V_tile = D_tile;"),
    ("no state decay", "scan", "SCALE_NAX(S_tile, metal::fast::exp(gl));", ""),
    ("no K decay in the update", "scan", "SCALE_BETA_NAX(K_tile, dk2);", ""),
    ("no QK delta term", "scan", "MMA16x16x16(QS_tile, 0, M_tile, false, 0, D_tile, false, 0);", ""),
    ("no e^gamma on Q S^T", "scan", "SCALE_BETA_NAX(QS_tile, eg);", ""),
    ("no dk-split reduction", "scan", "if (s == ps) continue;", "continue;"),
    ("residual sign", "scan", "SUB_NAX(D_tile, V_tile, KS_tile);", "D_tile = V_tile + KS_tile;"),
]


def run():
    bad = 0
    for i, (name, which, old, new) in enumerate(MUTANTS):
        src = {"prep": L._PREP, "scan": L._SCAN}[which]
        assert src.count(old) >= 1, name
        mut = src.replace(old, new)
        kp, ks = L._build(mut if which == "prep" else L._PREP, mut if which == "scan" else L._SCAN, tag=f"_mut{i}")
        orig = L._kernels
        L._kernels = lambda: (kp, ks)
        try:
            ey = es = 0.0
            for p, dvt in ((1, 8), (4, 2)):                           # the bitwise default and the dk-split variant
                f = lambda *a, p=p, dvt=dvt: L.gated_delta_chunked(*a, p=p, dvt=dvt)
                for e2 in (TL.errors(f, 200, 2, 6, seed=11), TL.errors(f, 96, 2, 6, seed=9, corr=0.9)):
                    ey, es = max(ey, e2[0]), max(es, e2[1])
        finally:
            L._kernels = orig
        killed = max(ey, es) >= TL.TOL or ey != ey or es != es
        bad += not killed
        print(f"{'KILLED' if killed else 'SURVIVED'}  {name}: y {ey:.2e} S {es:.2e}")
    ey, es = TL.errors(L.gated_delta_chunked, 200, 2, 6, seed=11)
    print(f"shipped: y {ey:.2e} S {es:.2e}")
    return bad


if __name__ == "__main__":
    sys.exit(run())
