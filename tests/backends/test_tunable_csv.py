"""The shipped TunableOp file must cover every ROCm prefill chunk (2048 and 4096 rows): a chunk without entries is a 100 % TunableOp miss."""
import collections
import os

CSV = os.path.join(os.path.dirname(__file__), "..", "..", "kyojin_core", "backends", "tunable", "tunableop_gfx1151.csv")
CHUNKS = (2048, 4096)
# Shapes tuned at T=2048 by packs that have no T=4096 run yet (not in the gemm_tune --T 4096 chain: hy4, glm, fn, ernie, ink2). Shrink this list, never grow it.
PENDING_4096 = {("GemmTunableOp_BFloat16_TN", 10240, 320), ("GemmTunableOp_Half_TN", 12288, 512), ("GemmTunableOp_float_TN", 512, 2560),
                ("GemmTunableOp_float_TN", 2048, 1024), ("GemmTunableOp_float_TN", 15360, 1536)}


def _shapes():
    out = collections.defaultdict(set)          # chunk rows -> {(op, n, k)}
    with open(CSV) as f:
        for line in f:
            p = line.strip().split(",")
            if len(p) < 4 or not p[0].startswith("GemmTunableOp") or not p[1].startswith("tn_"):
                continue
            f_ = p[1].split("_")                # tn_<n>_<rows>_<k>_ld_...
            out[int(f_[2])].add((p[0], int(f_[1]), int(f_[3])))
    return out


def test_every_prefill_chunk_has_entries():
    s = _shapes()
    for t in CHUNKS:
        assert s.get(t), f"no TunableOp entries for T={t}"


def test_chunk_4096_covers_every_2048_shape():
    s = _shapes()
    missing = sorted(s[2048] - s[4096] - PENDING_4096)
    assert not missing, f"{len(missing)} (op, n, k) shapes tuned at T=2048 have no T=4096 entry, e.g. {missing[:3]}"
