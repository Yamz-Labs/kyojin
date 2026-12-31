"""Measured bytes / time of the L (Cholesky factor) upload on synthetic ERNIE-shaped units. Usage: python tests/conv/bench_hess_wire.py [n_distinct=6] [k=2048] [units=1030] [mb_s=21]
CPU only (numpy). Distinct factors are generated once (heavy-tailed activations -> H = X^T X / n + damping, L = chol(H) f64 -> f32), the block numbers are extrapolated."""
import io, os, sys, time, zlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import hess_wire as HW


def synth_L(k, seed, n=3072):
    r = np.random.default_rng(seed)
    scale = np.exp(r.normal(0, 1.0, k)); scale[r.integers(0, k, 6)] *= 30       # a few massive-activation channels
    X = r.standard_t(5, (n, k)) * scale
    with np.errstate(all="ignore"):
        H = (X.T @ X) / n
    H += np.eye(k) * 0.01 * float(np.mean(np.diag(H)))
    L = np.linalg.cholesky(H).astype(np.float32)
    return L[np.tril_indices(k)]


def npz_bytes(Lw):
    b = io.BytesIO(); np.savez(b, Ltri=Lw, K=np.array(3)); return b.tell()


def main():
    nd = int(sys.argv[1]) if len(sys.argv) > 1 else 6; k = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    units = int(sys.argv[3]) if len(sys.argv) > 3 else 1030; mbs = float(sys.argv[4]) if len(sys.argv) > 4 else 21.0
    Ls = [synth_L(k, s) for s in range(nd)]
    base = np.mean([npz_bytes(L) for L in Ls])
    rows = [("npz f32 tri (today)", base, 0.0, 0.0)]
    cfgs = [("zlib1", "zlib", 1), ("zlib6", "zlib", 6)] + ([("zstd3", "zstd", 3), ("zstd9", "zstd", 9)] if HW.have_zstd() else [])
    for nm, c, lv in cfgs:
        sz = []; te = []; td = []
        for L in Ls:
            t = time.perf_counter(); b = HW.encode(L, c, lv); te.append(time.perf_counter() - t)
            t = time.perf_counter(); d = HW.decode(b); td.append(time.perf_counter() - t)
            assert np.array_equal(d.view(np.uint32), L.view(np.uint32)); sz.append(len(b))
        rows.append((nm, np.mean(sz), np.mean(te), np.mean(td)))
    print(f"k={k} tri floats={len(Ls[0])} units/block={units} link={mbs} MB/s (modelled), {nd} distinct synthetic factors, all round-trips bit-identical")
    print(f"{'format':22s} {'MB/unit':>8s} {'ratio':>6s} {'enc s':>6s} {'dec s':>6s} {'GB/block':>9s} {'xfer s/block':>12s}")
    for nm, sz, te, td in rows:
        print(f"{nm:22s} {sz / 1e6:8.2f} {sz / base:6.3f} {te:6.3f} {td:6.3f} {sz * units / 1e9:9.2f} {sz * units / (mbs * 1e6):12.0f}")
    print("dedup: a factor shared by g K-groups / units is sent once -> divide the row by g (ERNIE: w1|w3 of an expert share one unit; real sharing = K groups only)")


if __name__ == "__main__":
    main()
