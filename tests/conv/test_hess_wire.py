"""CPU tests of the factor wire format + the split spool (blob dedup, bounded spool, upload order). No GPU, no network."""
import os, sys, threading, time, types
import numpy as np
import pytest
np.seterr(all="ignore")
TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "tools")
sys.path.insert(0, TOOLS)
import hess_wire as HW
import expert_split as ES


def fac(k=96, seed=0):
    r = np.random.default_rng(seed); X = r.standard_normal((4 * k, k)); H = X.T @ X / (4 * k) + 0.01 * np.eye(k)
    return np.linalg.cholesky(H).astype(np.float32)


def bits(a): return np.ascontiguousarray(a).view(np.uint32)


@pytest.mark.parametrize("codec", ["none", "zlib"] + (["zstd"] if HW.have_zstd() else []))
@pytest.mark.parametrize("tri", [True, False])
def test_roundtrip_bit_identical(codec, tri):
    L = fac(); L = L[np.tril_indices(L.shape[0])] if tri else L
    d = HW.decode(HW.encode(L, codec))
    assert d.shape == L.shape and d.dtype == np.float32 and np.array_equal(bits(d), bits(L))


def test_special_values_and_f16_exact():
    L = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, 3.4e38, 1.5], np.float32)
    assert np.array_equal(bits(HW.decode(HW.encode(L, "zlib"))), bits(L))
    Lh = fac().astype(np.float16).astype(np.float32)                       # exactly f16 -> sent as f16, still bit-identical
    b = HW.encode(Lh, "zlib"); assert b[4] == 1 and np.array_equal(bits(HW.decode(b)), bits(Lh))
    assert HW.encode(fac(), "zlib")[4] == 0                                 # a real f32 factor is never narrowed


def test_smaller_than_raw():
    L = fac(512); T = L[np.tril_indices(512)]
    assert len(HW.encode(T, "zlib")) < T.nbytes


def test_digest_is_content():
    a = fac(); assert HW.digest(a) == HW.digest(a.copy()) and HW.digest(a) != HW.digest(fac(seed=1))


def test_worker_load_job_blob_equals_inline(tmp_path):
    import rtx_split_worker as W
    L = fac(); T = L[np.tril_indices(L.shape[0])]; wr = np.random.default_rng(3).standard_normal((L.shape[0], 8)).astype(np.float32)
    np.savez(tmp_path / "a.npz", wr=wr, K=np.array(3), Ltri=T)
    HW.write_blob(str(tmp_path / "Lx.hz"), T, "zlib"); np.savez(tmp_path / "b.npz", wr=wr, K=np.array(3), Lref=np.array("Lx.hz"))
    (w1, L1, t1, k1), (w2, L2, t2, k2) = W.load_job(str(tmp_path / "a.npz")), W.load_job(str(tmp_path / "b.npz"))
    assert t1 and t2 and k1 == k2 == 3 and np.array_equal(w1, w2) and np.array_equal(bits(L1), bits(L2))


def mk_sp(tmp_path, hcomp=True, cap_mb=0):
    sp = ES.Splitter.__new__(ES.Splitter)
    sp.a = types.SimpleNamespace(split_hcomp=hcomp, split_hcodec="zlib", split_spool_mb=cap_mb)
    sp.li = 3; sp.tag = "t"; sp.ldir = str(tmp_path); os.makedirs(f"{tmp_path}/job", exist_ok=True)
    sp.lock = threading.RLock(); sp.stats = {}; sp.stop = False
    sp.blob_refs = {}; sp.blob_refs_size = {}; sp.blob_cur = {}; sp.blob_gen = 0; sp.job_blob = {}; sp.job_size = {}; sp.spool = 0; sp.spool_cv = threading.Condition(sp.lock)
    return sp


def test_dedup_and_release(tmp_path):
    sp = mk_sp(tmp_path); L = fac(); T = L[np.tril_indices(L.shape[0])]; wr = np.zeros((L.shape[0], 4), np.float32)
    for i, K in enumerate((2, 3)):                                         # two K groups of one unit share the factor
        sp._ship_job(f"L03_u_K{K}_x.npz", {"wr": wr, "K": np.array(K)}, T, True)
    assert sp.stats["hblob"] == 1 and sp.stats["hdup"] == 1
    assert len([f for f in os.listdir(tmp_path / "job") if f.endswith(".hz")]) == 1
    ep = types.SimpleNamespace(blob_state={}, rm=__import__("queue").Queue())
    sp._spool_release(["L03_u_K2_x.npz"], ep); assert any(f.endswith(".hz") for f in os.listdir(tmp_path / "job")) and ep.rm.empty()
    sp._spool_release(["L03_u_K3_x.npz"], ep); assert sp.spool == 0 and not os.listdir(tmp_path / "job") and not ep.rm.empty()
    sp._ship_job("L03_v_K2_x.npz", {"wr": wr, "K": np.array(2)}, T, True)    # same factor again after being freed: new remote name
    assert sp.stats["hblob"] == 2 and "g2" in sp.job_blob["L03_v_K2_x.npz"]


def test_inline_protocol_unchanged(tmp_path):
    sp = mk_sp(tmp_path, hcomp=False); T = fac()[np.tril_indices(96)]
    sp._ship_job("L03_u_K2_x.npz", {"K": np.array(2)}, T, True)
    z = np.load(tmp_path / "job" / "L03_u_K2_x.npz"); assert "Ltri" in z.files and "Lref" not in z.files and np.array_equal(z["Ltri"], T)


def test_spool_cap_blocks_then_releases(tmp_path):
    sp = mk_sp(tmp_path, hcomp=False, cap_mb=1); T = np.random.default_rng(0).standard_normal(150_000).astype(np.float32)   # 600 KB per job
    sp._ship_job("L03_a_K2_x.npz", {"K": np.array(2)}, T, True)
    done = []
    th = threading.Thread(target=lambda: (sp._ship_job("L03_b_K2_x.npz", {"K": np.array(2)}, T, True), done.append(1)))
    th.start(); time.sleep(0.5); assert not done and sp.spool <= 1024 * 1024        # second job waits (600 KB + 600 KB > 1 MB)
    sp._spool_release(["L03_a_K2_x.npz"]); th.join(5); assert done and sp.spool <= 1024 * 1024


def test_blob_goes_before_job(tmp_path):
    sp = mk_sp(tmp_path); T = fac()[np.tril_indices(96)]; wr = np.zeros((96, 4), np.float32)
    sp.tag = "t"; sp._ship_job("L03_u_K2_x.npz", {"wr": wr, "K": np.array(2)}, T, True); sp._ship_job("L03_u_K3_x.npz", {"wr": wr, "K": np.array(3)}, T, True)
    log = []; ep = ES.Endpoint.__new__(ES.Endpoint); ep.sp = sp; ep.blob_state = {}; ep.root = "/r"; ep.host = "local"; ep.up_bytes = 0; ep.up_busy = 0.0
    ep.remote = lambda p: p; ep.rsync = lambda src, dst, extra=(), timeout=900: (time.sleep(0.2), log.append(os.path.basename(src)), types.SimpleNamespace(returncode=0))[2]
    res = []; ths = [threading.Thread(target=lambda n=n: res.append(ep._ensure_blob(n))) for n in ("L03_u_K2_x.npz", "L03_u_K3_x.npz")]
    [t.start() for t in ths]; [t.join(5) for t in ths]
    assert res == [True, True] and len(log) == 1 and log[0].endswith(".hz")    # 2 streams, ONE blob upload, both returned after it
