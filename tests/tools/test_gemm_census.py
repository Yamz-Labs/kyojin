"""tools/gemm_census.py + tools/gemm_replay.py: TunableOp shape keys from real aten calls (CPU dispatch), file parsing, census / merge
bookkeeping, the tune resume rule, and the replay operands reproducing each census key. No GPU."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import gemm_census as GC  # noqa: E402
import gemm_replay as GR  # noqa: E402

from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

SHIP = """Validator,PT_VERSION,2.12.0
Validator,GCN_ARCH_NAME,gfx1151
GemmTunableOp_Half_TN,tn_3072_2048_8192_ld_8192_8192_3072,Gemm_Hipblaslt_1279,2.73152
GemmStridedBatchedTunableOp_Half_NN,nn_512_2048_192_B_32_ld_512_8192_512,Gemm_Hipblaslt_1056,1.91035
"""


class Rec(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket.__name__ in GC.GEMM_OPS:
            self.rows.append(GC.gemm_row(func.overloadpacket.__name__, args))
        return func(*args, **(kwargs or {}))


def _rows(fn):
    with Rec() as r:
        fn()
    return r.rows


def test_linear_key_is_tunableop_tn():
    x, w, b = torch.randn(37, 64), torch.randn(48, 64), torch.randn(48)
    r = _rows(lambda: torch.nn.functional.linear(x, w))[0]
    assert (r["layout"], r["N"], r["M"], r["K"], r["lda"], r["ldb"], r["ldc"], r["bias"]) == ("TN", 48, 37, 64, 64, 64, 48, False)
    rb = _rows(lambda: torch.nn.functional.linear(x, w, b))[0]
    assert rb["op"] == "addmm" and rb["bias"] and rb["layout"] == "TN"
    r3 = _rows(lambda: torch.nn.functional.linear(x[None], w, b))[0]   # 3-D input folds to the same 2-D GEMM
    assert (r3["M"], r3["N"], r3["K"]) == (37, 48, 64)


def test_bmm_strided_view_key():
    q = torch.randn(2048, 32, 256)[..., :192].transpose(0, 1)          # [32, 2048, 192] with row stride 32 * 256
    k = torch.randn(32, 192, 512)
    r = _rows(lambda: torch.bmm(q, k))[0]
    assert (r["op"], r["layout"], r["N"], r["M"], r["K"], r["B"], r["lda"], r["ldb"]) == ("bmm", "NN", 512, 2048, 192, 32, 512, 32 * 256)


def test_parse_line_and_ids():
    lines = SHIP.splitlines()
    assert GC.parse_line(lines[0]) is None
    p = GC.parse_line(lines[2])
    assert (p["op_sig"], p["dtype"], p["layout"], p["N"], p["M"], p["K"], p["B"]) == ("GemmTunableOp", "Half", "TN", 3072, 2048, 8192, 1)
    q = GC.parse_line(lines[3])
    assert q["B"] == 32 and q["id"] == GC.shape_id("Half", "NN", 512, 2048, 192, 32)


def test_default_lengths_hit_every_tail_bucket():
    for chunk in (4096, 2048):
        L = GC.default_lengths(4096, 128, extra=())
        tails = {-(-(n % chunk or chunk) // 128) * 128 for n in L}
        assert tails == set(range(128, chunk + 1, 128))


def _census(tmp_path):
    x = torch.randn(300, 64)
    w = torch.randn(48, 64)
    per = {300: {GC.row_key(r): 3 for r in _rows(lambda: torch.nn.functional.linear(x, w))}}
    ship = tmp_path / "ship.csv"
    ship.write_text(SHIP)
    unt = {"GemmTunableOp_Half_TN,tn_48_300_64_ld_64_64_48": "GemmTunableOp_float_TN,tn_48_300_64_ld_64_64_48"}
    return GC.census_from(per, unt, GC.read_table(str(ship)))


def test_census_marks_untuned_and_merge_sums(tmp_path):
    c = _census(tmp_path)
    (r,) = c["shapes"]
    assert r["calls"] == {"300": 3} and not r["shipped"] and r["untuned"] == ["GemmTunableOp_float_TN,tn_48_300_64_ld_64_64_48"]
    assert GC.sorted_untuned(c, {}) == r["untuned"]
    a, b = dict(c, _path=str(tmp_path / "m1" / "census.json")), dict(c, _path=str(tmp_path / "m2" / "census.json"))
    m = GC.merge([a, b])
    assert m["shapes"][0]["calls"] == {"300": 6} and set(m["shapes"][0]["by"]) == {"m1", "m2"} and len(m["untuned_lines"]) == 1


def test_bucket_lines_cover_every_padded_tail_m(tmp_path):
    x, w = torch.randn(300, 64), torch.randn(48, 64)
    rows = _rows(lambda: torch.nn.functional.linear(x, w)) + _rows(lambda: torch.bmm(torch.randn(2, 300, 8), torch.randn(2, 8, 4)))
    c = GC.census_from({300: {GC.row_key(r): 1 for r in rows}}, {}, {})
    have = {"GemmTunableOp_float_TN,tn_48_512_64_ld_64_64_48": "x"}
    lines = GC.bucket_lines([c], 128, 1024, 128, have)
    ms = sorted(GC.parse_line(ln)["M"] for ln in lines)
    assert ms == [128, 256, 384, 640, 768, 896, 1024]                    # 512 already in the table, the bmm class left out
    order = [GC.parse_line(ln)["M"] for ln in lines]
    assert order == [1024, 768, 256, 896, 640, 384, 128] and all(GC.parse_line(ln)["N"] == 48 for ln in lines)   # 256-multiples first


def test_pending_and_crash_resume_rule():
    have = {"GemmTunableOp_Half_TN,tn_1_2_3_ld_3_3_1": "x"}
    todo = GC.pending(["GemmTunableOp_Half_TN,tn_1_2_3_ld_3_3_1", "GemmTunableOp_Half_TN,tn_4_5_6_ld_6_6_4",
                       "GemmTunableOp_Half_TN,tn_4_5_6_ld_6_6_4", "Validator,X,Y"], have)
    assert todo == ["GemmTunableOp_Half_TN,tn_4_5_6_ld_6_6_4"]
    L = [f"l{i}" for i in range(6)]
    assert GC.plan_batch(L, [], [], [], 4) == (L[:4], [], [])
    batch, sus, skip = GC.plan_batch(L, L[:4], [], [], 4)              # a 4-line batch crashed: one suspect per run
    assert batch == ["l0"] and sus == L[:4] and skip == []
    batch, sus, skip = GC.plan_batch(L, ["l1"], L[1:4], [], 4)          # suspect l1 crashed alone: skipped, next suspect
    assert skip == ["l1"] and batch == ["l2"] and sus == ["l2", "l3"]


def test_tune_never_writes_the_base(tmp_path):
    ship = tmp_path / "ship.csv"
    ship.write_text(SHIP)
    with pytest.raises(SystemExit):
        GC.main(["tune", "--untuned", str(ship), "--base", str(ship), "--out", str(ship)])
    unt = tmp_path / "unt.csv"
    unt.write_text(SHIP.splitlines()[2] + "\n")                          # everything already in the table: exit 3, no torch tuning
    with pytest.raises(SystemExit) as e:
        GC.main(["tune", "--untuned", str(unt), "--base", str(ship), "--out", str(tmp_path / "cand.csv")])
    assert e.value.code == 3 and ship.read_text() == SHIP and (tmp_path / "cand.csv").read_text() == SHIP


@pytest.mark.parametrize("make", [
    lambda: (lambda x, w: torch.nn.functional.linear(x, w), torch.randn(37, 64), torch.randn(48, 64)),
    lambda: (lambda x, w: torch.nn.functional.linear(x, w, torch.randn(48)), torch.randn(37, 64), torch.randn(48, 64)),
    lambda: (torch.bmm, torch.randn(256, 4, 40)[..., :32].transpose(0, 1), torch.randn(4, 32, 24)),
])
def test_replay_operands_reproduce_the_census_key(make):
    fn, a, b = make()
    (r,) = _rows(lambda: fn(a, b))
    (ops,) = GR.operands(r, device="cpu")
    (back,) = _rows(lambda: GR.call(r, *ops))
    assert GC.row_key(back) == GC.row_key(r)
    if r["layout"] == "TN" and r["B"] == 1:
        (nn,) = _rows(lambda: GR.call(r, *GR.operands(r, nn=True, device="cpu")[0]))
        assert (nn["layout"], nn["N"], nn["M"], nn["K"]) == ("NN", r["N"], r["M"], r["K"])


def test_price_totals_and_nn_fallback():
    rows = [{"op": "mm", "dtype": "Half", "layout": "TN", "N": 8, "M": 4, "K": 8, "B": 1, "lda": 8, "ldb": 8, "ldc": 8, "bias": False, "calls": {"100": 2}},
            {"op": "bmm", "dtype": "Half", "layout": "NN", "N": 8, "M": 4, "K": 8, "B": 2, "lda": 8, "ldb": 8, "ldc": 8, "bias": False, "calls": {"100": 1}}]
    k0, k1 = GC.row_key(rows[0]), GC.row_key(rows[1])
    ms = {"default": {k0: 2.0, k1: 1.0}, "cand": {k0: 1.0, k1: 1.5}, "nn": {k0: 1.5}}
    t = GR.price(rows, ms, ["default", "cand", "nn"])["100"]
    assert t == {"default": 5.0, "cand": 3.5, "nn": 4.0, "best": 3.0}


def test_route_key_bucket_and_pick():
    x, w = torch.randn(300, 64), torch.randn(48, 64)
    (r,) = _rows(lambda: torch.nn.functional.linear(x, w))
    assert GR.route_key(r) == "float|48|64" and GR.bucket_of(300, 128) == 384 and GR.bucket_of(384, 128) == 384
    (bm,) = _rows(lambda: torch.bmm(torch.randn(2, 30, 8), torch.randn(2, 8, 4)))
    assert GR.route_key(bm) is None
    assert GR.pick({"tn": 3.0, "pad": 2.0, "nn": 2.5}) == "pad"
    assert [k for k, _ in GR.route_classes([r, r, bm])] == ["float|48|64"]


def test_padded_call_equals_the_plain_gemm():
    x, w, b = torch.randn(300, 64), torch.randn(48, 64), torch.randn(48)
    (r,) = _rows(lambda: torch.nn.functional.linear(x, w, b))
    a_, b_, bias = GR.operands(r, device="cpu")[0]
    buf = torch.full((384, 64), float("nan"))                            # pad rows hold garbage: never reach the kept rows
    y = GR.call(r, a_, b_, bias, buf)
    assert y.shape == (300, 48) and torch.allclose(y, GR.call(r, a_, b_, bias), atol=1e-5)
    (p,) = _rows(lambda: GR.call(r, a_, b_, bias, buf))
    assert p["M"] == 384 and p["N"] == 48 and p["layout"] == "TN"


SOL = """GemmTunableOp_Half_TN,tn_48_256_64_ld_64_64_48,Gemm_Hipblaslt_1,0.1
GemmTunableOp_Half_TN,tn_48_384_64_ld_64_64_48,Gemm_Hipblaslt_2,0.1
GemmTunableOp_Half_TN,tn_48_512_64_ld_64_64_48,Gemm_Hipblaslt_3,0.1
"""


def test_prune_drops_keys_slower_than_the_base():
    lines = SOL.splitlines()
    k = [ln.split(",")[0] + "," + ln.split(",")[1] for ln in lines]
    base = {k[0]: lines[0]}
    cand = {k[0]: lines[0], k[1]: lines[1], k[2]: lines[2]}
    assert GR.new_keys(base, cand) == lines[1:]
    keep, drop = GR.prune(base, cand, {k[1]: 1.0, k[2]: 1.0}, {k[1]: 1.005, k[2]: 1.2}, 0.01)
    assert keep == [lines[1]] and drop == [(lines[2], 1.0, 1.2)]
    r = GR.key_row(lines[2])
    assert (r["op"], r["M"], r["N"], r["K"], r["lda"], r["ldc"]) == ("mm", 512, 48, 64, 64, 48)


def test_merge_routes_keeps_first_pick_and_flags_flips():
    e = lambda p, t: {"tn": t[0], "pad": t[1], "nn": t[2], "pick": p, "m": 64}   # noqa: E731
    a = {"bucket": 128, "routes": {"Half|48|64": {"128": e("nn", (3, 2, 1)), "256": e("tn", (1, 2, 3))}}}
    b = {"bucket": 128, "routes": {"Half|48|64": {"128": e("pad", (3, 1, 2)), "256": e("tn", (1, 2, 3))}}}
    m = GR.merge_routes(a, b)
    assert m["flips"] == 1 and m["routes"]["Half|48|64"]["128"]["pick"] == "nn" and m["routes"]["Half|48|64"]["128"]["alt"]["pick"] == "pad"
    assert not m["routes"]["Half|48|64"]["256"]["flip"]
