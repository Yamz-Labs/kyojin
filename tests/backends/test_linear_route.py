"""The quantized-linear route table (CUDA + ROCm native path): without a few-row kernel (few = ()) equal to the if-chain it replaced, over every format x row count."""
import pytest

from kyojin_core.backends import linear_route as lr

KQ = {"q4_k": 1, "q6_k": 1, "iq4_xs": 1}


def _old(fmt, M, maxm=8):
    if M <= maxm or (M <= 16 and fmt == "nvfp4"):
        return "gemv"
    if 8 < M <= 16 and fmt == "q8_0":
        return "gemv_mt_q8"
    if 8 < M <= 16 and fmt in KQ:
        return "gemv_mt_kq"
    return "dequant_gemm"


def test_route_matches_old_chain():
    for fmt in ("nvfp4", "mxfp4", "q8_0", "q4_k", "q6_k", "iq4_xs", "iq2_xxs", "fp16", "exl3"):
        for M in list(range(1, 40)) + [64, 512, 8192]:
            assert lr.route(fmt, M, 8, KQ) == _old(fmt, M), (fmt, M)


def test_route_pins():
    assert lr.route("nvfp4", 16, 8, KQ) == lr.GEMV
    assert lr.route("nvfp4", 17, 8, KQ) == lr.DEQUANT_GEMM
    assert lr.route("q8_0", 9, 8, KQ) == lr.GEMV_MT_Q8


def test_few_rows_range_wins_only_inside():
    got = [lr.route("nvfp4", M, 8, KQ, (9, 64)) for M in (1, 8, 9, 16, 64, 65)]
    assert got == [lr.GEMV, lr.GEMV, lr.FEW_ROWS, lr.FEW_ROWS, lr.FEW_ROWS, lr.DEQUANT_GEMM]


def test_every_dense_format_has_a_few_rows_range_on_both_units():
    from kyojin_core.ext.build import ROWS_READERS
    from kyojin_core.weights.fq_formats import DENSE_FQ_FMTS, ROWS_ONLY_FMTS
    for unit in (lr.TENSOR_CORE, lr.WMMA):
        for fmt in DENSE_FQ_FMTS:
            first, last = lr.few_range(fmt, unit)
            assert fmt in ROWS_READERS and (first == 1 or fmt not in ROWS_ONLY_FMTS) and first <= 17 and first < last <= 64, (unit, fmt)
    assert lr.few_range("q2_k", "") == ()


def test_few_rows_start_earlier_where_the_memory_outruns_the_lanes():
    from kyojin_core.weights.fq_formats import DENSE_FQ_FMTS
    assert [lr.few_range(f, lr.TENSOR_CORE, 4096, True)[0] for f in ("q4_k", "q5_k", "q6_k", "iq4_nl", "q8_0")] == [1, 1, 1, 1, 3]
    for unit in (lr.TENSOR_CORE, lr.WMMA):
        for fmt in DENSE_FQ_FMTS:
            plain, fed = lr.few_range(fmt, unit), lr.few_range(fmt, unit, 0, True)
            assert fed[1] == plain[1] and fed[0] <= plain[0] and (unit == lr.TENSOR_CORE or fed == plain), (unit, fmt)
    assert lr.few_range("q4_one", lr.TENSOR_CORE, 19968, True) == lr.few_range("q4_one", lr.TENSOR_CORE, 19968) and lr.few_range("q4_k", "", 0, True) == ()


def test_dequant_takes_over_sooner_where_the_memory_outruns_the_lanes():
    T, W = lr.TENSOR_CORE, lr.WMMA
    for (unit, fmt), steps in lr.PROMPT_ROWS_RANGE.items():
        for cols in (4096, 5120, 17408):
            for rows in (33, 65, 256, 257, 512, 2048):
                plain, fed = lr.prompt_rows_win(fmt, unit, rows, cols), lr.prompt_rows_win(fmt, unit, rows, cols, True)
                assert fed == plain if unit == W or rows <= 256 else fed == (plain and fmt == "q5_k" and cols == 17408), (unit, fmt, rows, cols)
    got = [[lr.prompt_route("q4_k", u, rows, 5120, False, fed) for rows in (1024, 1025, 2048)] for u, fed in ((T, False), (T, True), (W, True))]
    assert got == [[lr.PACKED_GEMM] * 3, [lr.PACKED_GEMM] + [lr.DEQUANT_GEMM] * 2, [lr.PACKED_GEMM] * 3]
    assert [lr.prompt_route("nvfp4", T, rows, 17408, False, True) for rows in (256, 512)] == [lr.PACKED_GEMM, lr.DEQUANT_GEMM]


def test_feed_of_a_card(monkeypatch):
    """clock kHz, multiprocessors, memory clock kHz, bus bits as the driver reports them"""
    import ctypes
    from kyojin_core.backends import caps

    def card(*vals):
        class Cu:
            cuInit = staticmethod(lambda f: 0)
            cuDeviceGet = staticmethod(lambda d, i: 0)

            @staticmethod
            def cuDeviceGetAttribute(p, attr, dev):
                p._obj.value = dict(zip((13, 16, 36, 37), vals))[attr]
                return 0
        monkeypatch.setattr(ctypes, "CDLL", lambda name: Cu)
        return caps._driver_feed(0)
    assert card(1410000, 108, 1593000, 5120) > caps.FED_FROM > card(1695000, 82, 9751000, 384) > card(2040000, 58, 6251000, 192) > 0
    assert not caps.fed("cpu")


def test_tile_ranges():
    t = lr.DEQUANT_TILE_N
    assert lr.tile_ranges(10) == [(0, 10)]
    assert lr.tile_ranges(t) == [(0, t)]
    assert lr.tile_ranges(2 * t + 5) == [(0, t), (t, 2 * t), (2 * t, 2 * t + 5)]
    assert t <= 65535


def test_route_mlx_matches_old_condition():
    for fmt in ("affine4", "affine8", "nvfp4_mlx"):
        for rows in (1, 8, 9, 64):
            for k in (64, 128, 4096):
                for gs in (32, 64):
                    for f16 in (True, False):
                        old = fmt == "affine4" and rows <= 8 and k % 128 == 0 and gs == 64 and f16
                        assert (lr.route_mlx(fmt, rows, k, gs, f16) == lr.MLX_Q4MMA) == old


def test_expert_rows_table():
    for unit in (lr.TENSOR_CORE, lr.WMMA):
        assert all(lr.expert_rows(unit, m, 8, 128, f, f, f) for f in lr._EXPERT_ROWS[unit] for m in (17, lr._EXPERT_ROWS_ALWAYS.get((unit, f), 64)))
    for f in ("fp8", "fp8b", "q8_0"):            # a byte a weight: the prompt kernel comes in at 4 rows an expert on the tensor cores
        assert [lr.expert_rows(lr.TENSOR_CORE, m, 8, 64, f, f, f) for m in (32, 33)] == [True, False]
        assert [lr.expert_rows(lr.TENSOR_CORE, m, 8, 256, f, f, f) for m in (96, 97)] == [True, False]
    assert lr.expert_rows(lr.TENSOR_CORE, 96, 8, 128, "q4_k", "q4_k", "q4_k") and not lr.expert_rows(lr.TENSOR_CORE, 97, 8, 128, "q4_k", "q4_k", "q4_k")
    for unit in (lr.TENSOR_CORE, lr.WMMA):       # 256 experts: one slice
        assert lr.expert_rows(unit, 128, 8, 256, *["nvfp4"] * 3) and not lr.expert_rows(unit, 129, 8, 256, *["nvfp4"] * 3)
    assert lr.expert_rows(lr.TENSOR_CORE, 1, 8, 128, "q3_k", "q4_k", "q5_k") and not lr.expert_rows(lr.TENSOR_CORE, 7, 8, 128, "q3_k", "q3_k", "q5_k")
    mx = ["mxfp4"] * 2
    assert lr.expert_rows(lr.WMMA, 9, 8, 128, *mx, width=1024) and not lr.expert_rows(lr.WMMA, 8, 8, 128, *mx, width=1024) and not lr.expert_rows(lr.WMMA, 8, 8, 128, *mx)
    for unit in (lr.TENSOR_CORE, lr.WMMA):       # the two kernels round apart: one route from the one-row step to a verify pass of 8 rows
        for k, experts, width in ((10, 512, 768), (8, 128, 1024), (8, 128, 0)):
            assert len({lr.expert_rows(unit, m, k, experts, *mx, width=width) for m in range(1, 9)}) == 1
    assert not lr.expert_rows(lr.TENSOR_CORE, 32, 8, 128, "fp16", "q4_k") and not lr.expert_rows("", 32, 8, 128, "q4_k", "q4_k")


def test_trellis_rows_table():
    assert lr.trellis_range(lr.TENSOR_CORE, 5, "mul1") == (1, 192) and lr.trellis_range(lr.TENSOR_CORE, 14, "mul1") == ()
    assert lr.trellis_range(lr.WMMA, 8, "mcg") == (9, 64) and lr.trellis_range(lr.WMMA, 8, "3inst") == (17, 64) and lr.trellis_range("", 8, "mul1") == ()


def test_a_large_weight_leaves_the_launch_on_a_fed_card():
    pytest.importorskip("torch")
    from kyojin_core.backends.exl3_rows import pays
    big, small = 5120 * 17408, 4096 * 4096
    assert pays(1, big, 4, "mcg") and pays(2, small, 4, "mul1") and not pays(2, big, 4, "mul1") and not any(pays(t, big, b, "mcg", True) for t in range(1, 9) for b in (2, 4, 8))
    assert all(pays(t, small, b, "mcg", True) == pays(t, small, b, "mcg") for t in range(1, 9) for b in (2, 3, 4, 5, 6, 8))


def test_a_short_prompt_at_the_start_of_a_text_takes_fp16_activations():
    """the massive value of the first token does not fit the int8 blocks of the GEMV routes; steps and later pieces of a prompt keep them"""
    from kyojin_core.backends import linear_route as R
    from kyojin_core.engine.prompt_read import PromptRead
    from types import SimpleNamespace
    ex, seen = SimpleNamespace(_host_rows=SimpleNamespace(read_ahead=lambda *a: None)), []

    class Read(PromptRead):
        def run(self, part, a):
            seen.append((a, len(part), R.route("q8_0", len(part), 8, ("q4_k",))))
    Read(ex, list(range(1))).read()
    Read(ex, list(range(20)), chunk=12).read()
    Read(ex, list(range(20)), start=12, chunk=12).read()
    assert seen == [(0, 1, R.DEQUANT_GEMM), (0, 12, R.DEQUANT_GEMM), (12, 8, R.GEMV), (12, 8, R.GEMV)]
    assert R.route("q8_0", 1, 8, ()) == R.GEMV
    with R.text_start(17):
        assert R.route("q8_0", 1, 8, ()) == R.GEMV
    with R.text_start(4):
        assert R.route("q4_k", 4, 8, (), few=(1, 64)) == R.FEW_ROWS
