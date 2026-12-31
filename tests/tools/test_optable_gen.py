"""Tests for tools/optable_gen.py (op_profile JSON v1 -> OP TABLE markdown)."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).parent / "fixtures"
_spec = importlib.util.spec_from_file_location("optable_gen", ROOT / "tools" / "optable_gen.py")
og = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(og)
RULES, _ = og.load_rules()
OWNERS = {"attention": "owner_a", "dense_linear": "owner_b"}

GB = 1e9


def prof(**kw):
    p = {"schema": 1, "machine": "fake-box", "model": "fake-moe", "goal": "decode_t1", "wall_ms": 10.0,
         "backend": "cuda", "ctx": 2048, "bandwidth_gbs": 1000.0, "flops_peak_tflops": 100.0}
    p.update(kw)
    p["_path"] = kw.get("_path", "p.json")
    return p


def write(tmp_path, name, p):
    q = {k: v for k, v in p.items() if k != "_path"}
    f = tmp_path / name
    f.write_text(json.dumps(q))
    return str(f)


T1 = prof(date="2025-01-01", tool="op_profile", wall_ms=10.0, device_ms=9.0, host_sync_count=2, gpu_idle_ms=0.5,
          ops=[
              {"class": "dense_linear", "ms": 4.0, "count": 100, "bytes": 2e9, "exact_rows": True},
              {"class": "dense_linear", "ms": 1.0, "count": 20, "bytes": 1e9, "exact_rows": True},
              {"class": "moe_experts", "ms": 3.0, "count": 40, "bytes": 1e9, "exact_rows": False},
              {"class": "attention", "ms": 1.0, "count": 10},
              {"class": "norm", "ms": 0.2, "count": 30, "bytes": 0},
              {"class": "weird_class", "ms": 0.3, "count": 1},
          ])
MAXCTX = prof(ctx=32768, wall_ms=14.0, ops=[{"class": "attention", "ms": 5.0, "count": 10, "bytes": 2e9}])
R4 = prof(goal="decode_rows", rows_per_pass=4, wall_ms=16.0,
          ops=[{"class": "dense_linear", "ms": 8.0, "count": 100, "bytes": 4e9, "exact_rows": None}])
PF = prof(goal="prefill", ctx=1024, rows_per_pass=1024, wall_ms=100.0,
          ops=[{"class": "dense_linear", "ms": 50.0, "count": 5, "flops": 1.5e12}])


# ---------------------------------------------------------------- classification
@pytest.mark.parametrize("name,cls", [
    ("Cijk_Ailk_Bljk_BBS_BH_MT64x64x32", "dense_linear"),
    ("cutlass_80_tensorop_gemm", "dense_linear"),
    ("nvjet_sm90_tst_128x64", "dense_linear"),
    ("hipblaslt_gemm_kernel", "dense_linear"),
    ("exl3_trellis_gemv_kernel<4>", "dense_linear"),
    ("hgemm_128x64", "dense_linear"),
    ("flash_fwd_splitkv_kernel", "attention"),
    ("mla_decode_attn_kernel", "attention"),
    ("swa_window_kernel", "attention"),
    ("softmax_warp_forward", "attention"),
    ("rms_norm_kernel<bf16>", "norm"),
    ("layer_norm_fwd", "norm"),
    ("rotary_embedding_kernel", "rope"),
    ("moe_topk_softmax_kernel", "moe_router"),
    ("grouped_gemm_expert_kernel", "moe_experts"),
    ("index_add_kernel", "moe_experts"),
    ("scatter_gather_kernel", "moe_experts"),
    ("vectorized_elementwise_kernel<add>", "glue"),
    ("Memcpy DtoD (Device -> Device)", "glue"),
    ("cat_kernel<bf16>", "glue"),
    ("direct_copy_kernel_cuda", "glue"),
    ("sinkhorn_mhc_gates", "mhc"),
    ("lm_head_argmax", "lm_head"),
    ("totally_unknown_kernel", None),
])
def test_classify(name, cls):
    assert og.classify(name, RULES) == cls


def test_rules_are_ordered_and_extensible(tmp_path):
    f = tmp_path / "r.json"
    f.write_text(json.dumps({"rules": [{"pattern": "foo", "class": "rope"}, {"pattern": "foo|bar", "class": "glue"}]}))
    rules, owners = og.load_rules(f)
    assert og.classify("xfoo", rules) == "rope"  # first match wins
    assert og.classify("bar", rules) == "glue"
    assert owners == {}


def test_default_rules_have_no_owners_and_cli_owners(tmp_path):
    assert og.load_rules()[1] == {}
    o = tmp_path / "o.json"
    o.write_text(json.dumps({"attention": "zed"}))
    out = tmp_path / "t.md"
    og.main([write(tmp_path, "a.json", T1), "--owners", str(o), "-o", str(out)])
    rows = out.read_text().splitlines()
    assert [r for r in rows if r.startswith("| attention")][0].endswith("| zed |")
    assert [r for r in rows if r.startswith("| norm")][0].endswith("| ? |")


def test_no_model_names_in_rules():
    text = (ROOT / "tools" / "optable_rules.json").read_text().lower()
    for word in ("ernie", "qwen", "glm", "deepseek", "llama", "kimi"):
        assert word not in text


def test_check_rules_lists_unclassified(tmp_path, capsys):
    f = write(tmp_path, "k.json", prof(kernels=[{"name": "mystery_k", "count": 3, "total_ms": 2.0},
                                                {"name": "gemm_x", "count": 1, "total_ms": 1.0}]))
    assert og.main([f, "--check-rules"]) == 0
    out = capsys.readouterr().out
    assert "mystery_k" in out and "gemm_x" not in out


# ---------------------------------------------------------------- floor / lost math
def test_floor_and_lost_decode():
    st, unc = og.class_stats(T1, RULES)
    d = st["dense_linear"]
    assert d["ms"] == 5.0 and d["bytes"] == 3e9 and d["count"] == 120
    assert og.floor_ms(d, T1, prefill=False) == pytest.approx(3.0)  # 3 GB / 1000 GB/s = 3 ms
    assert unc == pytest.approx(0.3)


def test_floor_prefill_uses_flops():
    st, _ = og.class_stats(PF, RULES)
    assert og.floor_ms(st["dense_linear"], PF, prefill=True) == pytest.approx(15.0)  # 1.5 TFLOP / 100 TFLOPS


def test_floor_unknown_when_bytes_or_rate_missing():
    st, _ = og.class_stats(T1, RULES)
    assert og.floor_ms(st["attention"], T1, False) is None  # no bytes
    p = dict(T1, bandwidth_gbs=None)
    assert og.floor_ms(st["dense_linear"], p, False) is None  # no bandwidth
    assert og.floor_ms(st["norm"], p, False) == 0.0  # explicit zero bytes


def test_cell_text():
    stats = {id(T1): og.class_stats(T1, RULES)}
    assert og.col_cell("dense_linear", "t1", T1, stats, False) == "5.00 (3.00, 2.00)"
    assert og.col_cell("attention", "t1", T1, stats, False) == "1.00 (?, ?)"
    assert og.col_cell("rope", "t1", T1, stats, False) == "?"
    assert og.col_cell("rope", "t1", None, stats, False) == "?"


def test_rows_and_prefill_normalisation():
    stats = {id(R4): og.class_stats(R4, RULES), id(PF): og.class_stats(PF, RULES)}
    assert og.col_cell("dense_linear", "r4", R4, stats, False) == "2.00 (1.00, 1.00)"  # per row
    # 1024-token chunk normalised to 2048: x2
    assert og.col_cell("dense_linear", "pf", PF, stats, True) == "100.00 (30.00)"


# ---------------------------------------------------------------- merge / selection
def test_select_columns():
    near = prof(ctx=4096, wall_ms=11.0)
    sel = og.select([T1, MAXCTX, R4, PF, near])
    assert sel["t1"] is T1 and sel["max"] is MAXCTX and sel["r4"] is R4 and sel["pf"] is PF
    assert sel["r8"] is None


def test_select_max_missing_when_single_ctx():
    assert og.select([T1])["max"] is None


def test_newest_date_wins():
    old = prof(date="2025-01-01")
    new = prof(date="2025-02-01", _path="b.json")
    assert og.select([new, old])["t1"] is new


def test_multi_json_merge(tmp_path):
    files = [write(tmp_path, f"{i}.json", p) for i, p in enumerate([T1, MAXCTX, R4, PF])]
    out = tmp_path / "t.md"
    assert og.main(files + ["-o", str(out)]) == 0
    text = out.read_text()
    row = [ln for ln in text.splitlines() if ln.startswith("| dense linear")][0]
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "5.00 (3.00, 2.00)"
    assert cells[3] == "2.00 (1.00, 1.00)"
    assert cells[4] == "?"  # no R=8 profile
    assert cells[5] == "100.00 (30.00)"
    arow = [ln for ln in text.splitlines() if ln.startswith("| attention")][0]
    assert "5.00 (2.00, 3.00)" in arow


def test_mixed_machine_rejected(tmp_path):
    a = write(tmp_path, "a.json", T1)
    b = write(tmp_path, "b.json", dict(T1, machine="other"))
    with pytest.raises(SystemExit):
        og.main([a, b])


def test_required_fields(tmp_path):
    bad = write(tmp_path, "bad.json", {k: v for k, v in T1.items() if k != "wall_ms"})
    with pytest.raises(ValueError, match="wall_ms"):
        og.load_profile(bad)


def test_exact_rows_aggregation():
    stats = {id(T1): og.class_stats(T1, RULES), id(R4): og.class_stats(R4, RULES)}
    assert og.exact_cell("dense_linear", [T1], stats) == "yes"
    assert og.exact_cell("moe_experts", [T1], stats) == "no"
    assert og.exact_cell("attention", [T1], stats) == "?"
    assert og.exact_cell("dense_linear", [T1, R4], stats) == "yes (partial)"


# ---------------------------------------------------------------- footer / extra
def test_footer_total_vs_wall_and_unclassified():
    text = og.build_table([T1], RULES, OWNERS)
    foot = [ln for ln in text.splitlines() if ln.startswith("- decode T=1")][0]
    assert "classified 9.70 ms vs wall 10.00 ms (unexplained 0.30 ms)" in foot
    assert "device 9.00 ms" in foot and "unclassified kernels 0.30 ms" in foot


def test_launch_gaps_and_syncs_rows():
    text = og.build_table([T1], RULES, OWNERS)
    gap = [ln for ln in text.splitlines() if ln.startswith("| launch gaps")][0]
    assert "0.50 (0.00, 0.50)" in gap
    sync = [ln for ln in text.splitlines() if ln.startswith("| host syncs")][0]
    assert "2 syncs" in sync


def test_owner_column():
    text = og.build_table([T1], RULES, OWNERS)
    row = [ln for ln in text.splitlines() if ln.startswith("| attention")][0]
    assert row.rstrip().endswith("| owner_a |")


# ---------------------------------------------------------------- kernel-only input
def test_kernel_list_conversion_and_fixture():
    ks = og.kernels_from_text((FIX / "optable_kernels.tsv").read_text())
    assert len(ks) == 22 and ks[0]["count"] == 1290 and ks[0]["total_ms"] == pytest.approx(9.87)
    fx = json.loads((FIX / "optable_kernels_profile.json").read_text())
    assert fx["kernels"] == ks


def test_kernel_only_fixture_classes():
    p = og.load_profile(FIX / "optable_kernels_profile.json")
    st, unc = og.class_stats(p, RULES)
    assert st["dense_linear"]["ms"] == pytest.approx(18.34)
    assert st["moe_router"]["ms"] == pytest.approx(0.70)
    assert st["glue"]["ms"] == pytest.approx(2.22)
    assert unc == pytest.approx(0.26)
    assert st["dense_linear"]["bytes"] is None  # kernels carry no bytes -> floor '?'


GOLDEN = FIX / "optable_golden.md"


def test_golden_markdown(tmp_path):
    files = [write(tmp_path, f"{i}.json", p) for i, p in enumerate([T1, MAXCTX, R4, PF])]
    out = tmp_path / "t.md"
    og.main(files + ["-o", str(out)])
    text = out.read_text()
    # paths are temp names: normalise the footer file names
    for i in range(4):
        text = text.replace(f"{i}.json", f"p{i}.json")
    if not GOLDEN.exists():
        GOLDEN.write_text(text)
    assert text == GOLDEN.read_text()
