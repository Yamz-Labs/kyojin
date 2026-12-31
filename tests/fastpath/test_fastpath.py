"""kyojin-fastpath on tiny graphs, CPU only (static analysis: no torch / mlx needed): one FAST and one SLOW case per backend."""
import pytest

from kyojin_core import fastpath as F
from kyojin_core.graph.spec import CATALOG, Graph, Node


def one(block, fmt="bf16"):
    sp = CATALOG[block]
    n = Node("n0", block, ("x",), ("y",), {k: 0 for k in sp.params}, {r: "w." + r for r in sp.weights if not r.endswith("?")}, "")
    return Graph("tiny", {}, ("x",), ("y",), [n]), (lambda nd: {k: fmt for k in nd.weights})


def verdict(backend, block, fmt="bf16"):
    g, fm = one(block, fmt)
    r = F.classify_graph(g, backend, fm)
    return {ph: r[ph][0][2] for ph in r}, r


def test_mlx_fast_rmsnorm():
    v, _ = verdict("mlx", "rmsnorm")
    assert v == {"decode": "FAST", "prefill": "FAST"}


def test_mlx_slow_generic_block():
    v, r = verdict("mlx", "hc_residual")
    assert v == {"decode": "SLOW", "prefill": "SLOW"} and "generic" in r["decode"][0][3]


def test_cuda_fast_experts_decode_kernel():
    v, r = verdict("cuda", "moe_experts", "nvfp4")             # served through the torch-family CudaBackend: the raw GGUF experts kernels
    assert v["decode"] == "FAST" and "moe" in r["decode"][0][3]


def test_cuda_head_reads_a_quantised_weight_as_stored():
    v, r = verdict("cuda", "lm_head", "q8_0")
    assert v["decode"] == "FAST", r


def test_rocm_moe_route_fast_both_phases():
    v, r = verdict("rocm", "moe_route")          # prefill router now has its own 16-bit GEMM + fused top-k launch (was SLOW: kernel only for rows <= 8)
    assert v == {"decode": "FAST", "prefill": "FAST"} and "rows <= 8" not in r["prefill"][0][3]


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
def test_slow_unsupported_format(backend):
    v, r = verdict(backend, "linear", "awq4")
    assert v["decode"] == "SLOW" and "awq4" in r["decode"][0][3]


@pytest.mark.parametrize("backend", ["cuda", "rocm"])
@pytest.mark.parametrize("block", ["linear", "lm_head", "dense_mlp"])
def test_exl3_weights_are_fast_on_cuda_and_rocm(backend, block):          # K1: served trellis kernels bound by weight format
    v, r = verdict(backend, block, "exl3")
    assert v == {"decode": "FAST", "prefill": "FAST"} and "exl3" in r["decode"][0][1]


def test_exit_code_and_table(tmp_path, capsys):
    import json
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "no_such_model"}))
    (tmp_path / "m.safetensors").write_bytes((2).to_bytes(8, "little") + b"{}")
    assert F.main([str(tmp_path)]) == 2                      # no builder -> 2, not a crash


def test_table_counts_slow():
    g, fm = one("hc_residual")
    r = F.classify_graph(g, "mlx", fm)
    lines, tot = F.table(r, ["decode", "prefill"])
    assert tot == {"decode": 1, "prefill": 1} and any("SLOW" in ln for ln in lines)


def test_rocm_moe_route_prefill_branch_kernel_is_analysed():
    """the prefill router kernels behind a function-local `fastops_triton as _ft` import are seen, and their `rows > 8` entry branch keeps the
    decode rows ceiling (8) from marking prefill SLOW"""
    ch = F.chain("rocm")
    a = F.analyze(ch, F.find_method(ch, "moe_route"), "rocm")
    assert a.guard == 8 and a.prefill and any("mm_f16_f32" in k for k in a.kernels)
