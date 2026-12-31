"""tools/mac_prefill_model.py: CPU-only chunked-prefill cost model (routing statistics, bytes per chunk, attention FLOPs, affine chunk fit)."""
import os, sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import mac_prefill_model as pm  # noqa: E402

CFG = {"hidden_size": 64, "num_hidden_layers": 4, "n_routed_experts": 64, "num_experts_per_tok": 4, "moe_intermediate_size": 32,
       "moe_latent_size": 16, "first_k_dense_replace": 1, "quantization_config": {"bits": 3.0}}


def test_moe_shape_latent_and_dense_first():
    ms = pm.moe_shape(CFG)
    assert (ms["E"], ms["K"], ms["din"], ms["moe_layers"]) == (64, 4, 16, 3)
    assert ms["per_expert"] == 3 * 16 * 32


def test_route_k_distinct_and_counts():
    rows = pm.route(100, 64, 4, seed=1)
    assert rows.sum() == 400 and rows.max() <= 100


@pytest.mark.parametrize("chunk", [16, 64, 256])
def test_active_fraction_matches_analytic(chunk):
    s = pm.expert_stats(chunk, 64, 4, reps=8)
    assert abs(s["active_frac"] - s["analytic_active"]) < 0.05


def test_tile_fill_grows_with_chunk():
    f = [pm.expert_stats(c, 512, 10, R=(32,), reps=2)["fill_R32"] for c in (256, 1024, 4096)]
    assert f[0] < f[1] < f[2] and f[0] < 0.2 and f[2] > 0.8


def test_skew_concentrates_rows():
    u = pm.expert_stats(2048, 512, 10, skew=0.0, reps=2)["rows_max"]
    z = pm.expert_stats(2048, 512, 10, skew=0.8, reps=2)["rows_max"]
    assert z > 5 * u


def test_bytes_saturate_with_chunk():
    ms = pm.moe_shape(CFG)
    b = [pm.bytes_per_chunk(ms, c, 3.0, 0.0) for c in (1, 16, 4096)]
    assert b[0] < b[1] < b[2] and b[2] == pytest.approx(3 * 64 * ms["per_expert"] * 3 / 8, rel=1e-6)


def test_blocked_window_attention_is_chunk_independent():
    un = [pm.swa_flops(c, 128, 8, 64) for c in (256, 4096)]
    bl = [pm.swa_flops(c, 128, 8, 64, qb=128) for c in (256, 4096)]
    assert un[1] > 10 * un[0] / 2 and bl[0] == bl[1]


def test_mla_topk_caps_long_context():
    assert pm.mla_flops(1024, 8, 64, 8, topk=2048) == pm.mla_flops(1024, 8, 64, 8)
    assert pm.mla_flops(131072, 8, 64, 8, topk=2048) < pm.mla_flops(131072, 8, 64, 8) / 20


def test_fit_affine_recovers_and_predicts():
    F, m = 0.2, 0.0005
    pts = [(c, c / (F + m * c)) for c in (256, 512, 2048)]
    F2, m2 = pm.fit_affine(pts)
    assert F2 == pytest.approx(F, rel=1e-6) and m2 == pytest.approx(m, rel=1e-6)
    assert pm.predict(4096, F2, m2) == pytest.approx(4096 / (F + m * 4096))


def test_bench_points_parse():
    pts = pm.bench_points({"c256_1024": {"prefill_tok_s": 689.2, "dec_ms": 48}, "c512_1024": {"prefill_tok_s": 943.0}, "other": {}})
    assert sorted(pts[1024]) == [(256, 689.2), (512, 943.0)]


def test_cli_runs(tmp_path, capsys):
    import json
    p = tmp_path / "c.json"; p.write_text(json.dumps(CFG))
    b = tmp_path / "b.json"; b.write_text(json.dumps({"c256_1024": {"prefill_tok_s": 689.2}, "c512_1024": {"prefill_tok_s": 943.0}}))
    assert pm.main([str(p), "--bench", str(b), "--flops", "1e14", "--dense-params", "1e3"]) == 0
    assert "asymptote" in capsys.readouterr().out
