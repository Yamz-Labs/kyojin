import json
from pathlib import Path

import tools.optable_refresh as OR


def _write_json(path: Path, obj: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))
    return path


def test_optable_refresh_end_to_end_and_regression_guard(tmp_path):
    base_dir = tmp_path / "baselines"
    prof_dir = tmp_path / "profiles"

    _write_json(
        base_dir / "gpu0_aaaa1111_fast.json",
        {
            "machine": "gpu0",
            "sha": "aaaa1111",
            "models": {
                "m0": {
                    "prefill_8K": 2000.0,
                    "prefill_8K_spread": 0.005,
                    "decode_8K": 50.0,
                    "decode_8K_spread": 0.002,
                    "passkey_ok": True,
                }
            },
        },
    )
    _write_json(
        prof_dir / "gpu0_m0_t1.json",
        {
            "schema": 1,
            "machine": "gpu0",
            "model": "m0",
            "goal": "decode_t1",
            "ctx": 2048,
            "wall_ms": 20.0,
            "bandwidth_gbs": 500.0,
            "date": "2026-12-12",
            "ops": [
                {"class": "attention", "ms": 8.0, "count": 32, "bytes": 1_000_000_000},
                {"class": "moe_experts", "ms": 10.0, "count": 32, "bytes": 4_000_000_000},
            ],
        },
    )

    out_md = tmp_path / "op_table_auto.md"
    snap1 = tmp_path / "snap1.json"
    rc = OR.main([
        "--baselines-dir", str(base_dir),
        "--profiles-dir", str(prof_dir),
        "-o", str(out_md),
        "--snapshot-out", str(snap1),
    ])
    assert rc == 0
    md = out_md.read_text()
    assert "gpu0" in md and "aaaa1111" in md and "2000.0" in md
    assert "attention (MLA / GQA / sliding / pool)" in md and "MoE experts" in md
    # attention lost = 8.0 - 2.0 = 6.0 ms > moe_experts lost = 10.0 - 8.0 = 2.0 ms -> attention ranked first
    assert md.index("attention (MLA / GQA / sliding / pool)") < md.index("MoE experts")

    # Introduce a -5% served decode regression and a +10% op regression -> must fail with rc=1
    _write_json(
        base_dir / "gpu0_bbbb2222_fast.json",
        {
            "machine": "gpu0",
            "sha": "bbbb2222",
            "models": {
                "m0": {
                    "prefill_8K": 2010.0,
                    "prefill_8K_spread": 0.004,
                    "decode_8K": 47.0,
                    "decode_8K_spread": 0.002,
                    "passkey_ok": True,
                }
            },
        },
    )
    _write_json(
        prof_dir / "gpu0_m0_t1_v2.json",
        {
            "schema": 1,
            "machine": "gpu0",
            "model": "m0",
            "goal": "decode_t1",
            "ctx": 2048,
            "wall_ms": 21.0,
            "bandwidth_gbs": 500.0,
            "date": "2026-12-13",
            "ops": [
                {"class": "attention", "ms": 8.8, "count": 32, "bytes": 1_000_000_000},
                {"class": "moe_experts", "ms": 10.0, "count": 32, "bytes": 4_000_000_000},
            ],
        },
    )
    out_md2 = tmp_path / "op_table_auto2.md"
    rc2 = OR.main([
        "--baselines-dir", str(base_dir),
        "--profiles-dir", str(prof_dir),
        "-o", str(out_md2),
        "--check-regressions", str(snap1),
        "--tol-pct", "2.0",
    ])
    assert rc2 == 1
    md2 = out_md2.read_text()
    assert "Regression Alerts" in md2
    assert "SERVED REGRESSION: gpu0/m0 decode_8K" in md2
    assert "OP REGRESSION: gpu0/m0/decode_t1/attention" in md2


def test_passkey_regression_detected():
    prev = {"served": {"m": {"x": {"prefill_8K": 100.0, "decode_8K": 10.0, "passkey_ok": True}}}, "ops": {}}
    curr = {"served": {"m": {"x": {"prefill_8K": 100.0, "decode_8K": 10.0, "passkey_ok": False}}}, "ops": {}}
    regs = OR.check_regressions(curr, prev, tol_pct=2.0)
    assert any("PASSKEY REGRESSION" in r for r in regs)
