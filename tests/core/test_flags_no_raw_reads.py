"""Every lever in the ext/mlx flags table is read through flags.value(): no module re-parses its KYOJIN_* variable with its own default."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "kyojin_core" / "ext" / "mlx"


def test_table_levers_have_no_raw_environ_read():
    names = set(re.findall(r'Flag\("(KYOJIN_\w+)"', (ROOT / "flags.py").read_text()))
    raw = re.compile(r'os\.environ\.get\(\s*"(KYOJIN_\w+)"\s*,\s*"[^"]*"\s*\)')
    bad = [f"{p.name}: {m.group(1)}" for p in ROOT.glob("*.py") if p.name != "flags.py"
           for m in raw.finditer(p.read_text()) if m.group(1) in names]
    assert not bad, bad


def test_value_reads_live_environment(monkeypatch):
    from kyojin_core.ext.mlx import flags
    monkeypatch.setenv("KYOJIN_FP8STORED", "0")
    assert flags.value("fp8stored") == "0"


def test_core_modules_outside_ext_mlx_read_table_levers_through_flags():
    core = ROOT.parents[1]
    names = set(re.findall(r'Flag\("(KYOJIN_\w+)"', (ROOT / "flags.py").read_text()))
    raw = re.compile(r'os\.environ\.get\(\s*"(KYOJIN_\w+)"\s*[,)]')
    done = {"KYOJIN_CHAT_FALLBACK",
            "KYOJIN_LOOP_GUARD", "KYOJIN_MLX_CACHE_GB",
            "KYOJIN_MLX_CHUNK", "KYOJIN_MLX_STREAM", "KYOJIN_MAC_SPEC",
            "KYOJIN_TORCH_STREAM", "KYOJIN_PF_SDPA_LR",
            "KYOJIN_PREFILL_CHUNK", "KYOJIN_PREFILL_CHUNK_PROFILE", "KYOJIN_WARMUP_ROWS", "KYOJIN_SPEC", "KYOJIN_SPEC_DEPTH"}
    bad = [f"{p.relative_to(core)}: {m.group(1)}" for p in core.rglob("*.py") if ROOT not in p.parents
           for m in raw.finditer(p.read_text()) if m.group(1) in names and m.group(1) in done]
    assert not bad, bad
