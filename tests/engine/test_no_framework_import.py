"""WP A1/A4 contract: the engine package imports no mlx / torch."""
import subprocess
import sys


def test_engine_modules_import_without_mlx_or_torch():
    code = ("import sys\n"
            "import kyojin_core.engine.prefix_cache, kyojin_core.engine.kv_budget, kyojin_core.engine.memguard, kyojin_core.device\n"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('mlx', 'torch', 'mlx_lm')]\n"
            "assert not bad, bad\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]
