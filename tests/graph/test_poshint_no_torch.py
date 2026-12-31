# SPDX-License-Identifier: MIT
"""The graph package imports without torch (the MLX engine's venv has none): graph.poshint must not import torch at module level."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_PROBE = """
import sys
sys.modules["torch"] = None                     # any `import torch` now raises ImportError, as in a venv without torch
from kyojin_core.graph import poshint
assert poshint.pos0_hint(None) is None
assert poshint.pos0_hint([3, 4]) is None        # not a torch tensor: no hint
class Be: pass
assert poshint.host_pos0(Be(), type("P", (), {"reshape": lambda self, *a: [7]})()) == 7
print("OK")
"""


def test_poshint_imports_without_torch():
    r = subprocess.run([sys.executable, "-c", _PROBE], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), r.stderr[-2000:]
