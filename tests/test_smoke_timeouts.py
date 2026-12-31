"""tools/smoke_timeouts.sh: a slow first request (cold 175 GB weight load) lengthens the hard timeout of the bench instead of eating it; a warm model keeps
the old 360/900 s; smoke_matrix.sh really uses the helpers and leaves the bench --budget-s alone."""
import os
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "tools", "smoke_timeouts.sh")


def _sh(expr):
    return subprocess.run(["bash", "-c", f". '{LIB}'; {expr}"], capture_output=True, text=True, timeout=20).stdout.strip()


@pytest.mark.parametrize("fast,warm,want", [(1, 0, 360), (1, 12, 360), (1, 30, 360), (0, 5, 900), (1, 95, 425), (0, 95, 965), (0, 400, 1270)])
def test_hard_timeout_adds_only_the_slow_warmup(fast, warm, want):
    assert _sh(f"smoke_hard_s {fast} {warm}") == str(want)


def test_warm_max_default_and_override():
    assert _sh("smoke_warm_max_s") == "900"
    assert _sh("SMOKE_WARM_MAX_S=200 smoke_warm_max_s") == "200"


def test_smoke_matrix_wires_the_helpers():
    s = open(os.path.join(ROOT, "tools", "smoke_matrix.sh")).read()
    assert 'smoke_hard_s "$FAST" "$warm_s"' in s and "smoke_warm_max_s" in s and "--max-time 120" not in s
    assert '--budget-s "$([[ "$FAST" -eq 1 ]] && echo "${SMOKE_BUDGET_S:-240}" || echo 600)"' in s       # the measurement budget default is unchanged (240 fast / 600 full), overridable for a longer band
    assert subprocess.run(["bash", "-n", os.path.join(ROOT, "tools", "smoke_matrix.sh")]).returncode == 0
