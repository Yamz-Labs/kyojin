# SPDX-License-Identifier: MIT
"""Every non-Python file of kyojin_core reaches an installed copy: a kernel source missing from the wheel breaks the build on the user's machine."""
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOT_SHIPPED = {".md"}


def test_package_data_covers_every_tracked_file():
    r = subprocess.run(["git", "ls-files", "kyojin_core"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode or not r.stdout:
        pytest.skip("not a git checkout")
    tracked = {ROOT / f for f in r.stdout.split() if not f.endswith(".py") and Path(f).suffix not in NOT_SHIPPED}
    globs = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]["kyojin_core"]
    shipped = {p for g in globs for p in (ROOT / "kyojin_core").glob(g)}
    assert not sorted(str(p.relative_to(ROOT)) for p in tracked - shipped)
