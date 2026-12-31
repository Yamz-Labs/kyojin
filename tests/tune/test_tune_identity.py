"""Tune validators name the backend and arch through the ONE capability table (backends/caps.py), with no machine branch in tune/."""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kyojin_core.backends import caps
from kyojin_core.backends.torch_tune_hooks import TorchBackend
from kyojin_core.tune.core import SEED_DIR

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_device_arch_comes_from_the_build_profile():
    amd = SimpleNamespace(major=11, minor=5, gcnArchName="gfx1151:sramecc-:xnack-")
    nv = SimpleNamespace(major=8, minor=6, gcnArchName="NVIDIA GeForce RTX 3090")    # CUDA builds fill gcnArchName with the device name
    assert caps.device_arch(caps._TORCH_GPU_AMD, amd) == "gfx1151"
    assert caps.device_arch(caps._TORCH_GPU_NV, nv) == "sm_86"


def test_cpu_backend_validators():
    pytest.importorskip("torch")
    v = TorchBackend("cpu").validators()
    assert v["backend"] == "cpu" and v["arch"]


def test_tune_has_no_machine_branch():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "common_audit.py"), ROOT, "--json"],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out).get("common:tune", {}).get("machine_branch", 0) == 0      # the audit omits zero counts


def test_shipped_seeds_name_a_capability_profile():
    kinds = {p.kind for p in caps._PROFILES.values()}
    seeds = [f for f in os.listdir(SEED_DIR) if f.endswith(".json")]
    for f in seeds:
        assert json.load(open(os.path.join(SEED_DIR, f)))["validators"]["backend"] in kinds, f
