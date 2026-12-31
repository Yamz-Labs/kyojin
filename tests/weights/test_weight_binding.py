# SPDX-License-Identifier: MIT
"""weights/binding.WeightBinding: neutral interface, one implementation per framework chosen by the registry, no name routing."""
import ast
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_neutral_interface_imports_no_framework():
    code = "import sys, kyojin_core.weights.binding\nbad = [m for m in ('torch', 'mlx') if m in sys.modules]\nassert not bad, bad"
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr


def test_backend_chooses_its_binding_no_name_table():
    import pytest
    from kyojin_core.backends import registry
    from kyojin_core.weights.binding import WeightBinding
    from kyojin_core.weights.hc_hybrid_hf import binding_of
    assert not hasattr(registry, "WEIGHTS") and not hasattr(registry, "weights")
    pytest.importorskip("torch")
    t = binding_of("torch_ref")
    assert type(t).__name__ == "TorchWeightBinding"
    assert binding_of("torch_ref") is t and binding_of(registry.backend_class("rocm")) is t and binding_of(t) is t
    assert isinstance(t, WeightBinding)
    pytest.importorskip("mlx.core")
    m = binding_of("mlx")
    assert type(m).__name__ == "MlxWeightBinding"
    assert isinstance(m, WeightBinding)


def test_mlx_weights_import_pulls_no_torch():
    code = "import sys, kyojin_core.backends.mlx_weights\nassert 'torch' not in sys.modules, 'torch'"
    p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr


def test_hc_raw_u8_mlx_equals_torch(tmp_path):
    import numpy as np
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from kyojin_core.backends.mlx_weights import MlxWeightBinding
    from kyojin_core.backends.torch_weights import TorchWeightBinding
    g = torch.Generator().manual_seed(0)
    ts = {"a": torch.randn(3, 5, generator=g).to(torch.bfloat16), "b": torch.randint(0, 255, (4, 8), generator=g, dtype=torch.uint8),
          "c": torch.randn(2, 3, 4, generator=g), "d": torch.randn(6, 2, generator=g).to(torch.float8_e4m3fn)}
    p = str(tmp_path / "s.safetensors")
    save_file(ts, p)
    for k in ts:
        a, b = TorchWeightBinding().hc_raw_u8(p, k), MlxWeightBinding().hc_raw_u8(p, k)
        assert a.shape == b.shape and a.dtype == b.dtype == np.uint8 and a.tobytes() == b.tobytes(), k


def test_bindings_have_no_getattr_importlib_or_cross_framework_reach():
    for f in ("mlx_weights.py", "torch_weights.py"):
        src = (ROOT / "kyojin_core" / "backends" / f).read_text()
        tree = ast.parse(src)
        assert not [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__getattr__" for t in n.targets)]
        assert not [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "__getattr__"]
        assert "importlib" not in src
    assert "torch_weights" not in (ROOT / "kyojin_core/backends/mlx_weights.py").read_text()
