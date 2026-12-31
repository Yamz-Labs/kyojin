# SPDX-License-Identifier: MIT
"""stepper_builder installs the MLX device: the steppers that tools build in-process submit their eager passes as the server does."""
import pytest

from kyojin_core import device
from kyojin_core.graph.exec import Executor


def test_stepper_builder_installs_the_device(monkeypatch):
    pytest.importorskip("mlx.core")
    from kyojin_core.backends import mlx_load
    from kyojin_core.backends.mlx import MLXBackend
    monkeypatch.setattr(device, "_dev", None)
    ex = Executor.__new__(Executor)
    ex.be = MLXBackend()
    assert ex._submitter(2) is None
    mlx_load.stepper_builder("deepseek_v41")
    assert ex._submitter(2) is not None
    first = device.installed()
    mlx_load.stepper_builder("deepseek_v41")
    assert device.installed() is first
