import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.graph.ops import get_ops

same_device = get_ops("torch").same_device


def test_bare_and_indexed_device_are_the_same_device():
    t = torch.zeros(1, device="cpu")
    assert same_device(t.device, "cpu")
    assert same_device(t.device, "cpu:0")
    assert same_device(t.device, torch.device("cpu"))

