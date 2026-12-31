"""When the down stack of ReLU2 MXFP4 experts may be stored by input (graph/device_moe): no kernel or GPU needed."""
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import kyojin_core.backends  # noqa: E402
from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.graph import device_moe, expert_offload  # noqa: E402
from kyojin_core.graph import packed_experts as PX  # noqa: E402


def _stack(E, N, K, addresses=True):
    st = PX.PackedExperts(None, None, "mxfp4", shape=(E, N, K))
    st.row_ptrs = torch.arange(E) if addresses else None
    return st


def _turned(monkeypatch, up) -> bool:
    """mxfp4_stacks over fake kernels: did the down stack go through by_input?"""
    down, turned = _stack(up.n_expert, up.n_in, up.n_out), []
    fake = SimpleNamespace(from_stack=lambda s, dev: s, by_input=lambda s, k: turned.append(s) or s)
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.mxfp4_moe", fake)
    monkeypatch.setattr(kyojin_core.backends, "mxfp4_moe", fake, raising=False)
    monkeypatch.setattr(caps, "on_accel", lambda x: True)
    monkeypatch.setattr(device_moe, "relu2_stacks", lambda act, u, d: True)
    monkeypatch.setattr(PX, "run", lambda *a, **kw: "out")
    c = SimpleNamespace(be=SimpleNamespace(packed_kernels=lambda x: None), up=up, down=down, gate_up=None, gate=None, act="relu2_clamp@16",
                        x=SimpleNamespace(device="cpu"), sel=torch.zeros((1, 10)), w=None)
    assert device_moe.mxfp4_stacks(c) == "out"
    return bool(turned)


def test_the_shape_of_a_95b_moe_takes_it(monkeypatch):
    monkeypatch.delenv(expert_offload.ENV, raising=False)
    assert _turned(monkeypatch, _stack(512, 4096, 768))


@pytest.mark.parametrize("width,addresses,offload", [(768, False, False), (832, True, False), (768, True, True)],
                         ids=["up-without-addresses", "width-not-128", "offload-on"])
def test_refused(monkeypatch, width, addresses, offload):
    monkeypatch.setenv(expert_offload.ENV, "1" if offload else "0")
    assert not _turned(monkeypatch, _stack(512, 4096, width, addresses))


def test_offload_refuses_a_stack_already_by_input():
    """offload switched on after a stack was turned: an error, not a copy that reads it by output"""
    up, down = (PX.PackedExperts(torch.zeros((2, 8, 16), dtype=torch.uint8), torch.zeros((2, 8, 1), dtype=torch.uint8), "mxfp4") for _ in range(2))
    down.by_input = True
    with pytest.raises(ValueError, match="stored layout"):
        expert_offload.OffloadedPair(None, up, down, "unused", 1)
