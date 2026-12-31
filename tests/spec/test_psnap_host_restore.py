# SPDX-License-Identifier: MIT
"""A recurrent / conv snapshot kept in host RAM (_clone_inplace) restored into a slot that has no live tensor of that key (a fresh session, a reset
state): the tensor goes back on the accelerator it came from, not on the host (fn served: the PLE conv history on the CPU -> the Triton launch of
ple_conv_tail failed "Pointer argument cannot be accessed from Triton (cpu tensor?)"). The `meta` device stands for the accelerator here."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import state_iface as SI  # noqa: E402


def _host(shape, home="meta"):
    h = torch.zeros(shape)
    h._home = torch.device(home)
    return h


def test_restore_into_a_slot_with_only_host_tensors_lands_on_the_snapshot_device():
    st = {"toks": torch.empty(0, dtype=torch.long)}                   # the PLE token context lives on the host on purpose
    SI.restore_prefix({"ple": st}, {"ple": ("inplace", {"toks": torch.arange(5), "conv": _host((6, 8))})})
    assert st["conv"].device.type == "meta" and st["toks"].device.type == "cpu"


def test_restore_into_an_empty_slot():
    st = {}
    SI.restore_prefix({"ple": st}, {"ple": ("inplace", {"conv": _host((6, 8))})})
    assert st["conv"].device.type == "meta"


def test_a_live_accelerator_tensor_of_the_slot_wins():
    st = {"S": torch.zeros(2, device="meta")}
    SI.restore_prefix({"g": st}, {"g": ("inplace", {"S": torch.zeros(3), "hist": torch.zeros(4)})})
    assert st["S"].device.type == "meta" and st["hist"].device.type == "meta"


def test_cpu_pools_stay_on_the_host():
    st = {}
    SI.restore_prefix({"g": st}, {"g": ("inplace", {"S": torch.ones(3)})})
    assert st["S"].device.type == "cpu" and st["S"].sum() == 3


def test_ple_mix_moves_a_host_conv_history_to_the_pass_device(monkeypatch):
    from kyojin_core.backends.torch_ref_ple import TorchPleOps
    from kyojin_core.graph import ple_block as PB
    T, hc, D, K, dil = 12, 2, 4, 3, 2
    meta = torch.device("meta")                                                    # the accelerator
    monkeypatch.setattr(PB, "gate", lambda *a, **k: (torch.zeros(T, hc * D, device=meta), torch.zeros(T, hc * D, device=meta)))
    st = {"conv": torch.zeros((K - 1) * dil, hc * D)}                              # restored on the host
    out = PB._mix(type("Be", (), {"linear": None}), TorchPleOps(meta), torch.zeros(T, hc, D, device=meta), None, [st], T=T, eps=1e-6, ngram_size=dil,
                  conv_k=K, key=None, value=None, norm_key=None, norm_query=None, norm_conv=None, conv1d=torch.randn(hc * D, K))
    assert out.shape == (T, hc, D) and st["conv"].device == meta


def test_backend_state_kinds_decline_object_states():
    """a backend's kinds are registered process-wide (cuda/backend.py at import): an object state of another backend (MLX MlaKV) must fall through to
    its own kind, not raise TypeError in the CUDA ConvHist matcher"""
    pytest.importorskip("torch")
    from kyojin_core.backends.cuda import backend, blocks_exl3_gdn_kda  # noqa: F401  (register the CUDA kinds)
    from kyojin_core.spec import state_iface as SI

    class Obj:
        pass
    for kind in SI.KINDS:
        assert kind.matches(Obj()) in (True, False), kind.name
