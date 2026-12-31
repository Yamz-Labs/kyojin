"""Prompt-end host snapshots (state_iface.snapshot_prefix): async copies into pinned host buffers, one sync per snapshot, async restores."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import state_iface as si  # noqa: E402


def _state(dev):
    g = torch.Generator().manual_seed(0)
    return {"S": torch.randn(2, 4, 8, 8, generator=g).to(dev), "hist": torch.randn(2, 3, generator=g).to(dev)}


def test_cpu_state_snapshot_is_a_plain_clone():
    st = _state("cpu")
    sn = si.snapshot_prefix({"l0": st})
    tag, data = sn["l0"]
    assert tag == "inplace" and torch.equal(data["S"], st["S"]) and data["S"].data_ptr() != st["S"].data_ptr()
    assert not si._pinned(data["S"])


def test_to_host_without_pend_is_the_blocking_copy():
    x = torch.arange(6.0)
    h = si._to_host(x, None)
    assert torch.equal(h, x) and h.data_ptr() != x.data_ptr()
    si._sync_pend([])                                     # nothing pending: no device call


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
def test_gpu_snapshot_pinned_roundtrip(monkeypatch):
    st = _state("cuda")
    ref = {k: v.clone() for k, v in st.items()}
    states = {"l0": st}
    sn = si.snapshot_prefix(states)
    h = sn["l0"][1]
    assert all(v.device.type == "cpu" and v.is_pinned() for v in h.values())
    assert all(torch.equal(h[k], ref[k].cpu()) for k in ref)          # complete on return (one sync inside)
    st["S"].add_(1.0)
    st["hist"].zero_()
    assert si.restore_prefix(states, sn)
    torch.cuda.synchronize()
    assert all(torch.equal(st[k], ref[k]) for k in ref)


@gpu
def test_gpu_snapshot_syncs_once(monkeypatch):
    states = {f"l{i}": _state("cuda") for i in range(6)}
    calls = []
    real = si._sync_pend
    monkeypatch.setattr(si, "_sync_pend", lambda pend: (calls.append(len(pend)), real(pend)))
    si.snapshot_prefix(states)
    assert calls == [12]                                   # 6 slots x 2 tensors, one wait

