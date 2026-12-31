"""LFM2 gated_short_conv state kind (spec/state_iface.ConvTail): the conv history is a persistent buffer, snapshot / restore / reset act IN PLACE
(a captured whole-step CUDA graph keeps pointing at the buffer), and it does not hijack the Inkling short_conv state."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("kyojin_core.backends.cuda.blocks_exl3_gdn_kda")
from kyojin_core.spec import state_iface as SI


def _kind():
    ks = [k for k in SI.KINDS if getattr(k, "name", "") == "conv_tail"]
    assert ks, "ConvTail not registered"
    return ks[0]


def _state():
    return {"spec": {"kind": "conv", "conv_k": 4}, "conv": torch.arange(6, dtype=torch.float32).reshape(2, 3).contiguous()}


def test_matches_only_gated_conv():
    k = _kind()
    assert k.matches(_state())
    assert not k.matches({"spec": {"kind": "conv", "channels": 8, "k": 4}, "conv": torch.zeros(2, 3)})      # Inkling short_conv spec: not ours
    assert not k.matches({"spec": {"kind": "conv", "conv_k": 4}})                                              # empty slot


def test_snapshot_owns_a_copy_and_restore_is_in_place():
    k, st = _kind(), _state()
    buf = st["conv"]
    snap = k.snapshot(st)
    buf.add_(100.0)                                                                  # the block updates the buffer in place
    assert float(snap["conv"].sum()) == 15.0                                         # the snapshot did not alias it
    k.restore(st, snap)
    assert st["conv"] is buf and float(buf.sum()) == 15.0                            # same buffer (graph address), old content


def test_reset_zeroes_in_place_and_restore_of_empty_snapshot():
    k, st = _kind(), _state()
    buf = st["conv"]
    assert k.reset(st) and st["conv"] is buf and float(buf.abs().sum()) == 0.0
    st["conv"].add_(1.0)
    k.restore(st, {"spec": st["spec"]})                                              # snapshot of an empty sequence
    assert st["conv"] is buf and float(buf.abs().sum()) == 0.0
    assert not k.reset({"spec": st["spec"]})                                         # no buffer yet: nothing to reset in place


def test_prompt_end_mark_roundtrip_and_fresh_clone_target():
    """the served prompt-end mark (prefix reuse / fork clone) goes through the kind's hooks: without them snapshot_prefix gave None and no request got a prefix hit"""
    st = {"c": _state()}
    sn = SI.snapshot_prefix(st)
    assert sn is not None
    st["c"]["conv"].add_(100.0)
    assert SI.restore_prefix(st, sn)
    assert float(st["c"]["conv"].sum()) == 15.0
    dst = {"c": {"spec": {"kind": "conv", "conv_k": 4}}}            # fresh session: buffer not allocated yet
    assert SI.clone_prefix(st, dst, 5, psnap=sn)
    assert float(dst["c"]["conv"].sum()) == 15.0 and dst["c"]["conv"] is not st["c"]["conv"]


@pytest.mark.parametrize("bias", (False, True))
def test_every_device_backend_writes_the_history_in_place_with_the_reference_rows(bias):
    """a captured step reads the address of its history: prompt, decode and verify rows write one buffer, and give the rows of the functional reference"""
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.torch_mixers import gated_short_conv
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    assert CudaBackend.gated_short_conv is gated_short_conv and TorchRocmBackend.gated_short_conv is gated_short_conv
    g = torch.Generator().manual_seed(3)
    ref, D = TorchRef(), 8
    kw = dict(k=3, in_proj=torch.randn(3 * D, D, generator=g), out_proj=torch.randn(D, D, generator=g), conv=torch.randn(D, 1, 3, generator=g),
              conv_bias=torch.randn(D, generator=g) if bias else None)
    a, b, buf = {}, {}, None
    for T in (5, 1, 1, 4, 2, 1):
        x = torch.randn(T, D, generator=g)
        y, want = gated_short_conv(ref, x, state=a, **kw), ref.gated_short_conv(x, state=b, **kw)
        torch.testing.assert_close(y, want, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(a["conv"], b["conv"], rtol=1e-6, atol=1e-6)
        buf = a["conv"] if buf is None else buf
        assert a["conv"] is buf


def test_a_step_with_a_gated_conv_is_captured_on_both_devices():
    from types import SimpleNamespace as NS
    from kyojin_core.graph import capture_plan as cp
    from kyojin_core.graph.device_policy import CUDA_PLAN, ROCM_PLAN
    for plan in (CUDA_PLAN, ROCM_PLAN):
        for k in (1, 3):
            assert cp._stateful_ok(NS(block="gated_short_conv", state="c", weights={}, params={"k": k}), plan.capture, None) is (k > 1)
            assert "gated_short_conv" in plan.capture.stateful_blocks
