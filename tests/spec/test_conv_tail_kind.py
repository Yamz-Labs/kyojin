"""spec/state_iface.ConvTail: ONE kind for the short-conv tails of every backend (torch buffers written in place, MLX values)."""
import numpy as np
import pytest

from kyojin_core.graph.mla_state import FixedConvState
from kyojin_core.spec import state_iface as SI


def _mk(fw):
    if fw == "torch":
        t = pytest.importorskip("torch")
        return lambda a: t.tensor(a), lambda x: x.numpy()
    mx = pytest.importorskip("mlx.core")
    return mx.array, np.array


def _fixed(arr, rows=8):
    st = FixedConvState({"k": 4})
    st["h0"], st["x0"] = arr(np.arange(6, dtype=np.float32).reshape(3, 2)), arr(np.zeros((rows, 2), dtype=np.float32))
    return st


@pytest.mark.parametrize("fw", ["torch", "mlx"])
@pytest.mark.parametrize("keep", [0, 1, 2, 4])
def test_recorded_rows_rewind_like_a_shorter_call(fw, keep):
    arr, host = _mk(fw)
    st = {"c": _fixed(arr)}
    assert SI._kind_of(st["c"]).name == "conv_tail"
    snap, x = SI.snapshot_states(st), 10 + np.arange(16, dtype=np.float32).reshape(8, 2)
    st["c"]["x0"], st["c"]["h0"] = arr(x), arr(x[-3:])
    assert SI.rewind_states(st, snap, keep, rows=5)
    want = np.concatenate([np.arange(6, dtype=np.float32).reshape(3, 2), x[:keep]])[-3:]
    assert np.array_equal(host(st["c"]["h0"]), want)


@pytest.mark.parametrize("fw", ["torch", "mlx"])
def test_a_tail_without_its_rows_asks_for_a_replay(fw):
    arr, _ = _mk(fw)
    st = FixedConvState({"k": 4})
    st["hist"] = arr(np.ones((3, 2), dtype=np.float32))                   # the reference op's layout records no rows
    st = {"c": st, "r": _fixed(arr)}
    snap = SI.snapshot_states(st)
    assert not SI.rewind_states({"c": st["c"]}, snap, 1, rows=2)
    assert not SI.rewind_states({"r": st["r"]}, snap, 2, rows=9)          # more rows than the record holds


@pytest.mark.parametrize("fw", ["torch", "mlx"])
def test_snapshot_and_mark_survive_the_next_calls(fw):
    arr, host = _mk(fw)
    st = {"c": {"spec": {"kind": "conv", "channels": 2, "k": 4}, "hist": arr(np.ones((3, 2), dtype=np.float32))}}
    buf, snap, mark = st["c"]["hist"], SI.snapshot_states(st), SI.snapshot_prefix(st)
    for back in (lambda: SI.restore_states(st, snap), lambda: SI.restore_prefix(st, mark)):
        if fw == "torch":
            buf.add_(5.0)
        else:
            st["c"]["hist"] = st["c"]["hist"] + 5.0
        back()
        assert np.array_equal(host(st["c"]["hist"]), np.ones((3, 2)))
        assert fw == "mlx" or st["c"]["hist"] is buf                      # torch: the captured graphs' buffer


@pytest.mark.parametrize("keep", [1, 2, 4])
def test_a_gated_conv_verify_rewinds_to_the_state_of_its_kept_rows(keep):
    """the block declares its rows while a verify collects them: the rewound history is the one a call of the kept rows leaves, without a replay"""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.engine.graph_decode_ops import rec_sink
    from kyojin_core.spec import kda_rec
    r = np.random.default_rng(0)
    g = lambda *s: mx.array(r.standard_normal(s).astype(np.float32))                                    # noqa: E731
    D, K = 8, 3
    be, w, x = MLXBackend(), dict(in_proj=g(3 * D, D), conv=g(D, 1, K), out_proj=g(D, D)), g(7, D)
    be._linear = lambda a, m: mx.stack([m @ row for row in a])            # 1-row and 4-row products round differently: not what is tested

    def after_prompt():
        st = FixedConvState({"kind": "conv", "conv_k": K})
        be.gated_short_conv(x[:3], k=K, state=st, **w)
        return st
    st, want = after_prompt(), after_prompt()
    snap = SI.snapshot_states({"c": st}, light=True)
    with rec_sink(be, True) as sink:
        be.gated_short_conv(x[3:7], k=K, state=st, **w)
    (owner, fn, arrays), = sink
    assert owner is st
    assert not np.array_equal(np.array(st["conv"]), np.array(snap["c"]["conv"]))
    kda_rec.attach(st, fn, arrays)
    be.gated_short_conv(x[3:3 + keep], k=K, state=want, **w)
    assert SI.rewind_states({"c": st}, snap, keep, rows=4)
    assert np.allclose(np.array(st["conv"]), np.array(want["conv"]), atol=1e-6) and set(st) == set(want)
