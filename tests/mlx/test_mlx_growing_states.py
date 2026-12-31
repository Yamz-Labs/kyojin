"""The fixed-shape MLX states that follow the live rows (graph/mla_state.GrowingRows), CPU: a state the stepper grows 256 -> 1024 -> 4096 holds and
answers what one built at 4096 does, and none of them keeps a conversation at the planning context (StepperStartMixin._fixed_state)."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.engine.decode_plan import grow_caps, row_room  # noqa: E402
from kyojin_core.engine.scheduler import live_bucket  # noqa: E402
from kyojin_core.engine.stepper_ops import restore_state_map, set_live, snapshot_state_map  # noqa: E402
from kyojin_core.engine.stepper_start import StepperStartMixin, _widen_stepper  # noqa: E402

CAPS = (256, 1024, 4096)
MAX = CAPS[-1]
# rows of the calls: prompt pieces and decode / verify rows, over both growth boundaries (256, 1024)
CALLS = (200, 1, 1, 1, 53, 1, 4, 700, 58, 1, 1, 1, 3, 500, 1, 1, 4)


@pytest.fixture(autouse=True)
def _cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(prev)


def _bucket(n):
    return next(c for c in CAPS if n <= c)


def _live(st, n0: int, T: int, built_large: bool) -> None:
    """Stepper._set_live of a call writing rows [n0, n0 + T), with buckets CAPS"""
    stepper = SimpleNamespace(ex=SimpleNamespace(state={"s": st}), o=SimpleNamespace(cap_bucket=_bucket), n=n0)
    set_live(stepper, n0 + T, live_bucket(n0 + T, 4, 64), MAX if built_large else 0)


def _drive(make, call):
    """-> (grown state, its outputs, state built large, its outputs, the capacities the grown one went through)"""
    out = []
    for built_large in (False, True):
        st, seen, got, n = make(), [], [], 0
        for i, T in enumerate(CALLS):
            _live(st, n, T, built_large)
            got.append(call(st, i, n, T))
            mx.eval([v for v in st.values() if isinstance(v, mx.array)])
            seen.append(st.cap)
            n += T
        out += [st, got, seen]
    grown, got, seen, large, want, seen_large = out
    assert sorted(set(seen)) == list(CAPS) and set(seen_large) == {MAX}
    return grown, got, large, want


def _same_arrays(a, b):
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], mx.array):
            assert a[k].shape == b[k].shape and a[k].dtype == b[k].dtype, k
            np.testing.assert_array_equal(np.array(a[k]), np.array(b[k]), err_msg=k)


def _same_masks(a, b, n):
    """two selections (None, a dense mask or a descriptor) over n keys: the same rows, and nothing past them"""
    assert (a is None) == (b is None)
    if a is None:
        return
    x, y = (np.array(m.to_dense_mask(n) if hasattr(m, "to_dense_mask") else getattr(m, "mask", m)) for m in (a, b))
    w = min(n, x.shape[-1], y.shape[-1])
    np.testing.assert_array_equal(x[..., :w], y[..., :w])
    assert not x[..., n:].any() and not y[..., n:].any()


def _no_cap_left(st, spec):
    """the state does not hold a conversation at the planning context, and its size is part of every program key"""
    eng = SimpleNamespace(ctx=8 * MAX, st=SimpleNamespace(ex=SimpleNamespace(state={"s": st})), _graph_states={"s": spec})
    assert StepperStartMixin._fixed_state(eng, 8 * MAX) is None
    assert grow_caps({"s": st}) == (st.cap,) and row_room({"s": st}, 8 * MAX) == st.maxcap
    _widen_stepper(SimpleNamespace(ex=eng.st.ex, rebuild=None), 8 * MAX)
    assert st.maxcap == 8 * MAX and row_room({"s": st}, 8 * MAX) == 8 * MAX
    old = st.cap
    assert st.grow_cap(2 * MAX) == 2 * MAX and st.cap == 2 * MAX != old


def _rows(seed, n, d, dtype=None):
    a = mx.array((np.random.default_rng(seed).standard_normal((n, d)) * 0.25).astype(np.float32))
    return a if dtype is None else a.astype(dtype)


def test_dsa_index_keys(monkeypatch):
    from kyojin_core.backends import mlx_dsa_indexer as MI

    def scores(self, q, w, keys, pos):                                  # the score and top-k launches are Metal: the same sums in array ops
        kv = keys[0] if keys[1] == "trans" else keys[0].T
        sc = ((q.astype(mx.float32) @ kv.astype(mx.float32)) * w[:, :, None]).sum(1)
        return mx.where(mx.arange(kv.shape[1])[None] <= pos[:, None], sc, -mx.inf)

    def topk(self, sc, K):
        best = mx.argsort(-sc, axis=-1)[:, :K]
        return mx.sort(mx.where(mx.take_along_axis(sc, best, 1) > -mx.inf, best.astype(mx.int32), -1), axis=-1)
    monkeypatch.setattr(MI._Keys, "scores", scores)
    monkeypatch.setattr(MI._Keys, "topk", topk)
    D, H, d, K = 64, 4, 32, 32
    spec = {"kind": "idx", "head_dim": d}
    one, zero = (lambda n: mx.ones((n,), dtype=mx.float32)), (lambda n: mx.zeros((n,), dtype=mx.float32))
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=one(D), q_norm_bias=zero(D), k_norm=one(d), k_norm_bias=zero(d),
              wq=_rows(1, H * d, D), wk=_rows(2, d, D), wts=_rows(3, H, D))
    be = MLXBackend()

    def call(st, i, n0, T):
        return be.token_indexer(_rows(10 + i, T, D), mx.arange(n0, n0 + T, dtype=mx.int32), state=st, **kw)

    grown, got, large, want = _drive(lambda: new_state_fixed(MAX)("s", spec), call)
    assert grown["ikT"].shape == (d, MAX)
    _same_arrays(grown, large)
    n = 0
    for T, a, b in zip(CALLS, got, want):
        n += T
        _same_masks(a, b, n)
    assert sum(a is not None for a in got) > 4
    _no_cap_left(grown, spec)


def test_growing_index_keys_stay_out_of_the_stepper_stores():
    st = new_state_fixed(MAX)("s", {"kind": "idx"})
    free = type(st)(None, {})
    free["ikT"] = mx.zeros((4, 9))
    assert free.cap is None and free.grow_cap is None and grow_caps({"s": free}) == () and row_room({"s": free}, 7) == 7


def test_qsa_block_keys(monkeypatch):
    from kyojin_core.backends import mlx_hc_qsa_ple as Q
    monkeypatch.setattr(Q._HqpOps, "qsa_fold", None)                  # Metal launches: the array ops fold on CPU
    H, hd, r, W = 4, 64, 16, 32
    spec = {"kind": "qsa", "block": r, "head_dim": hd}
    kw = dict(n_head=H, head_dim=hd, budget=64, compress_ratio=r, rope_dim=32, rope_base=10000.0, eps=1e-6,
              qk=_rows(1, W, (H + 1) * hd), q_norm=_rows(2, H, hd), k_norm=_rows(3, 1, hd)[0])
    be = Q.HcQsaPleBlocks()
    be.linear = lambda x, weight: x @ weight

    def call(st, i, n0, T):
        return be.qsa_indexer(_rows(10 + i, T, W), mx.arange(n0, n0 + T, dtype=mx.int32), state=st, **kw)

    grown, got, large, want = _drive(lambda: new_state_fixed(MAX)("s", spec), call)
    assert grown["blk_k"].shape == (MAX // r + 8, hd)
    _same_arrays(grown, large)
    n = 0
    for T, a, b in zip(CALLS, got, want):
        n += T
        _same_masks(a, b, n)
    assert sum(a is not None for a in got) > 4                        # past the budget: blocks were really selected
    _no_cap_left(grown, spec)


def test_kpool_keys():
    D, Q, H, d, kp = 48, 40, 3, 16, 4
    spec = {"kind": "kpool", "form": "ln", "kpool": kp}
    w = dict(attn_k=_rows(1, d, D), k_norm=1 + _rows(2, 1, d)[0], k_norm_bias=_rows(3, 1, d)[0], gate=_rows(4, d, D), ape=_rows(5, kp, d),
             attn_q_b=_rows(6, H * d, Q), proj=_rows(7, H, D))
    be = MLXBackend()

    def call(st, i, n0, T):
        be._cur_pos = mx.arange(n0, n0 + T, dtype=mx.int32)
        return be.kpool_indexer(_rows(10 + i, T, D), _rows(100 + i, T, Q), n_head=H, head_dim=d, top_k=12, kpool=kp, select_tail=True,
                                rope_dim=0, rope_base=1e4, eps=1e-5, state=st, **w)

    grown, got, large, want = _drive(lambda: new_state_fixed(MAX)("s", spec), call)
    assert grown["pk"].shape == (MAX // kp + grown.step_rows // kp + 3, d) and grown["val"].shape == (80, d)
    _same_arrays(grown, large)
    n = 0
    for T, a, b in zip(CALLS, got, want):
        n += T
        _same_masks(a, b, n)
    _no_cap_left(grown, spec)


def _bias_sink(spec, window):
    H, KV, D, ext = 4, 2, 16, 3
    be = MLXBackend()

    def call(st, i, n0, T):
        return be.attn_gqa_bias_sink(_rows(1 + i, T, H * D), _rows(40 + i, T, KV * D), _rows(80 + i, T, KV * D),
                                     _rows(120 + i, T, H * ext).reshape(T, H, ext), _rows(160 + i, T, H), mx.arange(n0, n0 + T), n_head=H, n_kv=KV,
                                     head_dim=D, glob=spec["glob"], window=window, ext=ext, state=st)
    return call


def test_bias_sink_global_layer():
    spec = {"kind": "kv", "bias_sink": True, "glob": True, "window": 0}
    grown, got, large, want = _drive(lambda: new_state_fixed(MAX)("s", spec), _bias_sink(spec, 0))
    assert grown["k"].shape[0] == grown["kpos"].shape[0] == MAX
    _same_arrays(grown, large)
    for a, b in zip(got, want):
        np.testing.assert_array_equal(np.array(a), np.array(b))       # a grown row not written yet is in the future (kpos), as at the start
    _no_cap_left(grown, spec)


def test_bias_sink_windowed_layer_stays_a_ring():
    spec = {"kind": "kv", "bias_sink": True, "glob": False, "window": 96}
    out = []
    for built_large in (False, True):
        st, call, n, got = new_state_fixed(MAX)("s", spec), _bias_sink(spec, 96), 0, []
        for i, T in enumerate(CALLS):
            _live(st, n, T, built_large)
            got.append(np.array(call(st, i, n, T)))
            n += T
        assert st["k"].shape[0] == 96
        out += [st, got]
    _same_arrays(out[0], out[2])
    for a, b in zip(out[1], out[3]):
        np.testing.assert_array_equal(a, b)
    _no_cap_left(out[0], spec)


def _cpu_tq_kit():
    """the MLX TurboQuant kit with a stand-in quantiser: the Metal row write needs the GPU, the pool writes around it are the kit's own"""
    from kyojin_core.backends import mlx_tq_kv as M

    class Kit(M._Kit):
        def row_write(self, kn, vn, rk, rv, sk, sv, p0, kbits, vbits):
            out = []
            for x, bits in ((kn, kbits), (vn, vbits)):
                out += [(x[..., :x.shape[-1] // 32 * bits].astype(mx.float32) * 999).astype(mx.uint32), x[..., 0]]
            return (*out, rk, rv, sk, sv)

        def compile(self, fn):
            return fn
    return Kit()


def test_turboquant_pool(monkeypatch):
    from kyojin_core.engine import tq_store as S
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:32")
    KV, D = 2, 128
    spec = {"kind": "kv", "n_kv": KV, "head_dim": D}
    kit = _cpu_tq_kit()

    def make():
        st = new_state_fixed(MAX)("s", spec)
        assert type(st).__name__ == "FixedTqKV"
        st.kit = kit
        return st

    def call(st, i, n0, T):
        if "kw" not in st:
            st._alloc(KV, D, "float16")
        kn, vn = (_rows(seed + i, KV * T, D, mx.float16).reshape(1, KV, T, D) for seed in (10, 60))
        info = np.array(S.fixed_write(kit.o, kit, st, kn, vn, mx.arange(n0, n0 + T, dtype=mx.int32)))
        assert info[4] == st.capT == st["ks"].shape[2] and st["kw"].shape[2] * 32 == st.capT == st["vw"].shape[2]
        return np.delete(info, 4)                                     # capT, the one figure of the kernel's row that follows the capacity

    grown, got, large, want = _drive(make, call)
    assert grown.capT == MAX + 32
    _same_arrays(grown, large)
    np.testing.assert_array_equal(np.stack(got), np.stack(want))
    _no_cap_left(grown, spec)


@pytest.mark.parametrize("spec,name", [({"kind": "idx"}, "ikT"), ({"kind": "qsa", "block": 8, "head_dim": 4}, "blk_k"),
                                       ({"kind": "kpool", "form": "ln", "kpool": 4}, "pk"), ({"kind": "kv", "bias_sink": True, "glob": True}, "k")])
def test_a_restored_smaller_snapshot_is_grown_again(spec, name):
    """a snapshot brings the buffers of its capacity: the state reads them, not the capacity it had grown to"""
    st = new_state_fixed(MAX)("s", spec)
    shape = {"ikT": lambda c: (3, c), "blk_k": lambda c: (c // 8 + 8, 3), "pk": lambda c: (c // 4 + 5, 3), "k": lambda c: (c, 2, 3)}[name]
    st.grow_cap(256)
    st[name] = mx.random.normal(shape(256))
    if name == "pk":
        st._k = 4
    snap, held = snapshot_state_map({"s": st}), np.array(st[name])
    assert st.grow_cap(MAX) == MAX and st[name].shape == shape(MAX)
    restore_state_map({"s": st}, snap)
    assert st.cap == 256 and grow_caps({"s": st}) == (256,)
    assert st.grow_cap(1024) == 1024 and st[name].shape == shape(1024)
    got = np.array(st[name])
    np.testing.assert_array_equal(got[tuple(map(slice, held.shape))], held)


def test_the_drafter_states_are_widened_too():
    make = new_state_fixed(MAX)
    spec = {"kind": "kv", "n_kv": 2, "head_dim": 8}

    def stepper(drafter):
        return SimpleNamespace(ex=SimpleNamespace(state={"s": make("s", spec)}), drafter=drafter, rebuild=None)

    block = SimpleNamespace(state=SimpleNamespace(states={"d": make("d", spec)}))
    own_executor = SimpleNamespace(state=SimpleNamespace(n_ctx=0), ex=SimpleNamespace(state={"d": make("d", spec), "none": None}))
    for dr, states in ((block, block.state.states), (own_executor, own_executor.ex.state)):
        st = stepper(dr)
        st.rebuild = lambda dr=dr: stepper(dr)
        _widen_stepper(st, 2 * MAX)
        assert st.ex.state["s"].maxcap == states["d"].maxcap == 2 * MAX
        assert st.rebuild().ex.state["s"].maxcap == 2 * MAX
    _widen_stepper(stepper(None), 2 * MAX)
