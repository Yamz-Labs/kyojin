"""Captured rounds with no pool of their own share one graph pool a stream (torch_graph_decode_ops.ScratchPool): the graphs replay one after the
other, so their intermediates use the same memory. What a graph hands out is copied out of that pool by the graph itself; a capture that keeps
anything else there gets a pool of its own. CUDA / ROCm only."""
import gc

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA graph capture needs a GPU", allow_module_level=True)

import kyojin_core.backends.cuda.graph_decode as gd  # noqa: E402
from kyojin_core.backends import torch_graph_decode_ops as T  # noqa: E402
from kyojin_core.engine import graph_decode_ops as R  # noqa: E402

N = 2 * 1024 * 1024                                           # fp32 rows of an intermediate: 8 MiB


def _step(x, out_rows: int, scratch: int):
    """a step with intermediates of `scratch` buffers and outputs in the shapes a round hands out: a tensor, a view of it and a nested one"""
    def fn():
        mids = [x * (k + 2) for k in range(scratch)]
        total = mids[0]
        for m in mids[1:]:
            total = total + m
        out = (total[:out_rows] + 1).clone()
        return out, {"view": out[3:11], "twice": [out * 2]}
    return fn


def _captured(fn, **kw):
    g = gd.GraphFn(fn, warmups=1, **kw)
    for _ in range(3):
        g.run()
    assert g.g is not None and g.n_capture == 1 and g.n_replay >= 1
    return g


def _check(got, ref):
    assert torch.equal(got[0], ref[0]) and torch.equal(got[1]["view"], ref[1]["view"]) and torch.equal(got[1]["twice"][0], ref[1]["twice"][0])


def _pool_spans(pool):
    return [(s["address"], s["address"] + s["total_size"]) for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) == tuple(pool)]


def _inside(t, spans):
    return any(a <= t.untyped_storage().data_ptr() < b for a, b in spans)


@pytest.fixture(autouse=True)
def fresh():
    T._SCRATCH.clear()
    gc.collect()
    torch.cuda.empty_cache()
    yield
    T._SCRATCH.clear()


# every shape: (output rows, intermediate buffers)
SHAPES = [(64, 6), (4096, 3), (200_000, 8), (32, 2), (1024, 5)]


def test_graphs_of_different_shapes_share_a_pool_and_keep_their_outputs():
    xs = [torch.arange(N, device="cuda", dtype=torch.float32) % (97 + i) for i in range(len(SHAPES))]
    refs = [_step(x, *s)() for x, s in zip(xs, SHAPES)]
    graphs = [_captured(_step(x, *s)) for x, s in zip(xs, SHAPES)]
    pools = {tuple(g.g.pool()) for g in graphs}
    assert len(pools) == 1
    spans = _pool_spans(pools.pop())
    for g in graphs:
        assert not any(_inside(t, spans) for t in T._leaves(g.out))
    held = sum(b - a for a, b in spans)
    assert held < 2 * 8 * N * 4, f"five graphs of up to 8 intermediates of 8 MiB must not stack up: {held >> 20} MiB"
    # every graph after every other one, and each output read only after all of them ran again
    for order in ([0, 1, 2, 3, 4], [4, 2, 0, 3, 1], [2, 2, 0, 4, 1, 3]):
        outs = {i: graphs[i].run() for i in order}
        for i, out in outs.items():
            _check(out, refs[i])
    for i, g in enumerate(graphs):                             # new inputs reach the outputs: the copy is part of the graph
        xs[i].add_(1)
        _check(g.run(), _step(xs[i], *SHAPES[i])())


def test_an_output_lying_on_another_graphs_intermediates_survives_it():
    """the case the copy is for: the second graph's output is allocated where the first one computes"""
    x = torch.ones(N, device="cuda")
    big = _captured(_step(x * 1000, 16, 8))                    # other values: what it computes cannot pass for the output below
    late = _captured(_step(x, 3 * N // 4, 1))
    ref = _step(x, 3 * N // 4, 1)()
    out = late.run()
    big.run()
    _check(out, ref)


def test_a_step_that_keeps_a_tensor_gets_a_pool_of_its_own():
    x = torch.ones(1 << 20, device="cuda")
    kept, state = [], {"n": 0}

    def keeps():
        state["n"] += 1
        kept[:] = [x * 3]                                      # outlives the step and is not one of its outputs
        return x + 1

    other = _captured(_step(torch.ones(N, device="cuda"), 8, 4))
    g = gd.GraphFn(keeps, warmups=1, states=lambda: [state])
    g.run()
    g.run()                                                    # captured: once in the shared pool, again in its own
    assert g.g is not None and g.n_capture == 1
    assert tuple(g.g.pool()) != tuple(other.g.pool())
    assert state["n"] == 2                                     # one eager run + one capture: the first capture was rewound
    assert torch.equal(g.run(), x + 1) and torch.equal(kept[0], x * 3)


def test_a_view_of_a_callers_buffer_stays_a_view():
    buf = torch.zeros(1024, device="cuda")
    x = torch.ones(1024, device="cuda")

    def fn():
        buf.copy_(x * 2)
        return buf[:16], x * 5

    g = _captured(fn)
    live, copied = g.run()
    assert live.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
    assert torch.equal(copied, x * 5)


def test_a_failed_capture_leaves_the_pool_usable(monkeypatch):
    x = torch.ones(N, device="cuda")
    first = _captured(_step(x, 64, 4))
    monkeypatch.setitem(R.INJECT, ("GraphFn", R.INJECT_SEEN["GraphFn"] + 1), "head")
    bad = gd.GraphFn(_step(x, 128, 4), warmups=1)
    for _ in range(3):
        _check(bad.run(), _step(x, 128, 4)())
    assert bad.g is None
    R.INJECT.clear()
    after, more = _captured(_step(x, 256, 4)), _captured(_step(x, 512, 4))
    assert tuple(after.g.pool()) == tuple(more.g.pool()) != tuple(first.g.pool())      # the failed capture's pool is given up, not the graphs in it
    spans = _pool_spans(after.g.pool())
    assert spans and not any(_inside(t, spans) for g in (after, more) for t in T._leaves(g.out))
    _check(first.run(), _step(x, 64, 4)())
    _check(after.run(), _step(x, 256, 4)())
    _check(more.run(), _step(x, 512, 4)())


def test_the_memory_goes_when_the_last_graph_does():
    x = torch.ones(N, device="cuda")
    a, b = _captured(_step(x, 64, 8)), _captured(_step(x, 128, 8))
    pool = tuple(a.g.pool())
    del a
    gc.collect()
    torch.cuda.empty_cache()
    _check(b.run(), _step(x, 128, 8)())                        # one graph gone: the other one keeps the pool
    del b
    gc.collect()
    torch.cuda.empty_cache()
    assert not _pool_spans(pool)
    c = _captured(_step(x, 64, 8))
    assert tuple(c.g.pool()) != pool
    _check(c.run(), _step(x, 64, 8)())


def _shares_the_pool(fn):
    """fn() captured with no pool of its own lands in the stream's shared one, i.e. its capture left nothing there but its outputs"""
    other = _captured(_step(torch.ones(N, device="cuda"), 64, 2))
    g = _captured(fn)
    assert tuple(g.g.pool()) == tuple(other.g.pool())


def test_a_routers_handle_on_its_last_outputs_leaves_the_step_in_the_shared_pool():
    from kyojin_core.backends.rocm.kernels.router_topk import RouterTopk
    router = RouterTopk(dict(D=64, E=32, K=4))
    x, R = torch.randn(2, 64, device="cuda"), torch.randn(32, 64, device="cuda").half()
    router.route(x, R, None)                                   # its scratch is made outside any graph

    def fn():
        sel, wt, _ = router.route(x, R, None)
        return sel + 0, wt + 0
    _shares_the_pool(fn)


def test_the_memos_of_a_backend_no_executor_names_leave_the_step_in_the_shared_pool():
    class Backend:                                             # a drafter's: its pass is a graph of its own, with no lanes
        _hm = _anm = None
    be, x = Backend(), torch.ones(1024, device="cuda")
    T.MEMO_HOLDERS.add(be)

    def fn():
        be._hm = (None, 0, x * 2)                              # what a norm keeps for the linear after it
        return x + 1
    _shares_the_pool(fn)
