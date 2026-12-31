"""graph/fuse_stream: a stream write + the reads after it are one node, and its one launch gives the bits of the launches it replaces."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend            # noqa: E402
from kyojin_core.ext.mlx import gpu_port_glue as G         # noqa: E402
from kyojin_core.graph.fuse_stream import fuse_stream      # noqa: E402
from kyojin_core.graph.spec import Graph, Node             # noqa: E402


@pytest.fixture
def _gpu():
    if not mx.metal.is_available():
        pytest.skip("Metal kernel")
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev)


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("two", [False, True])
@pytest.mark.parametrize("reads", [1, 2])
@pytest.mark.parametrize("R,S,D", [(1, 3, 3072), (7, 3, 3072), (65, 2, 1000), (3, 4, 4096), (2, 3, 44)])
def test_bit_equal(_gpu, dt, two, reads, R, S, D, monkeypatch):
    mx.random.seed(R + D + reads)
    be = MLXBackend()
    n = lambda *s: mx.random.normal(s)
    x, u, v = (n(R, S, D) * 2).astype(dt), n(R, D).astype(dt), (n(R, D) * 0.3).astype(dt) if two else None
    kw = dict(eps=1e-5, max_forget=0.1, write=n(S), retention=n(S), logit=n(S), norm=n(D) * 0.3 + 1)
    if reads == 2:
        kw.update(logit2=n(S), norm2=n(D) * 0.3 + 1)
    ran, kernel = [], G.stream_write_read
    monkeypatch.setattr(G, "stream_write_read", lambda *a: ran.append(1) or kernel(*a))
    got, ref = be.stream_write_read(x, u, v, **kw), be.write_then_read(x, u, v, **kw)
    assert ran and len(got) == len(ref) == 1 + reads
    for _ in range(20):                          # the block sums of the two reads must not share their slots: that race shows now and then
        assert all(a.dtype == dt and mx.array_equal(a, b) for a, b in zip(got, ref))
        got = be.stream_write_read(x, u, v, **kw)


def _graph(reads, keep_sum=False):
    nodes = [Node("e", "add", ("r", "s"), ("u",)), Node("w", "stream_write", ("S", "u"), ("S1",), {"max_forget": 0.1}, {"write": "wl", "retention": "rl"})]
    nodes += [Node(f"r{i}", "stream_read", ("S1",), (f"y{i}",), {"eps": 1e-5}, {"logit": f"g{i}", "norm": f"n{i}"}) for i in range(reads)]
    return Graph("t", {}, ("S", "r", "s"), ("S1", *(f"y{i}" for i in range(reads)), *(("u",) if keep_sum else ())), nodes)


def test_pass_folds_sum_write_and_reads():
    g = fuse_stream(_graph(2))
    g.validate()
    (n,) = g.nodes
    assert (n.id, n.block, n.ins, n.outs) == ("w", "stream_write_read", ("S", "r", "s"), ("S1", "y0", "y1"))
    assert n.weights == {"write": "wl", "retention": "rl", "logit": "g0", "norm": "n0", "logit2": "g1", "norm2": "n1"} and n.tags["fused"] == ("e", "w", "r0", "r1")


def test_pass_leaves_what_something_else_reads():
    assert [n.block for n in fuse_stream(_graph(1, keep_sum=True)).nodes] == ["add", "stream_write_read"]        # u is an output: the sum stays
    assert [n.block for n in fuse_stream(_graph(3)).nodes] == ["stream_write_read", "stream_read"]
    g = _graph(0)
    assert fuse_stream(g) is g
    assert [n.block for n in fuse_stream(_graph(1), skip={"w"}).nodes] == ["add", "stream_write", "stream_read"]
