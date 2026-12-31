"""The GLM-5 k-pool indexer's prompt-row score reduction as one compiled kernel is BITWISE the stock graph
(scores), on the GPU."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.graph import kpool_plan as KPL  # noqa: E402
from kyojin_core.graph.mla_state import KpoolState  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

H, d = 8, 32


@pytest.fixture(autouse=True)
def gpu():
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev0)


@pytest.mark.parametrize("seed", [0, 1])
def test_fused_score_reduction_is_bitwise_the_stock_graph(seed):
    mx.random.seed(seed)
    iq, pk, wt = mx.random.normal((16, H, d)) * 3.0, mx.random.normal((50, d)), mx.random.normal((16, H))
    stock = (mx.maximum((iq @ pk.T) * (d ** -0.5), 0.0) * wt[:, :, None]).sum(1)
    np.testing.assert_array_equal(np.array(KPL.dense_scores(get_ops("mlx"), iq, wt, pk, d ** -0.5)), np.array(stock))     # the raw scores, not only their top set


def test_query_chunks_are_bitwise_one_launch(monkeypatch):
    """score_rows sizes the chunks from a 512 MB budget; rows are independent, so the key lists are the chunked ones"""
    from _kpool_glm_ref import NAMES, _kw
    from test_mlx_kpool_glm import _inputs
    x = _inputs(2, D=96, Q=64, H=H, d=d, kp=4, top_k=32, steps=(200,))
    w, out = {n: mx.array(x[n]) for n in NAMES}, []
    for rows in (512, 64):
        be = MLXBackend()
        monkeypatch.setattr(be, "score_rows", lambda H, P, rows=rows: rows)
        sel = be.kpool_indexer(mx.array(x["cur"]), mx.array(x["qa"]), rope_dim=0, rope_base=1e4, eps=1e-5, state=_state(), **_kw(x), **w)
        out.append(np.array(sel.key_lists()[0]))
    np.testing.assert_array_equal(*out)


def _state():
    from kyojin_core.backends.mlx_sparse_mla import KpoolState as S
    assert issubclass(S, KpoolState)
    return S({"kind": "kpool"})


def test_indexer_keeps_no_array_of_a_finished_call():
    """a cache keyed by the arrays of a call would hold every widened tensor of the indexer"""
    import gc
    from _kpool_glm_ref import NAMES, _kw
    from test_mlx_kpool_glm import _inputs
    x = _inputs(3, D=512, Q=512, H=H, d=d, kp=4, top_k=32, steps=(512,))
    w, be = {n: mx.array(x[n]).astype(mx.float16) for n in NAMES}, MLXBackend()

    def call():
        sel = be.kpool_indexer(mx.array(x["cur"]), mx.array(x["qa"]), rope_dim=0, rope_base=1e4, eps=1e-5, state=_state(), **_kw(x), **w)
        mx.eval(sel.key_lists()[0])
        del sel
        gc.collect()
        return mx.get_active_memory()
    base = [call() for _ in range(3)][-1]
    assert max(call() for _ in range(5)) <= base + (1 << 16)
