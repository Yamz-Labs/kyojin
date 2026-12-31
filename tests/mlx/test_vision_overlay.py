"""MLX image prompt path: vision/graph_hook (Executor.run) places the rows once per run and routes the image rows with bias_vl."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


class _Vis:
    image_token_id = 7
    tower = None                                                       # nothing to release after a row read (vision/base._out: DROPS)

    def __init__(self, rows):
        self.r = rows
        self.stats = {"encodes": 0, "row_hits": 0}

    def release(self):
        pass

    def positions(self, ids, spans):                                   # 1-D rope (DS4.1)
        return None

    def out(self, plan):
        from kyojin_core.vision.base import VisionOut
        return VisionOut(self.r, None, ())


def _span(start, rows):
    from kyojin_core.vision.base import Span

    class P:
        n_tokens = int(rows.shape[0])
    return Span(start, P(), _Vis(rows))


def _count_overlays(monkeypatch):
    from kyojin_core.vision import graph_hook as GH
    calls = []
    real = GH.overlay

    def counted(out, spans, a):
        calls.append(a)
        return real(out, spans, a)
    monkeypatch.setattr(GH, "overlay", counted)
    return calls


@pytest.mark.parametrize("start,n", [(3, 3), (6, 4)])
def test_stepper_overlay_once_and_exact(start, n, monkeypatch):
    """Served Mac path, ONE hook (Executor.run -> vision/graph_hook.run_with_context, VisionRun set by the engine): rows equal to the table rows
    of known ids give BIT-EXACT the logits of that text prompt, the overlay runs exactly once per prompt piece the span touches (the span at
    6..9 crosses the piece boundary, chunk 8). Without the context: other logits."""
    from tests.server.test_mlx_engine_smoke import _stepper
    from kyojin_core.vision.graph_hook import VisionRun
    mx.set_default_device(mx.cpu)
    calls = _count_overlays(monkeypatch)
    text = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    tid = 2
    st = _stepper()
    rows = st.ex.w("embed.weight")[mx.array(text[start:start + n])]
    real = text[:start] + [tid] * n + text[start + n:]
    sp = _span(start, rows)
    sp.vision.image_token_id = tid
    st.ex.vision = VisionRun([sp], None, start=0, end=len(real))
    lg_img = np.array(st.prefill(real)[-1])
    pieces = 1 if start + n <= 8 else 2
    assert calls == ([0] if pieces == 1 else [0, 8])
    assert st.ex.vision.done and not st.ex.patch                      # the image patches live for their run only
    st.ex.vision = None
    lg_txt = np.array(_stepper().prefill(text)[-1])
    lg_raw = np.array(_stepper().prefill(real)[-1])
    assert np.array_equal(lg_img, lg_txt)
    assert not np.array_equal(lg_raw, lg_txt)


def test_engine_image_request_once_and_exact(monkeypatch):
    """MlxEngine.submit(vl, real_ids) end to end on the tiny graph: one overlay per piece, greedy tokens == the text prompt's, and a text
    request afterwards runs without any patch"""
    from tests.server.test_mlx_engine_smoke import _stepper
    from kyojin_core.server.mlx_engine import MlxEngine
    mx.set_default_device(mx.cpu)
    calls = _count_overlays(monkeypatch)
    text = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    tid, start, n = 2, 6, 4
    probe = _stepper()
    rows = probe.ex.w("embed.weight")[mx.array(text[start:start + n])]
    mx.eval(rows)                                                      # evaluated here: the engine thread has its own streams
    sp = _span(start, rows)
    sp.vision.image_token_id = tid
    real = text[:start] + [tid] * n + text[start + n:]
    virt = text[:start] + [10 ** 9 + i for i in range(n)] + text[start + n:]

    def gen(ids, **kw):
        eng = MlxEngine(_stepper, ctx=64, chunk=8, log=lambda *a: None)
        eng.vision_ok = True
        eng.start()
        try:
            assert eng.ready.wait(30) and eng.load_error is None
            h = eng.submit(ids, max_new=4, **kw)
            out = []
            while True:
                ev = h.events.get(timeout=60)
                if ev[0] == "tok":
                    out.append(ev[1])
                elif ev[0] == "done":
                    assert ev[1] in ("length", "stop"), ev
                    return out
                else:
                    raise AssertionError(ev)
        finally:
            eng.stop()
    ref = gen(text)
    got = gen(virt, vl=[sp], real_ids=real)
    assert got == ref and calls == [0, 8]


@pytest.mark.parametrize("tail", [None, 5])
def test_image_rows_route_with_bias_vl(tail):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.graph.vision import route_image_rows
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    be = MLXBackend()
    mx.random.seed(1)
    R, K, E, top_k = 12, 256, 64, 6
    x = mx.random.normal((R, K)).astype(mx.float16)
    w = (mx.random.normal((E, K)) * 0.05).astype(mx.float32)
    bias = mx.random.normal((E,)) * 0.5
    bvl = mx.random.normal((E,)) * 3.0
    mask = mx.array(np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0], bool))
    xin = x if tail is None else x[-tail:]
    m = mask if tail is None else mask[-tail:]
    kw = dict(top_k=top_k, score="sqrtsoftplus", norm=True, scale=1.5, router=w, bias=bias)
    lead = R - xin.shape[0]
    segs = [(max(i - lead, 0), j - lead) for i, j in ((2, 5), (7, 9)) if j > lead]
    ids, wts = route_image_rows(be.moe_route, xin, kw, bvl, segs)
    lg = xin.astype(mx.float32) @ w.T
    sc = mx.sqrt(mx.logaddexp(lg, 0.0))
    sel = sc + mx.where(m[:, None], bvl[None], bias[None])
    ref = np.argsort(-np.array(sel), axis=1, kind="stable")[:, :top_k]
    assert np.array_equal(np.sort(np.array(ids), 1), np.sort(ref, 1))
    p_ids, _ = be.moe_route(xin, **kw)
    assert not np.array_equal(np.sort(np.array(p_ids), 1), np.sort(np.array(ids), 1))      # the image bias changed the selection
