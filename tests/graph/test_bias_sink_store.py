"""graph/bias_sink: one KV store and one attention for every array library. The fixed store (positions, or a ring of `window` rows) and the growing
store give the same rows for any chunking; the ring plan writes each surviving row once at position % cap."""
import numpy as np
import pytest

from kyojin_core.graph import bias_sink as BS
from kyojin_core.graph.mla_state import FixedBiasSinkKV
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import window_policy as WP

H, KV, D, EXT = 4, 2, 16, 8


@pytest.mark.parametrize("cap", [1, 5, 16])
def test_ring_spans_place_the_newest_rows(cap):
    for p0 in range(0, 40):
        for T in range(1, 40):
            ring, want = {}, {p % cap: p for p in range(p0, p0 + T)}
            spans = WP.ring_spans(p0, T, cap)
            for a, b in spans:
                at = (p0 + a) % cap
                assert a < b and at + b - a <= cap
                ring.update({at + i: p0 + a + i for i in range(b - a)})
            assert ring == want and sum(b - a for a, b in spans) == len(want)


@pytest.mark.parametrize("n_old,window", [(0, 0), (0, 5), (7, 0), (7, 5), (30, 5)])
def test_tile_keys_keep_every_visible_key(n_old, window):
    for q0 in range(0, 24, 4):
        a, b = WP.tile_keys(q0, q0 + 4, n_old, window)
        for q in range(q0, q0 + 4):
            low = n_old + q - window + 1 if window else 0
            assert b > n_old + q and a <= max(0, low)


@pytest.mark.parametrize("framework", ["torch", "mlx"])
@pytest.mark.parametrize("glob,window", [(True, 0), (True, 6), (False, 0), (False, 6), (False, 20)])
@pytest.mark.parametrize("chunks", [[40], [10, 1, 1, 4, 1, 23], [3, 9, 28]])
def test_fixed_and_growing_stores_agree(framework, glob, window, chunks):
    if framework == "mlx":
        mx = pytest.importorskip("mlx.core")
        mx.set_default_device(mx.cpu)
    if framework == "torch":
        pytest.importorskip("torch")
    o, rng = get_ops(framework), np.random.default_rng(0)
    rows = [rng.standard_normal(s).astype(np.float32) for s in ((40, H * D), (40, KV * D), (40, KV * D), (40, H, EXT), (40, H))]

    def run(state, sizes):
        out, p = [], 0
        for T in sizes:
            x = [o.asarray(r[p:p + T]) for r in rows]
            out.append(o.to_numpy(BS.attend(o, BS.BiasSinkKern(), *x, o.asarray(np.arange(p, p + T, dtype=np.int32)), n_head=H, n_kv=KV, head_dim=D,
                                            glob=glob, window=window, ext=EXT, state=state)))
            p += T
        return np.concatenate(out)
    want = run({}, [40])
    np.testing.assert_allclose(run({}, chunks), want, atol=2e-5)
    np.testing.assert_allclose(run(FixedBiasSinkKV(48, {"glob": glob, "window": window}), chunks), want, atol=2e-5)


def test_static_ring_store_reads_the_window():
    """engine/kv_ring.write_window_kv (the fp16 store of the device kernels) over the same ring plan: the keys read are the window, in position order"""
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import kv_ring as KR
    state, window, p = {}, 4, 0
    KR.alloc_static_kv(state, torch, 1, 1, 0, window, True, "cpu")
    for T in (700, 1, 500, 1100, 3, 1024):
        x = torch.arange(p, p + T).reshape(T, 1, 1).float()
        kk, vv, lo = KR.write_window_kv(state, torch, x, -x, p, window, True)
        want = torch.arange(max(0, p - window + 1), p + T).half()
        assert lo == max(0, p - window + 1) and torch.equal(kk[0, :, 0], want) and torch.equal(vv[0, :, 0], -want)
        p += T


def test_few_sink_logits_are_served():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs the Metal GPU")
    from kyojin_core.backends.mlx import MLXBackend
    mx.set_default_device(mx.gpu)
    r = lambda *s: mx.array(np.random.default_rng(1).standard_normal(s).astype(np.float32))
    kw = dict(n_head=6, n_kv=2, head_dim=128, glob=True, window=0, ext=EXT)
    rows = r(1, 6 * 128), r(1, 2 * 128), r(1, 2 * 128), r(1, 6, EXT), r(1, 6), mx.arange(1)
    want = BS.attend(get_ops("mlx"), BS.BiasSinkKern(), *rows, **kw, state={})
    assert np.allclose(np.array(MLXBackend().attn_gqa_bias_sink(*rows, **kw, state={})), np.array(want), atol=1e-5)
