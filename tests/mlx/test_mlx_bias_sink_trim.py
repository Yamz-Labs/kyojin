"""attn_gqa_bias_sink prompt SDPA key trim (backends/mlx.py): per query tile, only the chunk rows inside the window and
not in the future (+ the earlier rows while the tile can still see them) go to the fused SDPA, over several 256-row query tiles."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs the Metal GPU (the SDPA prompt path)", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend
from kyojin_core.backends.mlx_mla import FixedBiasSinkKV

H, KV, D, EXT = 4, 2, 64, 16


def test_trim_cuts_keys(monkeypatch):
    seen = []
    real = mx.fast.scaled_dot_product_attention

    def spy(q, k, v, **kw):
        seen.append(k.shape[2])
        return real(q, k, v, **kw)
    monkeypatch.setattr(mx.fast, "scaled_dot_product_attention", spy)
    mx.set_default_device(mx.gpu)
    be, st = MLXBackend(), FixedBiasSinkKV(2048, {"kind": "kv", "bias_sink": True})
    rng = np.random.default_rng(3)
    r = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
    T = 768
    be.attn_gqa_bias_sink(r(T, H * D), r(T, KV * D), r(T, KV * D), r(T, H, EXT), r(T, H), mx.arange(T), n_head=H, n_kv=KV, head_dim=D,
                          glob=False, window=100, ext=EXT, state=st)
    # 3 query tiles of 256 rows; keys (+1 sink slot): [0, 256), [157, 512), [413, 768)
    assert seen == [257, 356, 356]
