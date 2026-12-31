"""attn_mla_dsa on MLX: the block is registered, the DS4.1 graph builder carries the layer + text config on the kv state, new_state returns the DS4.1 attention state."""
import pytest

mx = pytest.importorskip("mlx.core")


def test_registered_and_state():
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends import mlx_mla
    assert "attn_mla_dsa" in MLXBackend().blocks() and MLXBackend.attn_mla_dsa.__qualname__ == "DsaBlock.attn_mla_dsa"
    pytest.importorskip("mlx_vlm.models.deepseek_v41.language")
    cfg = {"compress_ratios": [0, 0, 2, 2]}
    st = mlx_mla.new_state("kv2", {"kind": "kv", "layer": 2, "mla_dsa": cfg})
    st3 = mlx_mla.new_state("kv3", {"kind": "kv", "layer": 3, "mla_dsa": cfg})
    assert st.cache is st3.cache and st.n == 0                       # one cache per sequence: layers created in graph order share the handoff
    assert mlx_mla.new_state("kv0", {"kind": "kv", "layer": 0, "mla_dsa": cfg}).cache is not st.cache      # a layer index that does not grow = new sequence
    assert type(mlx_mla.new_state("kv0", {"kind": "kv", "heads": 1})).__name__ == "MlaKV"
