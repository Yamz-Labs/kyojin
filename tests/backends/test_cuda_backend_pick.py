"""Which backend serves a graph: one per runtime row, whatever blocks the graph has, and it implements them.
Regression: a raw-weight CUDA backend with inherited, unusable blocks was once picked and a served model no longer started on CUDA."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import registry  # noqa: E402

BLOCKS = ("add", "attn_gqa", "attn_gqa_bias_sink", "dense_mlp", "depth_mix", "embed", "gdn", "hc_collapse", "hc_gated_mix", "head_norm_clip",
          "hyper_connection", "linear", "lm_head", "loop_control", "moe_experts", "moe_route", "ple_ngram", "rmsnorm", "short_conv", "sigmoid_gate",
          "stream_read", "token_indexer")


@pytest.mark.parametrize("hip,cls", [(None, "CudaBackend"), ("7.1", "TorchRocmBackend")])
def test_the_build_picks_the_backend(monkeypatch, hip, cls):
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    rt = registry.graph_backend("cuda")
    C = registry.backend_class(rt.kind)
    assert C.__name__ == cls and set(BLOCKS) <= C.implemented(object.__new__(C))
