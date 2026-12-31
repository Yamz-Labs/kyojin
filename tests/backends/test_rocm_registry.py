import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
from kyojin_core.backends.torch_rocm import TorchRocmBackend


def test_registry_collects_without_modules_and_backend_hook():
    b = TorchRocmBackend("cpu")
    got = b.fused_patterns()
    assert isinstance(got, list) and all(len(x) == 3 for x in got)
    names = [n for n, _, _ in got]
    assert len(names) == len(set(names))
    assert {"moe_shared", "moe_shared_gated", "moe_ffn", "moe_tail", "post_conv_add", "kv_conv_clip", "mix_ctl_norm", "attn_in_proj", "attn_gate",
            "hc_res_mix", "mix_pair", "norm_add_rmsnorm", "qk_norm_rope"} == set(names)
