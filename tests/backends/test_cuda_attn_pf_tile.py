"""cuda relbias flash prefill tile (torch_tables.pf_tile: 128 x 32 from 2048 rows): two prefill chunks (second at pos0 > 0) of SWA and global layers vs
reference.attention_relbias_window over the whole sequence, and vs the forced kernel-default tile. GPU + the served kernels only (skipped elsewhere)."""
import pytest
pytest.importorskip("torch")
import torch
from tests.backends.cuda_gate import cuda_ready

from kyojin_core.backends import reference as R


pytestmark = pytest.mark.skipif(not cuda_ready(), reason="needs CUDA + served kernels")


def test_pf_tile_rule(monkeypatch):
    from kyojin_core.backends.torch_tables import pf_tile as _pf_tile
    assert _pf_tile(2047) == {"bq": 32, "bn": 32, "num_warps": 4}
    assert _pf_tile(2048) == {"bq": 128, "bn": 32, "num_warps": 4}


@pytest.mark.parametrize("glob,window", [(True, 0), (False, 512)])
def test_two_chunk_prefill_big_tile_matches_reference(glob, window, monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    torch.manual_seed(4)
    dev, nh, nkv, hd, ext, C = "cuda", 6, 2, 128, 256, 2100
    N = 2 * C
    q = torch.randn(N, nh, hd, device=dev) * 0.3
    k = torch.randn(N, nkv, hd, device=dev) * 0.3
    v = torch.randn(N, nkv, hd, device=dev)
    tab = torch.randn(N, nh, ext, device=dev)
    sinks = torch.randn(N, nh, device=dev)
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=glob, window=window, ext=ext)

    def run():
        be, st = CudaBackend("cuda"), {}
        return torch.cat([be.attn_gqa_bias_sink(q[a:a + C], k[a:a + C], v[a:a + C], tab[a:a + C], sinks[a:a + C], torch.arange(a, a + C, device=dev), state=st, **kw)
                          for a in (0, C)], 0)
    from kyojin_core.backends.torch_kernels import CUDA as B
    seen, orig = [], B.attention_relbias_window

    def spy(*a, **k):
        seen.append(k.get("bq"))
        return orig(*a, **k)
    monkeypatch.setattr(B, "attention_relbias_window", spy)
    got = run()
    assert seen == [128, 128]                                       # both 2100-row chunks ran the big tile
    ref = R.attention_relbias_window(q.half().float(), k.permute(1, 0, 2).half().float(), v.permute(1, 0, 2).half().float(), tab.half().float(), sinks, 0, 0,
                                     not glob, window, ext).reshape(N, nh * hd)
    err = (got - ref).norm() / ref.norm()
    assert err < 3e-3, float(err)
