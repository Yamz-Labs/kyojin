"""Pure-mx attn_swa_pool / rope_head_norm vs the torch fp32 reference (same blocks, random weights at the real HCA dims): chunked prefill with odd chunk sizes + T=1 steps."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
from kyojin_core.backends.mlx_swa_pool import MlxSwaPool
from kyojin_core.backends.torch_ref import TorchSwaPoolAttn

YARN = dict(factor=16, orig=65536, beta_fast=32, beta_slow=1)
A = dict(n_head=8, head_dim=512, rope_dim=64, window=128, ratio=128, eps=1e-6, base=160000.0, yarn=YARN)


def rel(a, b):
    a, b = np.array(a, np.float64), np.array(b, np.float64)
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


@pytest.mark.parametrize("chunks", [[300, 1, 1, 1, 1], [128, 128, 1, 1], [37, 91, 5, 200, 1, 1, 1], [125, 7, 7, 7, 1], [100, 28, 1, 1, 7]])
@pytest.mark.usefixtures("mlx_cpu")
def test_swa_pool(chunks):
    rng = np.random.default_rng(0)
    D, hd, H = 256, 512, A["n_head"]
    N = sum(chunks)
    q = rng.normal(size=(N, H * hd)).astype(np.float32)
    kv = rng.normal(size=(N, hd)).astype(np.float32)
    x = rng.normal(size=(N, D)).astype(np.float32)
    w = dict(sinks=rng.normal(size=H).astype(np.float32), ckv=(rng.normal(size=(hd, D)) / 16).astype(np.float32), cgate=(rng.normal(size=(hd, D)) / 16).astype(np.float32),
             cape=rng.normal(size=(128, hd)).astype(np.float32), cnorm=(1 + rng.normal(size=hd) / 10).astype(np.float32))
    ref_state, ref = {}, TorchSwaPoolAttn()
    o_ref = ref.attn_swa_pool(torch.tensor(q), torch.tensor(kv), torch.tensor(x), torch.arange(N), state=ref_state, **A, **{k: torch.tensor(v) for k, v in w.items()}).numpy()
    be, st, outs, a = MlxSwaPool(), {}, [], 0
    wm = {k: mx.array(v) for k, v in w.items()}
    for c in chunks:
        o = be.attn_swa_pool(mx.array(q[a:a + c]), mx.array(kv[a:a + c]), mx.array(x[a:a + c]), mx.arange(a, a + c, dtype=mx.int32), state=st, **A, **wm)
        outs.append(np.array(o))
        a += c
    assert rel(np.concatenate(outs), o_ref) < 1e-3


def test_rope_head_norm():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 8 * 512)).astype(np.float32)
    pos = np.arange(1900, 1950)
    for norm, inv in [(True, False), (False, False), (False, True)]:
        k = dict(n_head=8, head_dim=512, rope_dim=64, base=160000.0, norm=norm, inverse=inv, yarn=YARN)
        r = TorchSwaPoolAttn().rope_head_norm(torch.tensor(x), torch.tensor(pos), **k).numpy()
        m = MlxSwaPool().rope_head_norm(mx.array(x), mx.array(pos.astype(np.int32)), **k)
        assert rel(np.array(m), r) < 1e-5
