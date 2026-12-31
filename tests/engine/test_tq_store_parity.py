"""engine/tq_store parity: the same raw rows through the torch circular store and both MLX stores (growing, fixed) give the same attention output:
a prompt chunk longer than the window, then decode rows."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.backends import mlx_tq_kv as M  # noqa: E402
from kyojin_core.backends.torch_tq import TorchTq  # noqa: E402
from kyojin_core.kv import tq_static as T  # noqa: E402

H, HK, D, CAP = 8, 2, 128, 256
CFG = dict(kbits=6, vbits=6, sink=4, window=32)
SPEC = {"kind": "kv", "n_kv": HK, "head_dim": D}


def test_prefill_then_decode_match_across_backends():
    g = np.random.default_rng(3)
    q, k, v = ((g.standard_normal((120, n * D)) * 0.5).astype(np.float32) for n in (H, HK, HK))
    st = {}
    T.alloc(st, CAP, HK, D, (6, 6, 4, 32), torch.device("cpu"))
    grow, fixed = M.TqGqaKV(SPEC, CFG), M.FixedTqKV(CAP, SPEC, CFG)
    heads = dict(n_head=H, n_kv=HK, head_dim=D)
    a = 0
    for n in (100, 1, 1, 4, 14):
        t = lambda x: torch.from_numpy(x[a:a + n].copy())
        ref = T.attend(st, t(q), t(k), t(v), a, op=lambda *x, **y: TorchTq().attn_tq_decode(*x, **y), **heads).numpy()
        st["n"] = a + n
        rows = [mx.array(x[a:a + n]) for x in (q, k, v)]
        for name, out in (("growing", grow.attend(*rows, **heads)),
                          ("fixed", fixed.attend(*rows, mx.arange(a, a + n, dtype=mx.int32), **heads))):
            o = np.array(out)
            cos = (o * ref).sum(-1) / (np.linalg.norm(o, axis=-1) * np.linalg.norm(ref, axis=-1))
            assert cos.min() >= 0.999, (name, a, n, cos.min())
            assert np.abs(o - ref).max() / np.abs(ref).max() <= 3e-2, (name, a, n)
        a += n
