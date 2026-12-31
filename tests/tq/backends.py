"""Backends under the TurboQuant parity suite. Plug a new one with ONE line (see the bottom):

    register("cuda", lambda: Adapter(get_backend("cuda"), to_dev=lambda a: torch.from_numpy(a).cuda(), to_np=lambda t: t.float().cpu().numpy() ...))

to_dev(np.ndarray) -> device array (uint32 / float16 / float32 dtypes kept); to_np(device array) -> np.ndarray (fp16 stays fp16 so dequant is compared bit-exact).
Select with KYOJIN_TQ_PARITY=numpy,mlx,cuda (default: numpy,mlx; a backend that cannot load is skipped, not failed)."""
from __future__ import annotations

import os
import numpy as np

REGISTRY = {}


class Adapter:
    def __init__(self, backend, to_dev=lambda a: a, to_np=lambda a: np.asarray(a), name=None):
        self.b, self.to_dev, self.to_np, self.name = backend, to_dev, to_np, name or getattr(backend, "name", "?")

    def write(self, y, bits):
        w, s = self.b.kv_tq_write(self.to_dev(y), bits=bits)
        return self.to_np(w), self.to_np(s)

    def dequant(self, words, scale, bits, d):
        return self.to_np(self.b.kv_tq_read(self.to_dev(words), self.to_dev(scale), bits=bits, dim=d))

    def attn(self, q, kpool, vpool, sink, ring, **kw):
        dev = lambda t: None if t is None else tuple(self.to_dev(x) for x in t)
        return self.to_np(self.b.attn_tq_decode(self.to_dev(q), dev(kpool), dev(vpool), dev(sink), dev(ring), **kw))


class NumpyRef(Adapter):
    """The reference itself: the suite's self-test (must pass everywhere, no device)."""
    def __init__(self):
        from kyojin_core.kv import tq_format as f
        self.name = "numpy"
        self.write = lambda y, bits: f.tq_write(y, bits)
        self.dequant = lambda w, s, bits, d: f.tq_dequant(w, s, bits, d)
        self.attn = lambda q, kp, vp, sk, rg, **kw: f.attn_tq_decode_ref(q, kp, vp, sk, rg, nsplit=3, **kw)


def register(name, factory):
    REGISTRY[name] = factory


def _mlx():
    import pytest
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    from kyojin_core.backend import get_backend
    try:
        be = get_backend("mlx")
        be.kv_tq_write(mx.zeros((1, 64), mx.float32), bits=4)        # probe: the kernel tree on KYOJIN_MLX_PATH must provide the TQ ops
    except Exception as e:     # a kyojin_mlx tree that does not load here is a skip, not a failure
        pytest.skip(f"mlx backend not usable: {type(e).__name__}: {e}")
    return Adapter(be, to_dev=mx.array, to_np=lambda a: np.array(a), name="mlx")


# ---- one line per backend ----
register("numpy", NumpyRef)
register("mlx", _mlx)


def _hip():
    import pytest
    torch = pytest.importorskip("torch")
    import numpy as np
    from kyojin_core.backend import get_backend
    dev = "cuda" if torch.cuda.is_available() else "cpu"          # cpu = the torch fallback path (no Triton kernel)
    def to_dev(a):
        a = np.ascontiguousarray(a)
        t = torch.from_numpy(a.view(np.int32)).view(torch.uint32) if a.dtype == np.uint32 else torch.from_numpy(a)
        return t.to(dev)
    def to_np(t):
        t = t.cpu()
        return t.view(torch.int32).numpy().view(np.uint32) if t.dtype == torch.uint32 else t.numpy()
    return Adapter(get_backend("rocm"), to_dev=to_dev, to_np=to_np, name="hip")


register("hip", _hip)


def _cuda():
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    import numpy as np
    from kyojin_core.backend import get_backend
    def to_dev(a):
        a = np.ascontiguousarray(a)
        t = torch.from_numpy(a.view(np.int32)).view(torch.uint32) if a.dtype == np.uint32 else torch.from_numpy(a)
        return t.cuda()
    def to_np(t):
        t = t.cpu()
        return t.view(torch.int32).numpy().view(np.uint32) if t.dtype == torch.uint32 else t.numpy()
    return Adapter(get_backend("cuda"), to_dev=to_dev, to_np=to_np, name="cuda")


register("cuda", _cuda)


def selected():
    return [n for n in os.environ.get("KYOJIN_TQ_PARITY", "numpy,mlx").split(",") if n]
