"""q8 MLA latent: Triton write + sparse decode / verify vs the fp16 kernels on the dequantised store (CUDA / ROCm only)."""
import math

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _setup(R, P, n, H=16, kp=4, seed=0):
    from kyojin_core.kv import mla_q8 as MQ
    g = torch.Generator(device="cuda").manual_seed(seed)
    cap = n + 64
    st = {}
    MQ.alloc(st, cap, R, P, "cuda")
    rows = (torch.randn(n, R + P, device="cuda", generator=g) * 2).half()
    MQ.write(st, rows, 0)
    st["n"] = n
    return MQ, st, g


@pytest.mark.parametrize("R,P", [(512, 0), (512, 64)])
@pytest.mark.parametrize("T", [1, 3])
def test_sparse_decode_matches_dequantised_fp16(R, P, T):
    from kyojin_core.backends.kpool_triton import mla_sparse_decode
    from kyojin_core.graph.qsa_allow import PoolRows
    n, H, kp, ntop = 4000, 16, 4, 64
    MQ, st, g = _setup(R, P, n)
    deq = MQ.dequant(st["k"][:n], st["ks"][:n], R, P, torch.float16)
    kbuf = torch.zeros(n + 64, R + P, dtype=torch.float16, device="cuda")
    kbuf[:n] = deq
    q = torch.randn(T, H, R + P, device="cuda", generator=g).half()
    top = torch.stack([torch.randperm(n // kp - 2, device="cuda", generator=g)[:ntop] for _ in range(T)]).int()
    valid = torch.ones(T, ntop, dtype=torch.int8, device="cuda")
    pos = torch.arange(n - T, n, device="cuda")
    sc = 1.0 / math.sqrt(R + P)
    if T == 1:
        al = PoolRows(top, valid, pos[:1], kp, True)
        ref = mla_sparse_decode(q, kbuf, al.top_p, al.valid_p, al.pos, al.k, al.select_tail, sc, None, da=R)
        got = mla_sparse_decode(q, st["k"], al.top_p, al.valid_p, al.pos, al.k, al.select_tail, sc, None, da=R, ks=st["ks"])
    else:
        ref = mla_sparse_decode(q, kbuf, top, valid, pos, kp, True, sc, None, da=R)
        got = mla_sparse_decode(q, st["k"], top, valid, pos, kp, True, sc, None, da=R, ks=st["ks"])
    assert (got.float() - ref.float()).abs().max() < 2e-2 * ref.float().abs().max() + 1e-3


@pytest.mark.parametrize("R,P", [(512, 0), (512, 64)])
def test_kernel_write_matches_torch_quant(R, P):
    from kyojin_core.backends.kpool_triton import mla_kv_write_q8
    MQ, st, g = _setup(R, P, 8)
    T = 5
    kva = (torch.randn(T, R + P, device="cuda", generator=g) * 3).half()
    pos = torch.arange(8, 8 + T, device="cuda")
    mla_kv_write_q8(kva, pos, st["k"], st["ks"], R, P, 1e4)
    if P == 0:
        c, s = MQ.quant(kva, R, P)
        assert (st["k"][8:8 + T].int() - c.int()).abs().max() <= 1
        assert torch.allclose(st["ks"][8:8 + T].float(), s.float(), rtol=1e-3)
    else:
        got = MQ.dequant(st["k"][8:8 + T], st["ks"][8:8 + T], R, P, torch.float32)
        assert (got[:, :R] - kva[:, :R].float()).abs().max() < kva[:, :R].float().abs().max() / 120
