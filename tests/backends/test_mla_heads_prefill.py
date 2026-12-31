"""graph/mla_forward.heads_prefill on a real GPU (Triton: CUDA / ROCm): prompt rows whose keys span several decompressed blocks, with and without
sinks, against the fp64 softmax over all keys; one block and several blocks agree."""
import math

import pytest

torch = pytest.importorskip("torch")


def _gpu_triton():
    try:
        import triton  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def _ref(s, sinks):
    q, lat, kpe, kb, vb = (x.double() for x in (s.q, s.lat, s.kpe, s.k_b, s.v_b))
    nope = kb.shape[2]
    sc = (torch.einsum("thd,hnd->htn", q[..., :nope], lat @ kb) + torch.einsum("thd,nd->htn", q[..., nope:], kpe)) * s.scale
    T, S = q.shape[0], lat.shape[0]
    j, t = torch.arange(S, device=q.device), torch.arange(T, device=q.device)
    sc = sc.masked_fill((j[None] > S - T + t[:, None])[None], float("-inf"))
    if sinks is not None:
        sc = torch.cat([sc, sinks.double()[:, None, None].expand(-1, T, 1)], -1)
    p = torch.softmax(sc, -1)[..., :S]
    return torch.einsum("htn,hnd->thd", p, lat @ vb.transpose(1, 2)).reshape(T, -1)


@pytest.mark.skipif(not _gpu_triton(), reason="needs a GPU with Triton")
@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("n0", [0, 700])
def test_blocks_match_reference(n0, sink):
    from kyojin_core.graph import mla_forward as F
    from tests.tools.fixtures.mla_step import static_step
    H, R, P, nope, vd, T = 8, 128, 64, 192, 64, 100
    g = torch.Generator().manual_seed(5)

    def rnd(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g) * scale).half().cuda()

    q, ck = rnd(T, H, nope + P, scale=0.7), rnd(n0 + T, R + P, scale=0.7)
    kb, vb = rnd(H, R, nope, scale=R ** -0.5), rnd(H, vd, R, scale=R ** -0.5)
    sinks = torch.randn(H, generator=g).cuda() if sink else None
    o, s = static_step(q, ck, kb, vb, n0, R, P)
    assert o.heads_ok(s) and math.isclose(s.scale, (nope + P) ** -0.5)
    want, outs = _ref(s, sinks), []
    for block in (8192, 256):
        o.heads_block = block
        outs.append(F.heads_prefill(o, s, sinks))
        err = float((outs[-1].double() - want).abs().max() / want.abs().max())
        assert outs[-1].dtype == q.dtype and err < 4e-3, (block, err)
