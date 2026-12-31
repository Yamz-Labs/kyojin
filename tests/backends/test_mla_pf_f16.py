"""mla_absorb.einsum_abs: the many-row absorbed MLA prefill einsums of attn_kernels.attn_mla on the fp16 absorb copy."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import mla_absorb as MA  # noqa: E402

H, R, NOPE, T = 4, 32, 16, 24


def _data():
    g = torch.Generator().manual_seed(3)
    k_b = (torch.randn(H, R, NOPE, generator=g) * 0.2).half()               # fp16 absorb copy (fp32 source)
    q = torch.randn(T, H, NOPE, generator=g)
    return k_b, q


def test_on_matches_the_decode_bmm_numerics():
    k_b, q = _data()
    got = MA.einsum_abs("hrk,thk->thr", k_b, q)
    assert got.dtype == torch.float32
    assert torch.equal(got, torch.einsum("hrk,thk->thr", k_b, q.half()).float())
    kb_t = k_b.transpose(1, 2)                                              # the entry's kb_t: what the verify rows read through bmm_abs
    dec = MA.bmm_abs(q.transpose(0, 1).contiguous(), kb_t).transpose(0, 1)
    assert torch.allclose(got, dec, rtol=2e-3, atol=2e-3)
    ref = torch.einsum("hrk,thk->thr", k_b.float(), q)
    assert (got - ref).abs().max() / ref.abs().max() < 1e-2
    v_b = k_b.transpose(1, 2).contiguous()                                  # [H, nope, R] stand-in for the output einsum's layout
    o = torch.randn(T, H, R)
    assert torch.equal(MA.einsum_abs("hdr,thr->thd", v_b, o), torch.einsum("hdr,thr->thd", v_b, o.half()).float())


def test_exact_paths_stay_exact():
    k_b, q = _data()
    k32 = k_b.float()                                                         # same dtype: untouched
    assert torch.equal(MA.einsum_abs("hrk,thk->thr", k32, q), torch.einsum("hrk,thk->thr", k32, q))
    qb = q.to(torch.bfloat16)                                                 # other activations: the weight follows them
    assert torch.equal(MA.einsum_abs("hrk,thk->thr", k_b, qb), torch.einsum("hrk,thk->thr", k_b.to(torch.bfloat16), qb))
