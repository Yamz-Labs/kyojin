"""glue_depth_mix.mix reads fp16 / fp32 block states in place (no fp32 copy per block): equal to the same kernel on fp32 contiguous
copies of the states to fp32 ulp level (the load dtype changes the FMA contraction of the codegen), close to mix_ref, row-strided and non-unit-column-stride states handled. GPU + Triton only (skipped elsewhere)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from kyojin_core.backends.rocm.kernels import glue_depth_mix as M  # noqa: E402


def mix_ref(blocks, cur, query, eps=1e-6):
    """torch reference of the depth mix"""
    rms = lambda x: x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    states = rms(torch.stack(list(blocks) + [cur], 0))
    scores = torch.einsum("qd,std->qts", query, states) / cur.shape[1] ** 0.5
    return torch.einsum("qts,std->qtd", torch.softmax(scores, -1), states)


def _states(T, D, nb, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    bank = torch.randn(nb, T, D + 64, device="cuda", generator=g)                    # row stride D + 64: states read in place from a wider bank
    st = [(bank[i, :, :D] * (1 + i)).half() if i % 2 == 0 else bank[i, :, :D] for i in range(nb)]
    cur = torch.randn(T, D, device="cuda", generator=g)
    return st + [cur], torch.randn(3, D, device="cuda", generator=g) * 0.2


@pytest.mark.parametrize("T,D,nb", [(9, 2304, 1), (300, 2304, 5), (2048, 2304, 9), (77, 512, 0)])
def test_mix_prefill_in_place_matches_copy_path(T, D, nb):
    states, q = _states(T, D, nb, T + nb)
    got = M.mix(states, q)
    want = M.mix([s.float().contiguous() for s in states], q)         # the copies the kernel no longer makes
    torch.testing.assert_close(got, want, rtol=2e-6, atol=2e-6)
    ref = mix_ref([s.float() for s in states[:-1]], states[-1], q)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


def test_in_place_only_for_unit_column_stride():
    T, D = 16, 256
    a = torch.randn(T, D, device="cuda").half()
    assert M._in_place(a, T, D) is a
    b = torch.randn(D, T, device="cuda").t()                                        # column stride != 1 -> fp32 contiguous copy
    c = M._in_place(b, T, D)
    assert c is not b and c.is_contiguous() and c.dtype == torch.float32 and torch.equal(c, b)
    d = torch.randn(T, D, device="cuda").bfloat16()                                  # bf16 -> fp32 copy
    assert M._in_place(d, T, D).dtype == torch.float32
    states = [b, torch.randn(T, D, device="cuda")]
    q = torch.randn(2, D, device="cuda")
    torch.testing.assert_close(M.mix(states, q), mix_ref([b.float()], states[-1], q), rtol=1e-4, atol=1e-4)


def test_token_major_grid_matches_reference_per_query():
    """every (token, query) output of the 1-D token-major grid equals a one-query launch (no program reads another's query / row)"""
    T, D, nb = 129, 2304, 3
    states, q = _states(T, D, nb, 7)
    got = M.mix(states, q)
    for i in range(q.shape[0]):
        assert torch.equal(got[i], M.mix(states, q[i:i + 1])[0])
