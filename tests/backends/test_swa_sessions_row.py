"""attn_swa_pool_batch of the device backends (graph/swa_ring.attn_sessions): one decode row of N sessions in the launches of one answers as one
attn_swa_pool call per session and leaves the same rings, staging rows and pools: unequal lengths, pool entries closing, one leaving, one joining."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)

import kyojin_core.backends.attn_kernels as AK  # noqa: E402

H, HD, D = 16, 128, 256


def _backend():
    from kyojin_core.backends.torch_ref import TorchRef

    class Fast(AK.AttnKernels, TorchRef):
        pass
    return Fast()


def _case(ratio, window, seed=2):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, sc=1.0: torch.randn(*s, generator=g, device="cuda") * sc                                      # noqa: E731
    # coarse weights and rows: the compressor's product is exact at any row count, so the two forms compare bit by bit
    grid = lambda *s, q=8: ((r(*s) * 2).round().clamp(-4, 4) / q).half()                                         # noqa: E731
    kw = dict(n_head=H, head_dim=HD, rope_dim=64, window=window, ratio=ratio, eps=1e-6, base=1e4, yarn=None, ckv=grid(HD, D), cgate=grid(HD, D),
              cape=r(max(ratio, 1), HD, sc=0.1), cnorm=(1 + 0.1 * r(HD)).half(), sinks=r(H))
    return kw, lambda n: (r(n, H * HD, sc=0.5).half(), r(n, HD).half(), grid(n, D))


def _pair(be, kw, rows, n):
    a, b, x = {}, {}, rows(n)
    for st in (a, b):
        be.attn_swa_pool(*x, torch.arange(n, device="cuda"), state=st, **kw)
    return [n, a, b]


def _place(states, span):
    """the buffers of the states at even distances in one block of `span` bytes: where the allocator puts them depends on the tests before"""
    torch.cuda.empty_cache()
    block, step = torch.empty(span, dtype=torch.uint8, device="cuda"), span // len(states) // 256 * 256
    for i, st in enumerate(states):
        at = i * step
        for name in [k for k, v in st.items() if torch.is_tensor(v) and v.is_cuda]:
            t, size = st[name], st[name].numel() * st[name].element_size()
            assert at + size <= (i + 1) * step
            st[name] = block[at:at + size].view(t.dtype).view(t.shape).copy_(t)
            at += -(-size // 256) * 256


@pytest.mark.parametrize("apart", [False, True], ids=["near", "past_2gib"])
@pytest.mark.parametrize("ratio,window", [(0, 32), (16, 32), (128, 128)])
def test_n_sessions_answer_as_one_by_one(ratio, window, apart):
    be, (kw, rows) = _backend(), _case(ratio, window)
    S = [_pair(be, kw, rows, n) for n in (5, 300, 1277, 40)]
    _place([s[2] for s in S], 3 << 30 if apart else 64 << 20)
    for t in range(40):
        if t == 13:
            S.pop(1)                                                                                             # one leaves
        if t == 21:
            S.append(_pair(be, kw, rows, 90))                                                                    # one joins
        N = len(S)
        x, pos = rows(N), torch.tensor([s[0] for s in S], device="cuda")
        got = be.attn_swa_pool_batch(*x, pos, states=[s[2] for s in S], rows=1, **kw)
        assert got is not None
        rings = [s[2]["ring_buf"].data_ptr() for s in S]
        assert t or (max(rings) - min(rings) > 1 << 31) == apart                                                  # both address modes of the AMD build run
        want = torch.cat([be.attn_swa_pool(*(v[i:i + 1] for v in x), pos[i:i + 1], state=s[1], **kw) for i, s in enumerate(S)])
        assert got.dtype == want.dtype and torch.equal(got, want), t
        for i, s in enumerate(S):
            s[0] += 1
            assert s[1]["n"] == s[2]["n"] == s[0] and s[1]["np"] == s[2]["np"]
            for name in ("ring_buf", "kvc_buf", "sc_buf") if ratio else ("ring_buf",):
                assert torch.equal(s[1][name], s[2][name]), (t, i, name)
            assert torch.equal(s[1]["pool"][:s[1]["np"]], s[2]["pool"][:s[2]["np"]]), (t, i)


def test_what_the_loop_keeps():
    be, (kw, rows) = _backend(), _case(16, 32)
    S = [_pair(be, kw, rows, n) for n in (20, 30)]
    pos = torch.tensor([20, 21, 30, 31], device="cuda")
    assert be.attn_swa_pool_batch(*rows(4), pos, states=[s[2] for s in S], rows=2, **kw) is None                 # verify rows
    assert be.attn_swa_pool_batch(*rows(2), pos[::2], states=[S[0][2], {}], rows=1, **kw) is None                # a session without a store
    assert be.attn_swa_pool_batch(*rows(1), pos[:1], states=[S[0][2]], rows=1, **kw) is None


@pytest.mark.parametrize("ratio,window", [(0, 32), (16, 32), (128, 128)])
def test_a_captured_step_replays_as_the_loop(ratio, window):
    be, (kw, rows) = _backend(), _case(ratio, window)
    S = [_pair(be, kw, rows, n) for n in (5, 300, 40)]
    x, pos, g = rows(3), torch.zeros(3, dtype=torch.long, device="cuda"), torch.cuda.CUDAGraph()
    step = lambda: be.attn_swa_pool_batch(*x, pos, states=[s[2] for s in S], rows=1, **kw)                       # noqa: E731
    for t in range(20):
        for buf, new in zip((*x, pos), (*rows(3), torch.tensor([s[0] for s in S], device="cuda"))):
            buf.copy_(new)
        if t == 0:
            got = step()                                                                                         # makes the address table
        else:
            if t == 1:
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    out = step()
                assert out is not None
            g.replay()
            got = out
        want = torch.cat([be.attn_swa_pool(*(v[i:i + 1] for v in x), pos[i:i + 1], state=s[1], **kw) for i, s in enumerate(S)])
        assert torch.equal(got, want), t
        for s in S:
            s[0] += 1
            assert torch.equal(s[1]["ring_buf"], s[2]["ring_buf"]) and torch.equal(s[1]["pool"][:s[1]["np"]], s[2]["pool"][:s[1]["np"]]), t
