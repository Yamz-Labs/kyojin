"""attn_gqa over pool top-K allows: one row, several rows and a per-row list take one path, bit-equal to the kernel on a hand-filled KV."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm GPU")

NH, NKV, P0, KP = 8, 2, 256, 8


@pytest.mark.parametrize("HD", [32, 64, 512])
@pytest.mark.parametrize("T,as_list", [(1, False), (4, False), (4, True)])
def test_pool_sparse_route(T, as_list, HD):
    from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402
    from kyojin_core.backends import kpool_triton as kp
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef

    class Be(AttnKernels, TorchRef):
        pass

    torch.manual_seed(0)
    dev = "cuda"
    q = torch.randn(T, NH * HD, device=dev, dtype=torch.bfloat16)
    k, v = (torch.randn(T, NKV * HD, device=dev, dtype=torch.bfloat16) for _ in range(2))
    pos = torch.arange(P0, P0 + T, device=dev)
    top = torch.tensor([[1, 7, 3]], device=dev).repeat(T, 1)
    valid = torch.tensor([[True, True, False]], device=dev).repeat(T, 1)
    kk, vv = (torch.randn(NKV, 512, HD, device=dev).half() for _ in range(2))
    st = {"kk": kk.clone(), "vv": vv.clone(), "n": P0}
    rows = [PoolRows(top[t:t + 1], valid[t:t + 1], pos[t:t + 1], KP, True) for t in range(T)]
    allow = rows if as_list else PoolRows(top, valid, pos, KP, True)

    out = Be().attn_gqa(q, k, v, pos, allow, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st)

    for buf, new in ((kk, k), (vv, v)):
        buf[:, P0:P0 + T] = new.reshape(T, NKV, HD).transpose(0, 1).half()
    ref = kp.gqa_sparse_decode(q.reshape(T, NH, HD), kk, vv, top, valid, pos, KP, True, HD ** -0.5)
    assert torch.equal(st["kk"], kk) and torch.equal(st["vv"], vv) and st["n"] == P0 + T
    assert out.dtype == q.dtype and torch.equal(out, ref.reshape(T, NH * HD).to(q.dtype))


def _capture_steps(step, load, n):
    """step() eagerly (it makes the address tables), then captured once and replayed: yields after each"""
    g = torch.cuda.CUDAGraph()
    for t in range(n):
        load(t)
        if t < 2:
            y = step()
        elif t == 2:
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                y = step()
            g.replay()
        else:
            g.replay()
        yield t, y


@pytest.mark.parametrize("HD,caps_", [(64, (512, 1024, 512, 768, 2048)), (256, (512, 512))])
def test_n_sessions_over_their_blocks_answer_as_one_by_one(HD, caps_, monkeypatch):
    """attn_gqa_batch over PoolRows: the launches of one row for every session, eager and captured, the loop's bits and stores"""
    from kyojin_core.backends import kpool_triton as kp
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.qsa_allow import PoolRows
    from kyojin_core.kv.qc_static import QcAttnMixin

    class Be(QcAttnMixin, AttnKernels, TorchRef):
        pass

    torch.manual_seed(1)
    be, N, dev, kw = Be(), len(caps_), "cuda", dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    one, many, far = [], [], []
    for i, cap in enumerate(caps_):
        far.append(torch.empty(3 << 30, dtype=torch.uint8, device=dev) if i < 1 else None)              # stores more than 2 GiB apart
        kk, vv = (torch.randn(NKV, cap, HD, device=dev).half() for _ in range(2))
        for l in (one, many):
            l.append({"kk": kk.clone(), "vv": vv.clone(), "n": 200 + 17 * i})
    q = torch.empty(N, NH * HD, device=dev)
    k, v = (torch.empty(N, NKV * HD, device=dev) for _ in range(2))
    pos, top, valid = torch.empty(N, dtype=torch.long, device=dev), torch.empty(N, 20, dtype=torch.long, device=dev), torch.empty(N, 20, dtype=torch.bool, device=dev)
    allow = [PoolRows(top[i:i + 1], valid[i:i + 1], pos[i:i + 1], KP, True) for i in range(N)]
    launches, real = [], kp.gqa_sparse_decode
    monkeypatch.setattr(kp, "gqa_sparse_decode", lambda *a, **b: launches.append(a[0].shape[0]) or real(*a, **b))

    def load(t):
        for b in (q, k, v):
            b.normal_()
        pos.copy_(torch.tensor([200 + 17 * i + t for i in range(N)]))
        top.copy_(torch.stack([torch.randperm(24)[:20] for _ in range(N)]))
        valid.copy_(torch.rand(N, 20) < 0.8)
    for t, y in _capture_steps(lambda: be.attn_gqa_batch(q, k, v, pos, allow, states=many, rows=1, **kw), load, 11):
        ref = torch.cat([be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], allow[i], state=one[i], **kw) for i in range(N)])
        assert y is not None and y.dtype == ref.dtype and torch.equal(y, ref), t
        for a, b in zip(one, many):
            assert torch.equal(a["kk"], b["kk"]) and torch.equal(a["vv"], b["vv"])
    assert launches.count(N) == 3                                   # two eager steps and the capture


def test_n_sessions_over_their_blocks_never_wait_for_the_card(monkeypatch):
    """a step of N sessions reads no value back to the host; a store with no room for its row still leaves to the per-session loop, untouched"""
    from kyojin_core.backends import torch_static_store as TS
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.graph.qsa_allow import PoolRows
    from kyojin_core.kv.qc_static import QcAttnMixin

    class Be(QcAttnMixin, AttnKernels, TorchRef):
        pass

    be, N, HD, dev = Be(), 3, 64, "cuda"
    states = [{"kk": torch.zeros(NKV, 256, HD, device=dev).half(), "vv": torch.zeros(NKV, 256, HD, device=dev).half(), "n": 200 + i} for i in range(N)]
    q, k, v = torch.randn(N, NH * HD, device=dev), torch.randn(N, NKV * HD, device=dev), torch.randn(N, NKV * HD, device=dev)
    pos = torch.arange(200, 200 + N, device=dev)
    allow = [PoolRows(torch.arange(20, device=dev)[None], torch.ones(1, 20, dtype=torch.bool, device=dev), pos[i:i + 1], KP, True) for i in range(N)]
    step = lambda: TS._pooled_sessions(be, q, k, v, pos, allow, states, NH, NKV, HD)
    assert step() is not None                                                     # the address table of these stores is made once
    for s in states:
        s["n"] -= 1
    reads = []
    for name in ("tolist", "item", "cpu", "numpy", "__bool__", "__int__", "__index__", "__float__"):
        real = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, lambda t, *a, _r=real, _n=name, **b: (reads.append(_n) if t.is_cuda else None, _r(t, *a, **b))[1])
    assert step() is not None and reads == []
    states[1]["n"] = 256
    assert step() is None and [s["n"] for s in states] == [201, 256, 203]


def test_n_sessions_fold_their_block_keys_in_one_launch(monkeypatch):
    """fold_sessions: every session's ring and blocks as qsa_update_step a session at a time, at every phase of the block, eager and captured"""
    from kyojin_core.backends import kpool_triton as kp
    from kyojin_core.backends.torch_block_ops import TorchBlockOps
    from kyojin_core.backends.torch_ref import TorchRef
    N, HD, R, kw = 5, 128, 4, dict(r=4, hd=128, rope_dim=64, rope_base=10000.0, eps=1e-6)
    torch.manual_seed(2)
    ops, dev = TorchRef().qsa_ops(torch.empty(1, device="cuda")), "cuda"
    assert isinstance(ops, TorchBlockOps)
    one = [{"tail_k": torch.randn(R, HD, device=dev), "blk_k": torch.zeros(64 + 32 * i, HD, device=dev)} for i in range(N)]
    many = [{n: t.clone() for n, t in s.items()} for s in one]
    k_raw, k_norm, pos = torch.empty(N, HD, device=dev), torch.randn(HD, device=dev), torch.empty(N, dtype=torch.long, device=dev)
    launches, real = [], kp.qsa_update_step
    monkeypatch.setattr(kp, "qsa_update_step", lambda *a, **b: launches.append(a[0].shape[0]) or real(*a, **b))

    def load(t):
        k_raw.normal_()
        pos.copy_(torch.tensor([40 + 5 * i + t for i in range(N)]))
    for t, _ in _capture_steps(lambda: ops.fold_sessions(None, many, k_raw, k_norm, pos, **kw), load, 12):
        for i, s in enumerate(one):
            real(k_raw[i:i + 1], k_norm, s["tail_k"], s["blk_k"], pos[i:i + 1], R, 64, 10000.0, 1e-6)
        assert all(torch.equal(a[n], b[n]) for a, b in zip(one, many) for n in a), t
    assert launches == [N] * 3
