"""k-pool indexer decode over N sessions: kpool_indexer_batch (graph/batch.run_batch hook: N sessions' decode rows at once) == the per-session loop of kpool_indexer (selection, pooled
keys / staging buffers), mixed lengths, graph-capturable; None outside its scope. GPU only."""
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")

D, QL, H, d, K = 1024, 512, 16, 128, 4


def _be():
    """the backend the server builds on this device, not a class of the test's own: a hook the served class does not pass on must fail here"""
    from kyojin_core.backends.registry import backend_class
    return backend_class("rocm" if torch.version.hip else "cuda")("cuda")


def _w(seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s, sc=1.0, dt=torch.bfloat16: (torch.randn(*s, generator=g, device="cuda") * sc).to(dt)
    IDX = dict(n_head=H, head_dim=d, top_k=256, kpool=K, select_tail=True, rope_dim=64, rope_base=1e4, eps=1e-5)
    IW = dict(attn_k=r(d, D, sc=D ** -0.5), attn_q_b=r(H * d, QL, sc=QL ** -0.5), k_norm=torch.ones(d, device="cuda"), proj=r(H, D, sc=D ** -0.5),
              ape=r(K, d, sc=0.1, dt=torch.float32), gate=r(d, d, sc=0.1), norm=torch.ones(d, device="cuda"), value=r(d, d, sc=d ** -0.5))
    return IDX, IW


def _sessions(be, IDX, IW, lens):
    sts = []
    for i, n in enumerate(lens):
        g = torch.Generator(device="cuda").manual_seed(50 + i)
        st = {"max_ctx": 8192}
        be._cur_pos = torch.tensor([0], device="cuda")
        be.kpool_indexer(torch.randn(1, D, generator=g, device="cuda").bfloat16(), torch.randn(1, QL, generator=g, device="cuda").bfloat16(),
                         **IDX, **IW, state=st)
        st["pk"].copy_(torch.randn(st["pk"].shape, generator=g, device="cuda"))
        st["n"] = n
        sts.append(st)
    return sts


def _clone(st):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}


def _sel(a):
    return set(a.top_p.reshape(-1)[a.valid_p.reshape(-1)].tolist())


def test_batch_matches_loop():
    be = _be()
    IDX, IW = _w()
    lens = [100, 2001, 5000, 777]
    A = _sessions(be, IDX, IW, lens)
    B = [_clone(s) for s in A]
    N = len(lens)
    g = torch.Generator(device="cuda").manual_seed(7)
    pos = torch.tensor(lens, device="cuda")
    for step in range(6):                                             # crosses pooled-block boundaries (kpool 4)
        cur = torch.randn(N, D, generator=g, device="cuda").bfloat16()
        qa = torch.randn(N, QL, generator=g, device="cuda").bfloat16()
        be._batch_pos = pos
        ab = be.kpool_indexer_batch(cur, qa, states=A, rows=1, **IDX, **IW)
        be._batch_pos = None
        assert ab is not None and len(ab) == N
        for i in range(N):
            be._cur_pos = pos[i:i + 1]
            al = be.kpool_indexer(cur[i:i + 1], qa[i:i + 1], **IDX, **IW, state=B[i])
            sb, sl = _sel(ab[i]), _sel(al)
            assert len(sb) == len(sl) and len(sb & sl) >= 0.99 * len(sl), (step, i)
            assert torch.equal(ab[i].pos, al.pos)
        pos = pos + 1
    for a, b in zip(A, B):
        assert a["n"] == b["n"]
        for key in ("pk", "ik_buf", "gt_buf"):
            # the N-row and the 1-row dense products take different cuBLAS kernels on sm_80+, so a few bf16 outputs differ by one ulp (<= 2^-7 at |x| in [1, 2))
            # and pooling carries that to ~1.8e-2 absolute on O(1) values (measured on an RTX 3090); a wrong block / position is O(1)
            assert torch.allclose(a[key], b[key], rtol=1e-2, atol=3e-2), key


def test_batch_captures_and_replays():
    be = _be()
    IDX, IW = _w(2)
    A = _sessions(be, IDX, IW, [300, 4000, 1201])
    g = torch.Generator(device="cuda").manual_seed(8)
    cur = torch.randn(3, D, generator=g, device="cuda").bfloat16()
    qa = torch.randn(3, QL, generator=g, device="cuda").bfloat16()
    pos = torch.tensor([300, 4000, 1201], device="cuda")
    be._batch_pos = pos
    eager = [_sel(a) for a in be.kpool_indexer_batch(cur, qa, states=A, rows=1, **IDX, **IW)]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        with torch.cuda.graph(gr, stream=s):
            out = be.kpool_indexer_batch(cur, qa, states=A, rows=1, **IDX, **IW)
    torch.cuda.current_stream().wait_stream(s)
    be._batch_pos = None
    assert out is not None
    gr.replay()
    torch.cuda.synchronize()
    assert [_sel(a) for a in out] == eager


@pytest.mark.parametrize("M", [2, 4, 8])
def test_verify_rows_match_loop(M):
    """M verify rows a session: selection, pooled keys, staging buffers and the rewind records of the joined step = the per-session loop"""
    be = _be()
    IDX, IW = _w(4)
    lens = [101, 2002, 5003]                                          # every phase of the pooled block
    A = _sessions(be, IDX, IW, lens)
    for st in A:
        for key in ("_grec", "_irec"):
            st[key] = torch.zeros((8, K, d), device="cuda")
    B = [_clone(s) for s in A]
    N = len(lens)
    g = torch.Generator(device="cuda").manual_seed(9)
    base = list(lens)
    for step in range(3):
        cur = torch.randn(N * M, D, generator=g, device="cuda").bfloat16()
        qa = torch.randn(N * M, QL, generator=g, device="cuda").bfloat16()
        pos = torch.tensor([n + j for n in base for j in range(M)], device="cuda")
        be._batch_pos = pos
        ab = be.kpool_indexer_batch(cur, qa, states=A, rows=M, **IDX, **IW)
        be._batch_pos = None
        assert ab is not None and len(ab) == N
        for i in range(N):
            part = slice(i * M, (i + 1) * M)
            be._cur_pos = pos[part]
            al = be.kpool_indexer(cur[part], qa[part], **IDX, **IW, state=B[i])
            assert torch.equal(ab[i].pos, al.pos)
            for t in range(M):
                sb = set(ab[i].top_p[t][ab[i].valid_p[t]].tolist())
                sl = set(al.top_p[t][al.valid_p[t]].tolist())
                assert len(sb) == len(sl) and len(sb & sl) >= 0.99 * len(sl), (step, i, t)
        base = [n + M for n in base]
    for a, b in zip(A, B):
        assert a["n"] == b["n"]
        for key in ("pk", "ik_buf", "gt_buf", "_grec", "_irec"):
            assert torch.allclose(a[key], b[key], rtol=1e-2, atol=3e-2), key


@pytest.mark.parametrize("T, pos0", [(2, 3), (4, 0), (8, 6)])
def test_update_rows_is_the_row_loop(T, pos0):
    """one launch over T rows = T one-row launches, bit for bit: a block closed inside the rows, the staging snapshots between them"""
    from kyojin_core.backends import kpool_triton as KT
    g = torch.Generator(device="cuda").manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g, device="cuda")
    val, gt, ape, norm = r(T, d), r(T, d), r(K, d), r(d).abs()
    ik, gk, pk = r(K, d), r(K, d), r(16, d)
    pos = torch.arange(pos0, pos0 + T, device="cuda")
    one = dict(ik=ik.clone(), gk=gk.clone(), pk=pk.clone(), vr=torch.zeros(8, K, d, device="cuda"), gr=torch.zeros(8, K, d, device="cuda"))
    many = {k: v.clone() for k, v in one.items()}
    for t in range(T):
        KT.kpool_rms_rope_update_step(val[t:t + 1], gt[t:t + 1], ape, norm, one["ik"], one["gk"], one["pk"], pos[t:t + 1], K, 64, 1e4, 1e-5)
        if t < T - 1:
            one["vr"][t], one["gr"][t] = one["ik"], one["gk"]
    KT.kpool_rms_rope_update_rows(val, gt, ape, norm, many["ik"], many["gk"], many["pk"], pos, K, 64, 1e4, 1e-5, val_rec=many["vr"], gt_rec=many["gr"])
    for key in one:
        assert torch.equal(one[key], many[key]), key


def test_batch_declines_outside_scope():
    be = _be()
    IDX, IW = _w(3)
    A = _sessions(be, IDX, IW, [100, 200])
    cur, qa = torch.randn(2, D, device="cuda").bfloat16(), torch.randn(2, QL, device="cuda").bfloat16()
    be._batch_pos = torch.tensor([100, 200], device="cuda")
    assert be.kpool_indexer_batch(cur, qa, states=A, rows=2, **IDX, **IW) is None                       # 2 rows each, 2 rows given
    assert be.kpool_indexer_batch(cur, qa, states=[A[0], {"max_ctx": 8192}], rows=1, **IDX, **IW) is None   # fresh session
    assert be.kpool_indexer_batch(cur, qa, states=A, rows=1, **IDX, **dict(IW, value=None)) is None      # the layer-norm indexer variant
    be._batch_pos = None
    assert be.kpool_indexer_batch(cur, qa, states=A, rows=1, **IDX, **IW) is None                        # no device positions
