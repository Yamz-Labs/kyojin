"""sliding-window attn_gqa over its ring store (attn_kernels._window_keys): prompt chunks, decode and verify rows, the ring's wrap, a rewind and a
start with fewer keys than the window, against the growing-cache reference; a captured step replays to the bits of the eager one."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)
from kyojin_core.backends.attn_kernels import AttnKernels  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.kv.qc_static import QcAttnMixin  # noqa: E402


class Fast(AttnKernels, TorchRef):
    pass


class Mixed(QcAttnMixin, AttnKernels, TorchRef):
    pass


H, KV, HD, WIN = 8, 2, 128, 64
KW = dict(n_head=H, n_kv=KV, head_dim=HD, window=WIN)


@pytest.fixture(autouse=True, params=[128, 32, 512])
def head_width(request, monkeypatch):
    monkeypatch.setitem(globals(), "HD", request.param)
    monkeypatch.setitem(KW, "head_dim", request.param)


def rows(n, seed=3):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(n, w * HD, device="cuda", generator=g).half() for w in (H, KV, KV)]


def step(be, data, a, b, state, kw=KW):
    q, k, v = (x[a:b] for x in data)
    f = (lambda x: x.float()) if type(be) is TorchRef else (lambda x: x)
    return be.attn_gqa(f(q), f(k), f(v), torch.arange(a, b, device="cuda"), None, state=state, **kw).float()


@pytest.mark.parametrize("sizes", [(1, 1, 3, 16, 1, 16, 16, 16, 1), (300, 1, 8, 200, 1), (1080, 1, 2, 16, 1, 900, 5, 1)])
def test_rows_match_the_reference(sizes):
    data, sf, sr, a = rows(sum(sizes)), {}, {}, 0
    for i, T in enumerate(sizes):
        x, y = step(Fast(), data, a, a + T, sf), step(TorchRef(), data, a, a + T, sr)
        assert (x - y).abs().max().item() < 5e-3, (i, T, (x - y).abs().max().item())
        a += T
    assert sf["_ring_win"] == WIN and sf["n"] == a and sf["kk"].shape[1] == sf["_ring"]


def test_rejected_rows_are_overwritten():
    data, other, be = rows(1200), rows(1200, seed=9), Fast()
    sa, sb = {}, {}
    for s in (sa, sb):
        step(be, data, 0, 1085, s)
    step(be, other, 1085, 1101, sa)                                       # 16 drafted rows across the wrap, all rejected
    assert torch.equal(step(be, data, 1085, 1086, sa), step(be, data, 1085, 1086, sb))
    assert torch.equal(step(be, data, 1086, 1094, sa), step(be, data, 1086, 1094, sb))


@pytest.mark.parametrize("T", [1, 8])
def test_a_captured_step_replays_the_eager_bits(T):
    data, be, se, sc, a = rows(1300), Fast(), {}, {}, 1070
    for s in (se, sc):
        step(be, data, 0, a, s)
    q, k, v = (x[a:a + T].clone() for x in data)
    pos = torch.arange(a, a + T, device="cuda")
    be.attn_gqa(q, k, v, pos, None, state=se, **KW)                       # warm: the libraries' handles are not created inside a capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = be.attn_gqa(q, k, v, pos, None, state=sc, **KW)
    for _ in range(6):                                                    # the replays cross the wrap (1088 rows)
        for dst, src in zip((q, k, v, pos), (*(x[a:a + T] for x in data), torch.arange(a, a + T, device="cuda"))):
            dst.copy_(src)
        g.replay()
        assert torch.equal(out.float(), step(be, data, a, a + T, se)), a
        a += T


def test_a_start_past_zero_keeps_the_growing_cache():
    data, be = rows(40), Fast()
    s = {}
    q, k, v = (x[5:6] for x in data)
    be.attn_gqa(q, k, v, torch.arange(5, 6, device="cuda"), None, state=s, **KW)       # a start past 0 keeps the growing cache
    assert "k" in s and "kk" not in s


def test_a_verify_row_has_the_bits_of_the_one_row_step():
    data, be, sa, sb, a = rows(1200), Fast(), {}, {}, 1080
    for s in (sa, sb):
        step(be, data, 0, a, s)
    many = step(be, data, a, a + 16, sa)                                  # across the wrap (1088 rows)
    for t in range(16):
        assert torch.equal(many[t:t + 1], step(be, data, a + t, a + t + 1, sb)), t


def test_fp32_rows_on_an_fp16_ring_have_the_bits_of_fp16_rows():
    data, be, sa, sb, a = rows(200), Fast(), {}, {}, 150                   # prompt rows fp16, then the fp32 rows of a batch round
    for s in (sa, sb):
        step(be, data, 0, a, s)
    wide = [x.float() for x in data]
    for T in (1, 8):
        assert torch.equal(step(be, wide, a, a + T, sa), step(be, data, a, a + T, sb)), T
        a += T
    assert sa["kk"].dtype == torch.float16


def test_an_fp32_stream_keeps_an_fp16_ring():
    """a pass over several sessions carries an fp32 hidden stream: its rings took that dtype, twice the memory of a lone session's"""
    data, be, sf, sh = rows(400), Mixed(), {}, {}
    for a, b in ((0, 300), (300, 301), (301, 309), (309, 400)):
        q, k, v = (x[a:b] for x in data)
        pos = torch.arange(a, b, device="cuda")
        y = be.attn_gqa(q.float(), k.float(), v.float(), pos, None, state=sf, **KW)
        ref = be.attn_gqa(q.float(), k, v, pos, None, state=sh, **KW)
        assert y.dtype == torch.float32 and torch.equal(y, ref)
    assert sf["kk"].dtype == sf["vv"].dtype == torch.float16 and torch.equal(sf["kk"], sh["kk"]) and torch.equal(sf["vv"], sh["vv"])


def test_live_rows_answer_as_the_ring_and_become_one():
    """a session of a pool of several: position-indexed rows by live length, then the ring at its size (512 + 1024 rows), the same answers all along"""
    kw = dict(KW, window=512)
    data, be, live, ring, a, caps_seen = rows(1800), Mixed(), {"_win_rows": True}, {}, 0, set()
    for T in (145, 1, 1, 8, 200, 1, 16, 400, 1, 100, 8, 300, 1, 16, 500):
        x, y = (step(be, data, a, a + T, s, kw) for s in (live, ring))
        assert (x - y).abs().max().item() < 5e-3, (a, T)
        a += T
        assert live["n"] == a
        caps_seen.add((live["kk"].shape[1], bool(live.get("_ring"))))
    assert (256, False) in caps_seen and live["_ring"] == ring["_ring"] == 1536 and len(caps_seen) > 2
    assert not {c for c, r in caps_seen if r} & {c for c, r in caps_seen if not r}      # never one shape for the two stores
    assert ring["n"] == live["n"]


@pytest.mark.parametrize("T", [1, 8])
def test_a_captured_step_over_live_rows_replays(T):
    kw = dict(KW, window=512)
    data, be, se, sc, a = rows(400), Mixed(), {"_win_rows": True}, {"_win_rows": True}, 150
    for s in (se, sc):
        step(be, data, 0, a, s, kw)
    q, k, v = (x[a:a + T].clone() for x in data)
    pos = torch.arange(a, a + T, device="cuda")
    be.attn_gqa(q, k, v, pos, None, state=se, **kw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = be.attn_gqa(q, k, v, pos, None, state=sc, **kw)
    for _ in range(6):
        for dst, src in zip((q, k, v, pos), (*(x[a:a + T] for x in data), torch.arange(a, a + T, device="cuda"))):
            dst.copy_(src)
        g.replay()
        assert (out.float() - step(be, data, a, a + T, se, kw)).abs().max().item() < 5e-3, a
        a += T


def test_a_planned_request_allocates_once():
    data, be = rows(300), Mixed()
    from kyojin_core.kv import window_rows as WR
    for need, rows_held, ring in ((400, 512, 0), (600, 1536, 1536)):
        st = {"_win_rows": True}
        WR.plan({"l": st}, need)
        step(be, data, 0, 200, st, dict(KW, window=512))
        buf = st["kk"].data_ptr()
        step(be, data, 200, 300, st, dict(KW, window=512))
        assert st["kk"].shape[1] == rows_held and st.get("_ring", 0) == ring and st["kk"].data_ptr() == buf


@pytest.mark.parametrize("win", [64, 700])
def test_long_prompt_chunks_match_the_reference(win):
    data, sf, sr, a, kw = rows(6200), {}, {}, 0, dict(KW, window=win)     # chunks from which the vendor prefill kernel is asked, unaligned starts, the ring's wrap
    for T in (1500, 2048, 1, 1100, 1031, 16, 504):
        pos = torch.arange(a, a + T, device="cuda")
        x = Fast().attn_gqa(*(d[a:a + T] for d in data), pos, None, state=sf, **kw).float()
        y = TorchRef().attn_gqa(*(d[a:a + T].float() for d in data), pos, None, state=sr, **kw)
        assert (x - y).abs().max().item() < 5e-3, (a, T, (x - y).abs().max().item())
        a += T


def test_a_draft_tree_reads_live_rows_as_the_ring():
    from kyojin_core.graph.tree_rows import TreeRows
    kw, a, out = dict(KW, window=512), 150, []
    data, be = rows(200), Mixed()
    depth = torch.tensor([0, 1, 1, 2], device="cuda")                      # row 0, its two children, a child of row 1
    anc = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]], dtype=torch.bool, device="cuda")
    for s in ({"_win_rows": True}, {}):
        step(be, data, 0, a, s, kw)
        pos = torch.arange(a, a + 4, device="cuda")
        out.append(be.attn_gqa(*(x[a:a + 4] for x in data), pos, TreeRows(pos, depth, anc), state=s, **kw).float())
    assert (out[0] - out[1]).abs().max().item() < 5e-3
