# SPDX-License-Identifier: MIT
"""torch_static_store.sessions_row: one decode row of N sessions in one launch answers as the per-session calls and leaves the same stores"""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)

NH, NKV, HD = 32, 2, 128


def _backend():
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.kv.qc_static import QcAttnMixin

    class Mixed(QcAttnMixin, AttnKernels, TorchRef):
        pass
    return Mixed()


@pytest.mark.parametrize("window,lens", [(0, (5, 300, 1100, 40)), (512, (5, 300, 40, 500)), (512, (5, 1535, 700, 2000, 300)), (512, (1530, 1600))])
def test_n_sessions_answer_as_one_by_one(window, lens):
    torch.manual_seed(0)
    be, N, kw = _backend(), len(lens), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=window)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{"_win_rows": True} for _ in lens], [{"_win_rows": True} for _ in lens]
    far = []
    for a, b, n in zip(one, many, lens):
        far.append(torch.empty(3 << 30, dtype=torch.uint8, device="cuda") if len(far) < 2 else None)      # the stores lie more than 2 GiB apart
        rows = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            for i in range(0, n, 400):
                j = min(n, i + 400)
                be.attn_gqa(*(r[i:j] for r in rows), torch.arange(i, j, device="cuda"), None, state=s, **kw)
    if window and len(lens) == 4:
        many[1].pop("_ring_win", None)                      # a session a batched prompt read opened: no mark on its live store
    fused = 0
    for t in range(20):
        q, k, v, pos = x(N, NH), x(N, NKV), x(N, NKV), torch.tensor([n + t for n in lens], device="cuda")
        y = be.attn_gqa_batch(q, k, v, pos, [None] * N if t % 2 else None, states=many, rows=1, **kw)      # a list: an indexer that keeps every key
        if y is None:                                       # a store to grow: the loop's call
            y = torch.cat([be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], None, state=many[i], **kw) for i in range(N)])
        else:
            fused += 1
        ref = torch.cat([be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], None, state=one[i], **kw) for i in range(N)])
        assert y.dtype == ref.dtype and y.shape == ref.shape
        if any(s.get("_ring") for s in many):
            assert (y - ref).abs().max().item() < 5e-3, t
        else:
            assert torch.equal(y, ref), t
        assert [s["n"] for s in many] == [s["n"] for s in one]
    assert fused >= 18
    for a, b in zip(one, many):
        assert torch.equal(a["kk"], b["kk"]) and torch.equal(a["vv"], b["vv"])


def test_states_without_a_store_go_back_to_the_loop():
    be, kw = _backend(), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    q, pos = torch.zeros(4, NH * HD, device="cuda"), torch.arange(4, device="cuda")
    k = torch.zeros(4, NKV * HD, device="cuda")
    assert be.attn_gqa_batch(q, k, k, pos, None, states=[{}, {}], rows=2, **kw) is None
    assert be.attn_gqa_batch(q, k, k, pos, None, states=[{}] * 4, rows=1, **kw) is None


@pytest.mark.parametrize("window", [0, 512])
def test_a_captured_step_takes_the_one_launch_and_replays_as_the_loop(window, monkeypatch):
    from kyojin_core.backends import triton_gqa
    be, lens, kw = _backend(), (5, 300, 40), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=window)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{"_win_rows": True} for _ in lens], [{"_win_rows": True} for _ in lens]
    for a, b, n in zip(one, many, lens):
        rows = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            be.attn_gqa(*rows, torch.arange(n, device="cuda"), None, state=s, **kw)
    N, calls, inner = len(lens), [], triton_gqa.attn_decode_sessions
    monkeypatch.setattr(triton_gqa, "attn_decode_sessions", lambda *a, **k: calls.append(torch.cuda.is_current_stream_capturing()) or inner(*a, **k))
    q, k, v, pos = x(N, NH), x(N, NKV), x(N, NKV), torch.zeros(N, dtype=torch.long, device="cuda")
    step = lambda: be.attn_gqa_batch(q, k, v, pos, None, states=many, rows=1, **kw)
    g = torch.cuda.CUDAGraph()
    for t in range(12):
        for buf, new in zip((q, k, v, pos), (x(N, NH), x(N, NKV), x(N, NKV), torch.tensor([n + t for n in lens], device="cuda"))):
            buf.copy_(new)
        if t == 0:
            y = step()                                                  # the eager step of a new capture key makes the address table
        else:
            if t == 1:
                before = [s["n"] for s in many]
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    out = step()
                assert out is not None and [s["n"] for s in many] == before
            g.replay()
            y = out
        ref = torch.cat([be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], None, state=one[i], **kw) for i in range(N)])
        assert torch.equal(y, ref), t
    assert calls == [False, True]
    for a, b in zip(one, many):
        assert torch.equal(a["kk"], b["kk"]) and torch.equal(a["vv"], b["vv"])


@pytest.mark.parametrize("T", [2, 4, 16])
@pytest.mark.parametrize("window,lens", [(0, (5, 300, 1100)), (512, (5, 300, 40)), (512, (1530, 700, 2000))])
def test_verify_rows_have_the_bits_of_single_steps(window, lens, T):
    torch.manual_seed(1)
    be, N, kw = _backend(), len(lens), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=window)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{"_win_rows": True} for _ in lens], [{"_win_rows": True} for _ in lens]
    for a, b, n in zip(one, many, lens):
        rows = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            for i in range(0, n, 400):
                j = min(n, i + 400)
                be.attn_gqa(*(r[i:j] for r in rows), torch.arange(i, j, device="cuda"), None, state=s, **kw)
    q, k, v, pos = x(N * T, NH), x(N * T, NKV), x(N * T, NKV), torch.zeros(N * T, dtype=torch.long, device="cuda")
    step = lambda: be.attn_gqa_batch(q, k, v, pos, None, states=many, rows=T, **kw)                             # noqa: E731
    g = torch.cuda.CUDAGraph()
    for r in range(4):
        for buf, new in zip((q, k, v, pos), (x(N * T, NH), x(N * T, NKV), x(N * T, NKV), torch.cat([torch.arange(n + r * T, n + r * T + T) for n in lens]).cuda())):
            buf.copy_(new)
        if r < 2:
            y = step()
            assert y is not None and [s["n"] for s in many] == [n + r * T + T for n in lens]
        else:
            if r == 2:
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    out = step()
                assert out is not None
            g.replay()
            y = out
        ref = []
        for t in range(T):
            at = torch.arange(N, device="cuda") * T + t
            ref.append(be.attn_gqa_batch(q[at], k[at], v[at], pos[at], None, states=one, rows=1, **kw))
        assert torch.equal(y, torch.stack(ref, 1).reshape(N * T, -1)), r
    for a, b in zip(one, many):
        assert torch.equal(a["kk"], b["kk"]) and torch.equal(a["vv"], b["vv"])


def test_a_store_off_the_vector_alignment_keeps_the_per_session_loop():
    """the kernels take the offsets of the table as whole 16 bytes: a store that starts elsewhere gives no table"""
    from kyojin_core.backends.torch_static_store import session_table

    raw = [torch.zeros(4096, dtype=torch.float16) for _ in range(3)]
    lo = [(-t.data_ptr() // 2) % 8 for t in raw]                                       # the first element of each on 16 bytes
    whole = [t[k:k + 1024] for t, k in zip(raw, lo)]
    bases, tab = session_table([whole], torch.device("cpu"), [7, 8, 9])
    assert tab.shape == (3, 2) and all(int(x) % 8 == 0 for x in tab[:, 0]) and tab[:, 1].tolist() == [7, 8, 9]
    off = [whole[0], raw[1][lo[1] + 1:lo[1] + 1025], whole[2]]
    assert session_table([off], torch.device("cpu"), [7, 8, 9])[1] is None


@pytest.mark.parametrize("bits", ["8", "4", "6,4"])
@pytest.mark.parametrize("rows", [1, 4])
def test_packed_sessions_answer_as_one_by_one(bits, rows, monkeypatch):
    """packed stores of N lengths, each its own allocation: the launches of one session, over a table of addresses"""
    from kyojin_core.kv import qc_static as QC
    monkeypatch.setenv("KYOJIN_KV_BITS", bits)
    torch.manual_seed(2)
    be, lens, kw = _backend(), (5, 300, 1100), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    N, calls, inner = len(lens), [], QC.attend_sessions
    monkeypatch.setattr(QC, "attend_sessions", lambda *a, **k: calls.append(1) or inner(*a, **k))
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{} for _ in lens], [{} for _ in lens]
    for a, b, n in zip(one, many, lens):
        new = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            be.attn_gqa(*new, torch.arange(n, device="cuda"), None, state=s, **kw)
    for r in range(4):
        q, k, v = x(N * rows, NH), x(N * rows, NKV), x(N * rows, NKV)
        pos = torch.cat([torch.arange(n + r * rows, n + (r + 1) * rows) for n in lens]).cuda()
        y = be.attn_gqa_batch(q, k, v, pos, None, states=many, rows=rows, **kw)
        ref = torch.cat([be.attn_gqa(*(t[i * rows:(i + 1) * rows] for t in (q, k, v, pos)), None, state=one[i], **kw) for i in range(N)])
        assert y is not None and y.dtype == ref.dtype and y.shape == ref.shape
        assert (y - ref).abs().max() <= ref.abs().max() * 2e-3, r               # the number of key splits follows the sessions in the launch
        assert [s["n"] for s in many] == [s["n"] for s in one]
    assert len(calls) == 4
    for a, b in zip(one, many):
        assert all(torch.equal(a[c][:, :a["n"]], b[c][:, :a["n"]]) for c in ("kk", "vv", "sk", "sv"))


@pytest.mark.parametrize("rows", [1, 3])
def test_rows_picked_by_slot_have_the_bits_of_a_gathered_table(rows):
    from kyojin_core.backends.torch_static_store import session_table
    from kyojin_core.backends.triton_gqa import attn_decode_sessions
    torch.manual_seed(2)
    cap, lens, order = 700, (5, 300, 640, 64), [2, 0, 3]
    x = lambda *s: torch.randn(*s, device="cuda", dtype=torch.float16)                                          # noqa: E731
    kv = [[x(NKV, cap, HD) for _ in lens] for _ in "kv"]
    q, k, v = (x(len(order) * rows, h * HD).float() for h in (NH, NKV, NKV))
    pos = torch.cat([torch.arange(lens[s], lens[s] + rows) for s in order]).cuda()
    out = []
    for by_slot in (False, True):
        st = [[t.clone() for t in c] for c in kv]
        bases, tab = session_table(st, q.device, [cap] * len(lens))
        slots = torch.tensor(order, dtype=torch.int32, device="cuda")
        at = dict(slots=slots) if by_slot else {}
        out.append((attn_decode_sessions(q, k, v, pos, bases, tab if by_slot else tab[slots.long()], cap, NH, NKV, HD, rows=rows, **at), st))
    (a, sa), (b, sb) = out
    assert torch.equal(a, b) and all(torch.equal(s, t) for c, d in zip(sa, sb) for s, t in zip(c, d))


def test_a_captured_step_over_selected_keys_takes_the_one_launch():
    """rows over the keys an indexer listed, captured once and replayed == the per-session calls, stores included"""
    from kyojin_core.graph.qsa_allow import KeyAllow
    torch.manual_seed(0)
    be, lens, N, K = _backend(), (40, 90, 600, 57, 66, 41, 120, 77), 8, 32
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{} for _ in lens], [{} for _ in lens]
    for a, b, n in zip(one, many, lens):
        rows = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            be.attn_gqa(*rows, torch.arange(n, device="cuda"), None, state=s, **kw)
    q, k, v, pos = x(N, NH), x(N, NKV), x(N, NKV), torch.tensor(lens, device="cuda")
    ids = torch.arange(K, device="cuda", dtype=torch.int32).repeat(N, 1)
    allow = [KeyAllow.of_ids(ids[i:i + 1], 1024) for i in range(N)]
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        y = be.attn_gqa_batch(q, k, v, pos, allow, states=many, rows=1, **kw)
    assert y is not None and [s["n"] for s in many] == list(lens)        # the driver of a captured step advances n
    for t in range(3):
        for dst, src in ((q, x(N, NH)), (k, x(N, NKV)), (v, x(N, NKV))):
            dst.copy_(src)
        pos.copy_(torch.tensor([n + t for n in lens], device="cuda"))
        ids.copy_(torch.stack([torch.randperm(n + t + 1, device="cuda")[:K].sort().values for n in lens]))
        graph.replay()
        torch.cuda.synchronize()
        ref = torch.cat([be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], KeyAllow.of_ids(ids[i:i + 1].clone(), 1024), state=one[i], **kw)
                         for i in range(N)])
        assert torch.equal(y, ref), t
    for i, (a, b) in enumerate(zip(one, many)):
        n = lens[i] + 3
        assert torch.equal(a["kk"][:, :n], b["kk"][:, :n]) and torch.equal(a["vv"][:, :n], b["vv"][:, :n])


def test_captured_verify_rows_over_selected_keys_are_one_launch_set_for_all_sessions(monkeypatch):
    """4 sessions x 4 rows over each row's selected keys: all written in one launch, attended in two tables, replayed == the per-session calls, stores included"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    from kyojin_core.graph.qsa_allow import KeyAllow
    torch.manual_seed(2)
    be, lens, N, T, K = _backend(), (40, 90, 600, 57), 4, 4, 32
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{} for _ in lens], [{} for _ in lens]
    for a, b, n in zip(one, many, lens):
        rows = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            be.attn_gqa(*rows, torch.arange(n, device="cuda"), None, state=s, **kw)
    q, k, v = x(N * T, NH), x(N * T, NKV), x(N * T, NKV)
    pos = torch.tensor([n + t for n in lens for t in range(T)], device="cuda")
    ids = torch.arange(K, device="cuda", dtype=torch.int32).repeat(N * T, 1)
    allow = [KeyAllow.of_ids(ids[i * T:(i + 1) * T], 1024) for i in range(N)]
    sizes = []
    monkeypatch.setattr(KR, "launch", lambda fn, *a, _f=KR.launch: (sizes.append(fn.__name__), _f(fn, *a))[1])
    assert be.attn_gqa_batch(q, k, v, pos, allow, states=many, rows=T, **kw) is not None and [s["n"] for s in many] == [n + T for n in lens]
    for s, n in zip(many, lens):                                        # the eager step a capture follows: it makes the address table of the stores
        s["n"] = n
    sizes.clear()
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        y = be.attn_gqa_batch(q, k, v, pos, allow, states=many, rows=T, **kw)
    assert y is not None and [s["n"] for s in many] == list(lens) and len(sizes) == 2
    for step in range(3):
        for dst, src in ((q, x(N * T, NH)), (k, x(N * T, NKV)), (v, x(N * T, NKV))):
            dst.copy_(src)
        pos.copy_(torch.tensor([n + step * T + t for n in lens for t in range(T)], device="cuda"))
        ids.copy_(torch.stack([torch.randperm(n + step * T + t + 1, device="cuda")[:K].sort().values for n in lens for t in range(T)]))
        ids[:, -1] = pos.int()                                          # every row reads its own key, and the ones written before it
        ids[:, -2] = (pos - 1).int()
        graph.replay()
        torch.cuda.synchronize()
        ref = []
        for i, n in enumerate(lens):
            one[i]["n"] = n + step * T
            r = slice(i * T, (i + 1) * T)
            ref.append(be.attn_gqa(q[r], k[r], v[r], pos[r], KeyAllow.of_ids(ids[r].clone(), 1024), state=one[i], **kw))
        assert torch.equal(y, torch.cat(ref)), step
    for i, (a, b) in enumerate(zip(one, many)):
        n = lens[i] + 3 * T
        assert torch.equal(a["kk"][:, :n], b["kk"][:, :n]) and torch.equal(a["vv"][:, :n], b["vv"][:, :n])


def test_a_short_session_listing_all_its_keys_beside_long_ones_takes_the_one_launch():
    """the list of a short session is all its keys, -1 past them: the batched answer == its plain attention, a long one's as one by one"""
    from kyojin_core.graph.qsa_allow import KeyAllow
    torch.manual_seed(1)
    be, lens, N, K = _backend(), (5, 90, 600, 20), 4, 64
    kw = dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many = [{} for _ in lens], [{} for _ in lens]
    for a, b, n in zip(one, many, lens):
        rows = x(n, NH), x(n, NKV), x(n, NKV)
        for s in (a, b):
            be.attn_gqa(*rows, torch.arange(n, device="cuda"), None, state=s, **kw)
    q, k, v, pos = x(N, NH), x(N, NKV), x(N, NKV), torch.tensor(lens, device="cuda")
    ids = torch.full((N, K), -1, device="cuda", dtype=torch.int32)
    for i, n in enumerate(lens):
        m = min(n + 1, K)
        ids[i, :m] = torch.arange(m, device="cuda", dtype=torch.int32)
    y = be.attn_gqa_batch(q, k, v, pos, [KeyAllow.of_ids(ids[i:i + 1], 1024) for i in range(N)], states=many, rows=1, **kw)
    assert y is not None and [s["n"] for s in many] == [n + 1 for n in lens]
    for i, n in enumerate(lens):
        allow = None if n < K else KeyAllow.of_ids(ids[i:i + 1].clone(), 1024)
        ref = be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], allow, state=one[i], **kw)
        assert (y[i:i + 1].float() - ref.float()).abs().max() <= ref.float().abs().max() * 2e-3, i


@pytest.mark.parametrize("N,T,cap", [(1, 16, 4096), (1, 16, 70000), (3, 16, 70000), (4, 4, 70000)])
def test_verify_rows_of_one_session_and_of_long_stores_take_the_one_launch(N, T, cap, monkeypatch):
    """several rows of one session, and stores past 64K rows, go to the sessions launch: the rows of the per-session kernel (both round to fp16), the same stores"""
    from kyojin_core.backends import triton_gqa
    torch.manual_seed(0)
    from kyojin_core.backends.torch_static_store import StaticKern
    be, kw = _backend(), dict(n_head=NH, n_kv=NKV, head_dim=HD, window=0)
    x = lambda n, h: torch.randn(n, h * HD, device="cuda", dtype=torch.float16) * (0.3 if h == NH else 1.0)
    one, many, n0 = [], [], 3000 if cap > 65536 else 300
    for _ in range(N):
        kk, vv = (torch.randn(NKV, cap, HD, device="cuda").half() for _ in "kv")
        one.append({"kk": kk.clone(), "vv": vv.clone(), "n": n0})
        many.append({"kk": kk, "vv": vv, "n": n0})
    calls, inner = [], triton_gqa.attn_decode_sessions
    monkeypatch.setattr(triton_gqa, "attn_decode_sessions", lambda *a, **k: calls.append(k["rows"]) or inner(*a, **k))
    q, k, v = x(N * T, NH), x(N * T, NKV), x(N * T, NKV)
    pos = torch.arange(n0, n0 + T, device="cuda").repeat(N)
    cut = lambda s: slice(s * T, (s + 1) * T)
    with monkeypatch.context() as m:                                        # the per-session kernel, the reference
        m.setattr(StaticKern, "one_session", staticmethod(lambda *a, **k: None))
        ref = torch.cat([be.attn_gqa(q[cut(s)], k[cut(s)], v[cut(s)], pos[cut(s)], None, state=one[s], **kw) for s in range(N)])
    assert not calls
    if N == 1:
        y = be.attn_gqa(q, k, v, pos, None, state=many[0], **kw)
    else:
        y = be.attn_gqa_batch(q, k, v, pos, None, states=many, rows=T, **kw)
    assert calls == [T] and y.shape == ref.shape and y.dtype == ref.dtype
    assert (y - ref).norm() / ref.norm() < 1e-3
    assert [s["n"] for s in many] == [s["n"] for s in one] == [n0 + T] * N
    for a, b in zip(one, many):
        assert torch.equal(a["kk"], b["kk"]) and torch.equal(a["vv"], b["vv"])
