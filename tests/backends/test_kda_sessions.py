"""Session-batched linear-attention decode (one conv / recurrence / norm launch for N sessions x 1 row, rec_rows.delta_sessions) vs the per-session
T = 1 calls of delta_rows: bitwise on every output row and on every session's conv window and state, over several steps (and under a graph capture)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU (Triton kernels)", allow_module_level=True)

from kyojin_core.backends import kda_triton as kt  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph.rec_rows import delta_rows, delta_sessions  # noqa: E402
from kyojin_core.spec import kda_rec  # noqa: E402
from kyojin_core.spec.state_iface import KdaRecurrent  # noqa: E402


@pytest.fixture(autouse=True)
def _put_off(monkeypatch):
    """the kept rows at every size (the served rule is a size of the card)"""
    monkeypatch.setattr(kt, "put_off", lambda Ss: True)


def _now(st):
    """the state a reader gets (its kept rows applied), the session itself left as it is"""
    c = {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}
    kda_rec.settle(c)
    return c


def _stored(fn):
    """fn() with the state stored at every step: the reference a lone decode row, which puts its store off too, is compared with"""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(kt, "put_off", lambda Ss: False)
        return fn()


def _case(N, n_k, n_v, dk, dv, hdt, g_scalar, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    C = 2 * n_k * dk + n_v * dv
    taps = torch.randn(C, 4, device="cuda", generator=gen, dtype=torch.float16) * 0.5
    norm = torch.rand(dv, device="cuda", generator=gen) + 0.5
    st = []
    for _ in range(N):                                                   # separate allocations, as each session owns its state
        st.append({"hist": torch.randn(3, C, device="cuda", generator=gen).to(hdt),
                   "S": torch.randn(n_v, dk, dv, device="cuda", generator=gen) * 0.1})
    return gen, C, taps, norm, st[::-1]                                  # descending addresses: sessions below the first one too


def _rows(gen, N, C, n_v, dk, dv, g_scalar):
    mixed = torch.randn(N, C, device="cuda", generator=gen, dtype=torch.float16)
    zz = torch.randn(N, n_v, dv, device="cuda", generator=gen, dtype=torch.float16)
    g = -torch.rand((N, n_v) if g_scalar else (N, n_v, dk), device="cuda", generator=gen)
    beta = torch.rand(N, n_v, device="cuda", generator=gen)
    return mixed, zz, g, beta


def _per_session(mixed, zz, g, beta, st, taps, norm, n_k, n_v, dk, dv, sig, dtype):
    ys = []
    for i, s in enumerate(st):
        q, k, v = kt.kda_conv_norm_step(mixed[i:i + 1], s["hist"], taps, n_k, n_v, dk, dv)
        out = kt.kda_recurrence(s["S"], q, k, v, g[i:i + 1], beta[i:i + 1])
        ys.append(kt.kda_gated_rmsnorm(out, zz[i:i + 1], norm, 1e-6, dtype, gate_sigmoid=sig))
    return torch.cat(ys, 0)


@pytest.mark.parametrize("N,n_k,n_v,dk,dv,hdt,g_scalar,sig", [
    (10, 16, 32, 128, 128, torch.float16, True, False),               # gdn (GQA expand, scalar decay, silu gate)
    (3, 8, 8, 128, 128, torch.bfloat16, False, True),                 # kda (per-channel decay, sigmoid gate)
    (5, 4, 8, 64, 96, torch.float32, True, True),                     # DV not a BV multiple, fp32 window
    (4, 2, 72, 32, 64, torch.float16, False, False),                  # H * 1 >= 64: the row-block norm kernel on both sides
])
def test_sessions_bitwise(N, n_k, n_v, dk, dv, hdt, g_scalar, sig):
    gen, C, taps, norm, st = _case(N, n_k, n_v, dk, dv, hdt, g_scalar)
    ref = [{k: v.clone() for k, v in s.items()} for s in st]
    for step in range(10):                                               # over two stores: every number of kept rows
        mixed, zz, g, beta = _rows(gen, N, C, n_v, dk, dv, g_scalar)
        y = delta_sessions(TorchRef(), (mixed, zz, g, beta), st, n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=taps, norm=norm,
                                     sigmoid=sig, dtype=torch.float16)
        yr = _per_session(mixed, zz, g, beta, ref, taps, norm, n_k, n_v, dk, dv, sig, torch.float16)
        assert y is not None and y.shape == yr.shape == (N, n_v * dv)
        assert torch.equal(y, yr), f"step {step}: max |dy| {(y.float() - yr.float()).abs().max().item()}"
        for s, r in zip(st, ref):
            assert torch.equal(s["hist"], r["hist"]) and torch.equal(_now(s)["S"], r["S"])
        assert {int(s[kda_rec.COUNT][0]) for s in st} == {(step + 1) % (kt.KEPT_ROWS + 1)}


def test_declines_mixed_layouts():
    gen, C, taps, norm, st = _case(3, 2, 4, 32, 32, torch.float16, True)
    st[1]["hist"] = st[1]["hist"].float()                               # one session with another window dtype: per-session loop
    mixed, zz, g, beta = _rows(gen, 3, C, 4, 32, 32, True)
    assert delta_sessions(TorchRef(), (mixed, zz, g, beta), st, n_k=2, n_v=4, dk=32, dv=32, conv_k=4, eps=1e-6, conv=taps, norm=norm,
                                    sigmoid=True, dtype=torch.float16) is None


def test_sessions_graph_capture():
    N, n_k, n_v, dk, dv = 4, 4, 8, 64, 64
    gen, C, taps, norm, st = _case(N, n_k, n_v, dk, dv, torch.float16, True)
    ref = [{k: v.clone() for k, v in s.items()} for s in st]
    mixed, zz, g, beta = _rows(gen, N, C, n_v, dk, dv, True)
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=taps, norm=norm, sigmoid=True, dtype=torch.float16)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        delta_sessions(TorchRef(), (mixed, zz, g, beta), st, **kw)           # warm: offset tables built outside the capture
    torch.cuda.current_stream().wait_stream(s)
    _per_session(mixed, zz, g, beta, ref, taps, norm, n_k, n_v, dk, dv, True, torch.float16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = delta_sessions(TorchRef(), (mixed, zz, g, beta), st, **kw)
    assert y is not None
    for _ in range(7):
        graph.replay()
        yr = _per_session(mixed, zz, g, beta, ref, taps, norm, n_k, n_v, dk, dv, True, torch.float16)
        torch.cuda.synchronize()
        assert torch.equal(y, yr)
        for a, b in zip(st, ref):
            assert torch.equal(_now(a)["S"], b["S"]) and torch.equal(a["hist"], b["hist"])


@pytest.mark.parametrize("kept", [0, 1, 2, 3])
@pytest.mark.parametrize("g_scalar", [True, False])
def test_every_other_reader_settles_first(kept, g_scalar):
    """a session leaves the batch with `kept` rows not stored yet: alone, over several rows, armed, snapshot, restored, reset: the bits of a store at every step"""
    N, n_k, n_v, dk, dv = 3, 4, 8, 64, 64
    gen, C, taps, norm, st = _case(N, n_k, n_v, dk, dv, torch.float16, g_scalar)
    ref = [{k: v.clone() for k, v in s.items()} for s in st]
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=taps, norm=norm, dtype=torch.float16)
    be, kind = TorchRef(), KdaRecurrent()
    early = kind.snapshot(ref[0])
    for _ in range(kept or 4):
        p = _rows(gen, N, C, n_v, dk, dv, g_scalar)
        assert delta_sessions(be, p, st, sigmoid=True, **kw) is not None
        _per_session(*p, ref, taps, norm, n_k, n_v, dk, dv, True, torch.float16)
    assert int(st[0][kda_rec.COUNT][0]) == kept
    same = lambda a, b: torch.equal(a["S"], b["S"]) and torch.equal(a["hist"], b["hist"])
    assert same(kind.snapshot(_copy(st[0])), ref[0])
    for T, arm in ((1, 0), (3, 0), (3, 4)):                               # one session on its own: a decode row, several rows, an armed verify + its rewind
        a, b = _copy(st[1]), _copy(ref[1])
        rows = tuple(t[:1].repeat(T, *[1] * (t.dim() - 1)) for t in _rows(gen, 1, C, n_v, dk, dv, g_scalar))
        if arm:
            assert kind.arm(a, arm) and kind.arm(b, arm)
        ya, yb = delta_rows(be, rows, a, gate_act="sigmoid", **kw), _stored(lambda: delta_rows(be, rows, b, gate_act="sigmoid", **kw))
        assert torch.equal(ya, yb) and same(_now(a), b), (T, arm)
        if arm:
            assert kda_rec.rewind(a, 2, None) and kda_rec.rewind(b, 2, None) and same(_now(a), b)
        p = _rows(gen, 1, C, n_v, dk, dv, g_scalar)                         # and back into a batch
        ya, yb = (delta_sessions(be, p, [x], sigmoid=True, **kw) for x in (a, b))
        assert torch.equal(ya, yb) and torch.equal(_now(a)["S"], _now(b)["S"])
    kind.restore(st[0], early)                                             # a snapshot older than the kept rows: none of them comes back
    assert same(_now(st[0]), early)
    kind.reset(st[2])
    assert not _now(st[2])["S"].any()


def test_a_lone_session_settles_inside_its_own_capture():
    N, n_k, n_v, dk, dv = 2, 4, 8, 64, 64
    gen, C, taps, norm, st = _case(N, n_k, n_v, dk, dv, torch.float16, True)
    ref = [{k: v.clone() for k, v in s.items()} for s in st]
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=taps, norm=norm, dtype=torch.float16)
    be, p = TorchRef(), _rows(gen, N, C, n_v, dk, dv, True)
    one = tuple(t[:1] for t in p)
    both = lambda: (delta_sessions(be, p, st, sigmoid=True, **kw), _per_session(*p, ref, taps, norm, n_k, n_v, dk, dv, True, torch.float16))
    both()
    alone = lambda: _stored(lambda: delta_rows(be, one, ref[0], gate_act="sigmoid", **kw))
    delta_rows(be, one, st[0], gate_act="sigmoid", **kw), alone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = delta_rows(be, one, st[0], gate_act="sigmoid", **kw)
    for n in (1, 2, 3, 4):
        for _ in range(n):
            both()
        graph.replay()
        yr = alone()
        torch.cuda.synchronize()
        assert torch.equal(y, yr) and torch.equal(_now(st[0])["S"], ref[0]["S"]), n


def _copy(st):
    return {k: v.clone() if torch.is_tensor(v) else v for k, v in st.items()}


def test_a_small_batch_stores_at_every_step_and_takes_over_kept_rows(monkeypatch):
    N, n_k, n_v, dk, dv = 3, 4, 8, 64, 64
    gen, C, taps, norm, st = _case(N, n_k, n_v, dk, dv, torch.float16, True)
    ref = [{k: v.clone() for k, v in s.items()} for s in st]
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=taps, norm=norm, dtype=torch.float16)
    for lazy in (True, True, False, False, True):
        monkeypatch.setattr(kt, "put_off", lambda Ss: lazy)
        p = _rows(gen, N, C, n_v, dk, dv, True)
        assert delta_sessions(TorchRef(), p, st, sigmoid=True, **kw) is not None
        _per_session(*p, ref, taps, norm, n_k, n_v, dk, dv, True, torch.float16)
        assert all(torch.equal(_now(a)["S"], b["S"]) for a, b in zip(st, ref))
        assert lazy or all(torch.equal(a["S"], b["S"]) and not a[kda_rec.COUNT].any() for a, b in zip(st, ref))
