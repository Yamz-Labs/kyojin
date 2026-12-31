"""A CUDA graph of the static token_indexer decode step (+ the sparse attention over its selection) replays bit-identical to the eager step, the position patched in place."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm device", allow_module_level=True)
from kyojin_core.backends import tokidx_static as TS  # noqa: E402
from kyojin_core.graph import tokidx as TI  # noqa: E402
from kyojin_core.backends import torch_ref as TR  # noqa: E402


def _static(be, x, pos, **kw):
    from kyojin_core.graph.ops import get_ops
    return TI.buffered(get_ops("torch"), lambda a, m: be.linear(a, weight=m), TS.KEYS, x, pos, **kw)


def test_graph_replay_equals_eager():
    dev = "cuda"
    H, d, K, D, nh, nkv, hd, cap = 4, 16, 8, 48, 8, 2, 16, 128
    g = torch.Generator().manual_seed(0)
    mk = lambda *s: (torch.randn(*s, generator=g) * 0.2).to(dev)
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D, device=dev), q_norm_bias=torch.zeros(D, device=dev), k_norm=torch.ones(d, device=dev),
              k_norm_bias=torch.zeros(d, device=dev), wq=mk(H * d, D), wk=mk(d, D), wts=mk(H, D))
    be = TR.TorchRef(dev)
    xs = [torch.randn(1, D, generator=g).to(dev) for _ in range(40)]
    qs, ks_, vs = (torch.randn(40, 1, c, generator=g).to(dev) for c in (nh * hd, nkv * hd, nkv * hd))

    def step(st, kv, i, pos, x, q, k, v):
        allow = _static(be, x, pos, state=st, **kw)
        return TS.attend_decode(q, k, v, pos, allow, kv["kk"], kv["vv"], n_head=nh, n_kv=nkv, head_dim=hd)

    def fresh():
        st = {}
        TS.ensure(st, cap, d, dev)
        return st, {"kk": torch.zeros(nkv, cap, hd, dtype=torch.float16, device=dev), "vv": torch.zeros(nkv, cap, hd, dtype=torch.float16, device=dev)}

    st_e, kv_e = fresh()
    eager = []
    for i in range(40):
        eager.append(step(st_e, kv_e, i, torch.tensor([i], device=dev), xs[i], qs[i], ks_[i], vs[i]).clone())
    st_g, kv_g = fresh()
    for i in range(3):                                               # eager warmup rows (also allocate the lazily created buffers)
        step(st_g, kv_g, i, torch.tensor([i], device=dev), xs[i], qs[i], ks_[i], vs[i])
    pos, x, q, k, v = torch.tensor([3], device=dev), xs[3].clone(), qs[3].clone(), ks_[3].clone(), vs[3].clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                                       # warm the kernels on a side stream, as every capture does (writes row 3: rewritten by the replay)
        step(st_g, kv_g, 3, pos, x, q, k, v)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = step(st_g, kv_g, 3, pos, x, q, k, v)
    for i in range(3, 40):
        pos.fill_(i)
        x.copy_(xs[i]); q.copy_(qs[i]); k.copy_(ks_[i]); v.copy_(vs[i])
        graph.replay()
        assert torch.equal(out, eager[i]), i


@pytest.mark.parametrize("T", [1, 3])
def test_sessions_select_as_each_alone(T):
    """N sessions x T rows in one launch pair: the keys each session picks alone, buffers of different sizes, a session shorter than top-k"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    dev, H, d, K = "cuda", 4, 32, 32
    g = torch.Generator(device=dev).manual_seed(5)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev)
    lens = [300, 20] if T > 1 else [300, 20, 1500, 40]
    if not KR.ranks(mk(len(lens) * T, H, d), torch.zeros(len(lens) * T, dtype=torch.int64, device=dev)):
        pytest.skip("no key-attention kernel here")
    one, many = [], []
    for n in lens:
        keys = mk(n, d)
        for to in (one, many):
            to.append({})
            TS.ensure(to[-1], n, d, dev)
            TS.load(to[-1], keys, n)
    for step in range(3):
        q, k, w = mk(len(lens) * T, H, d), mk(len(lens) * T, d), mk(len(lens) * T, H)
        pos = torch.cat([torch.arange(st["n"], st["n"] + T, device=dev) for st in one])
        got = TS.KEYS.few_rows(None, many, q, k, w, pos, K)
        for i, st in enumerate(one):
            r = slice(i * T, (i + 1) * T)
            ref = TS.KEYS.few_rows(None, [st], q[r], k[r], w[r], pos[r], K)[0]
            short = int(pos[r][-1]) < K
            assert (ref is None) == short, (step, i)                        # at most K keys, alone: every key kept, plain attention
            if short and T == 1:                                            # beside a long session: all its keys listed, for the one attention launch
                ids = torch.arange(K, device=dev)
                assert torch.equal(got[i].ids[0].long(), torch.where(ids <= pos[i], ids, -1)), (step, i)
            else:
                assert got[i] is None if short else torch.equal(ref.ids, got[i].ids), (step, i)
            assert st["n"] == many[i]["n"] and torch.equal(st["ikbuf"][:st["n"]], many[i]["ikbuf"][:st["n"]])


@pytest.mark.parametrize("T", [1, 3])
def test_static_keys_pick_what_the_growing_keys_pick(T):
    """near-equal scores: both stores rank the same rounding of the keys (fp16 on HIP), so the ids are the same; also after a rewind and a restore"""
    from kyojin_core.backends import torch_key_attn_rows as KR
    from kyojin_core.backends import torch_tokidx as GT
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.spec.state_iface import TokenIndexStatic
    dev, H, d, K, n = "cuda", 4, 32, 32, 700
    g = torch.Generator(device=dev).manual_seed(6)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev)
    if not KR.ranks(mk(T, H, d), torch.zeros(T, dtype=torch.int64, device=dev)):
        pytest.skip("no key-attention kernel here")
    o, base = get_ops("torch"), mk(1, d)
    keys = base + 2e-4 * mk(n, d)                                       # closer than one fp16 step
    grow, st = {}, {}
    GT.KEYS.append(o, grow, keys, torch.arange(n, device=dev))
    TS.ensure(st, n, d, dev)
    TS.load(st, keys, n)
    for step in range(4):
        if step == 2:                                                   # back over the last call, then through a snapshot
            m = st["n"] - T
            grow["ik"], grow["ipos"] = grow["ik"][:m], grow["ipos"][:m]
            assert TokenIndexStatic().cut(st, m) is not False
            snap, st = TokenIndexStatic().prefix_snapshot(st), {}
            assert TokenIndexStatic().prefix_restore(st, snap)
        q, k, w = mk(T, H, d), base + 2e-4 * mk(T, d), mk(T, H)
        pos = torch.arange(st["n"], st["n"] + T, device=dev)
        a, b = (S.few_rows(o, [s], q, k, w, pos, K)[0].ids for S, s in ((GT.KEYS, grow), (TS.KEYS, st)))
        assert torch.equal(a, b), step
        assert "ikbuf16" not in st and st["ikbuf"].dtype == TS.key_dtype(dev)     # one copy of the keys


@pytest.mark.parametrize("T", [2, 4, 8])
def test_verify_rows_captured(T):
    """T verify rows of one session, captured once, replayed at other positions: the keys and the attention of the eager pass (rows chosen on the host's
    count) and of the same rows one by one, bit for bit past top-k keys; up to top-k (a graph of its own) the replay to the rounding of plain attention; and after a rewind"""
    from types import SimpleNamespace
    from kyojin_core.backends import torch_key_attn_rows as KR
    from kyojin_core.backends.torch_static_store import StaticKern
    from kyojin_core.graph.gqa_block import attn_gqa_static
    from kyojin_core.graph.ops import get_ops
    dev, H, d, K, nh, nkv, hd, cap = "cuda", 4, 32, 4 * T, 8, 2, 64, 256
    g = torch.Generator(device=dev).manual_seed(11)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev)
    if not KR.ranks(mk(T, H, d), torch.zeros(T, dtype=torch.int64, device=dev)):
        pytest.skip("no key-attention kernel here")
    be = SimpleNamespace(gqa_ops=get_ops("torch"), gqa_static_kern=StaticKern, dev=dev)

    def fresh():
        st = {}
        TS.ensure(st, cap, d, dev)
        return st, {"kk": torch.zeros(nkv, cap, hd, dtype=torch.float16, device=dev), "vv": torch.zeros(nkv, cap, hd, dtype=torch.float16, device=dev), "n": 0}

    def step(s, q, k, w, pos, aq, ak, av):
        allow = TS.KEYS.few_rows(None, [s[0]], q, k, w, pos, K)[0]
        return None if allow is None else allow.ids, attn_gqa_static(be, aq, ak, av, pos, allow, n_head=nh, n_kv=nkv, head_dim=hd, state=s[1])
    steps = [tuple(mk(*s) for s in ((T, H, d), (T, d), (T, H), (T, nh * hd), (T, nkv * hd), (T, nkv * hd))) for _ in range(12)]
    at = lambda p: torch.arange(p, p + T, device=dev)
    starts = [max(0, i * T - i) for i in range(12)]                      # every pass keeps T - 1 rows: the last one is written again
    one, many, cap_ = fresh(), fresh(), fresh()

    def seek(s, p):
        s[0]["n"] = s[1]["n"] = p
    want = []
    for (q, k, w, aq, ak, av), p in zip(steps, starts):
        seek(many, p); seek(one, p)
        ids, y = step(many, q, k, w, at(p), aq, ak, av)
        alone = [step(one, *(x[t:t + 1] for x in (q, k, w)), at(p)[t:t + 1], *(x[t:t + 1] for x in (aq, ak, av))) for t in range(T)]
        assert (ids is None) == (p + T <= K)
        if not p < K < p + T:                                           # the pass that crosses: its first rows list every key, alone they attend without a list
            assert ids is None or torch.equal(ids, torch.cat([a for a, _ in alone])), p
            z = torch.cat([b for _, b in alone])
            if ids is None and not StaticKern.exact_rows:              # plain attention: only that build runs a verify row on the one-row kernel, elsewhere an fp16 step
                assert torch.allclose(y, z, rtol=0, atol=1e-3), p
            else:
                assert torch.equal(y, z), p
        want.append((None if ids is None else ids.clone(), y.clone()))
    bufs, pos = [x.clone() for x in steps[0]], at(0)
    s, graphs = torch.cuda.Stream(), {}
    s.wait_stream(torch.cuda.current_stream())                      # the buffers and the state were filled on this stream
    with torch.cuda.stream(s):
        step(cap_, *bufs[:3], pos, *bufs[3:])
    s.synchronize()
    for xs, p, (ids, y) in zip(steps, starts, want):
        pos.copy_(at(p))
        for b, x in zip(bufs, xs):
            b.copy_(x)
        seek(cap_, p)
        key = TS.side(cap_[0], T)
        if key not in graphs:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graphs[key] = graph, step(cap_, *bufs[:3], pos, *bufs[3:])
        graph, out = graphs[key]
        graph.replay()
        if ids is None:                                                 # plain attention of several rows: a replay rounds apart from the eager pass (fp16 step)
            assert out[0] is None and torch.allclose(out[1], y, rtol=0, atol=1e-3), p
        else:
            assert torch.equal(out[0], ids) and torch.equal(out[1], y), p
    assert set(graphs) == {True, False}
