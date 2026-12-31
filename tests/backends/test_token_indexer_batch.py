"""token_indexer_batch of the served device backend (graph/batch.run_batch decode hook): the dense projections of the DSA indexer run once over the
N session rows; each session's selection must be BIT-EQUAL to the per-session token_indexer loop (a lane in company == alone, R15a).
Needs a GPU; the row-bits test needs a HIP device (fused_proj / dense_gemv on the stacked rows)."""
import pytest

torch = pytest.importorskip("torch")
gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
hip = pytest.mark.skipif(torch.version.hip is None or not torch.cuda.is_available(), reason="needs a HIP device (TorchRocmBackend)")


def _be(dev):
    """the backend the server builds on this device"""
    from kyojin_core.backends.registry import backend_class
    return backend_class("rocm" if torch.version.hip else "cuda")(dev)


def _clone_state(st):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}


def _dense(a, n: int):
    if a is None:
        return torch.ones(1, n, dtype=torch.bool, device="cuda")
    return a.to_dense_mask(n) if hasattr(a, "to_dense_mask") else a


@gpu
@pytest.mark.parametrize("quant", [False, True])
def test_token_indexer_batch_matches_per_session_loop(quant):
    dev = "cuda"
    D, H, d, K = 3072, 4, 32, 32
    be = _be(dev)
    g = torch.Generator(device=dev).manual_seed(7 + int(quant))
    mk = lambda *s: (torch.randn(*s, generator=g, device=dev) * 0.05)
    wq, wk, wts = mk(H * d, D), mk(d, D), mk(H, D)
    if quant:
        wq, wk = (wq * 4).round() / 4, (wk * 4).round() / 4           # coarse weights: ties and relu-0 rows in the scores
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D, device=dev), q_norm_bias=torch.zeros(D, device=dev),
              k_norm=torch.ones(d, device=dev), k_norm_bias=torch.zeros(d, device=dev), wq=wq, wk=wk, wts=wts)
    lens = [24, 90, 40, 10]                                            # mixed context lengths; lens[3] + 1 <= K -> None on step 0
    states_a, states_b = [], []
    for n0 in lens:
        st = {}
        pre = mk(n0, D)
        be.token_indexer(pre, torch.arange(n0, device=dev), state=st, **kw)
        states_a.append(_clone_state(st))
        states_b.append(_clone_state(st))
    for t in range(3):
        xs = mk(len(lens), D)
        pos = torch.tensor([n0 + t for n0 in lens], device=dev)
        out_b = be.token_indexer_batch(xs, pos, states=states_b, rows=1, **kw)
        assert out_b is not None and len(out_b) == len(lens)
        for i, n0 in enumerate(lens):
            a = be.token_indexer(xs[i:i + 1], pos[i:i + 1], state=states_a[i], **kw)
            n = n0 + t + 1
            da, db = _dense(a, n), _dense(out_b[i], n)
            assert da.shape == db.shape and torch.equal(da, db), f"lane {i} step {t} n={n}"
        for i in range(len(lens)):                                     # same key / pos state left behind
            a, b = states_a[i], states_b[i]
            if "ikbuf" in a:                                           # static keys: slot == position
                assert a["n"] == b["n"]
                ka, kb = a["ikbuf"][:a["n"]], b["ikbuf"][:b["n"]]
            else:
                assert torch.equal(a["ipos"], b["ipos"])
                ka, kb = a["ik"], b["ik"]
            # bits: the row-stable GEMV of the HIP path; the CUDA GEMM rounds by row count (2e-7)
            assert torch.equal(ka, kb) if torch.version.hip else torch.allclose(ka, kb, rtol=1e-6, atol=1e-6 * float(ka.abs().max()))


@gpu
@pytest.mark.parametrize("lens", [(40, 90, 57, 66, 41, 120, 77, 50), (10, 90, 5, 66, 20, 120, 27, 50)])
def test_token_indexer_batch_in_a_captured_step(lens):
    """static keys: the batched step captured once and replayed on new rows == the per-session loop (selection and keys); 8 sessions in one set of launches.
    A session of at most K keys beside longer ones lists all its keys"""
    D, H, d, K, S, dev = 3072, 4, 32, 32, 8, "cuda"
    be = _be(dev)
    g = torch.Generator(device=dev).manual_seed(11)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev) * 0.05
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D, device=dev), q_norm_bias=torch.zeros(D, device=dev),
              k_norm=torch.ones(d, device=dev), k_norm_bias=torch.zeros(d, device=dev), wq=mk(H * d, D), wk=mk(d, D), wts=mk(H, D))
    from kyojin_core.backends import tokidx_static as TS
    states_a, states_b = [], []
    for n0 in lens:
        pre = mk(n0, D)
        for states in (states_a, states_b):
            st = {"n": 0}
            TS.ensure(st, 256, d, torch.device(dev))
            be.token_indexer(pre, torch.arange(n0, device=dev), state=st, **kw)
            states.append(st)
    x, pos = mk(S, D), torch.tensor(lens, device=dev)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        out = be.token_indexer_batch(x, pos, states=states_b, rows=1, **kw)
    assert out is not None and len(out) == S and all(a is not None for a in out)
    for t in range(3):
        x.copy_(mk(S, D))
        pos.copy_(torch.tensor([n0 + t for n0 in lens], device=dev))
        graph.replay()
        torch.cuda.synchronize()
        for i, n0 in enumerate(lens):
            states_a[i]["n"] = n0 + t
            a = be.token_indexer(x[i:i + 1], pos[i:i + 1], state=states_a[i], **kw)
            n = n0 + t + 1
            fresh = type(out[i]).of_ids(out[i].ids, out[i].n)                    # idx / valid are cached on first read
            assert torch.equal(_dense(a, n)[..., :n], _dense(fresh, 256)[..., :n]), f"lane {i} step {t}"
            ka, kb = states_a[i]["ikbuf"][:n], states_b[i]["ikbuf"][:n]
            assert torch.equal(ka, kb) if torch.version.hip else torch.allclose(ka, kb, rtol=1e-6, atol=1e-6 * float(ka.abs().max()))


@gpu
@pytest.mark.parametrize("lens", [(40, 90, 57, 66), (10, 90, 5, 66), (40, 90, 57, 66, 41, 120, 77, 50, 10, 33)])
def test_token_indexer_batch_of_several_rows_a_session(lens):
    """a verify pass, static keys: 4 or 10 sessions x 4 rows (past one projection launch and one row table) captured once and replayed == the per-session loop (selection and keys); a session of at most
    K keys beside longer ones lists all its keys"""
    D, H, d, K, S, T, dev = 3072, 4, 32, 32, len(lens), 4, "cuda"
    be = _be(dev)
    g = torch.Generator(device=dev).manual_seed(13)
    mk = lambda *s: torch.randn(*s, generator=g, device=dev) * 0.05
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D, device=dev), q_norm_bias=torch.zeros(D, device=dev),
              k_norm=torch.ones(d, device=dev), k_norm_bias=torch.zeros(d, device=dev), wq=mk(H * d, D), wk=mk(d, D), wts=mk(H, D))
    from kyojin_core.backends import tokidx_static as TS
    states_a, states_b = [], []
    for n0 in lens:
        pre = mk(n0, D)
        for states in (states_a, states_b):
            st = {"n": 0}
            TS.ensure(st, 256, d, torch.device(dev))
            be.token_indexer(pre, torch.arange(n0, device=dev), state=st, **kw)
            states.append(st)
    x = mk(S * T, D)
    pos = torch.tensor([n0 + t for n0 in lens for t in range(T)], device=dev)
    graph, stream = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    with torch.cuda.graph(graph, stream=stream):
        out = be.token_indexer_batch(x, pos, states=states_b, rows=T, **kw)
    assert out is not None and [a is None for a in out] == [n0 + T <= K for n0 in lens]
    for step in range(3):
        x.copy_(mk(S * T, D))
        pos.copy_(torch.tensor([n0 + step * T + t for n0 in lens for t in range(T)], device=dev))
        graph.replay()
        torch.cuda.synchronize()
        for i, n0 in enumerate(lens):
            states_a[i]["n"] = n0 + step * T
            a = be.token_indexer(x[i * T:(i + 1) * T], pos[i * T:(i + 1) * T], state=states_a[i], **kw)
            n = n0 + (step + 1) * T
            seen = torch.arange(n, device=dev)[None, :] <= pos[i * T:(i + 1) * T, None]
            fresh = out[i] and type(out[i]).of_ids(out[i].ids, out[i].n)          # idx / valid are cached on first read
            assert torch.equal(_dense(a, n)[..., :n].expand(T, -1) & seen, _dense(fresh, 256)[..., :n].expand(T, -1) & seen), f"lane {i} step {step}"
            ka, kb = states_a[i]["ikbuf"][:n], states_b[i]["ikbuf"][:n]
            assert torch.equal(ka, kb) if torch.version.hip else torch.allclose(ka, kb, rtol=1e-6, atol=1e-6 * float(ka.abs().max()))


def test_a_capture_takes_a_verify_of_several_sessions_up_to_the_kernels_rows(monkeypatch):
    """no GPU: the score kernel bounds the rows of one session, the tables of the top-K the rows of all"""
    from kyojin_core.backends import tokidx_static as TS
    asked = []
    monkeypatch.setattr(TS.KR, "indexes", lambda n_head, head_dim, K, rows: asked.append(rows) or rows <= 8)
    monkeypatch.setattr(TS.KR, "lib", lambda: (None, [8]))
    st = [{"ikbuf": None} for _ in range(4)]
    assert TS.KEYS.session_rows == 8
    assert TS.KEYS.captures(st, 16, 4, 32) and asked == [4]
    assert TS.KEYS.captures(st, 32, 4, 32)                            # 4 sessions x 8 rows: four tables
    assert TS.KEYS.captures(st * 2, 8 * TS.KR.TABLES, 4, 32)
    assert not TS.KEYS.captures(st * 4, 16 * 8, 4, 32)                # 16 sessions x 8 rows: more rows than the tables hold
    assert not TS.KEYS.captures([*st[:1], {}], 8, 4, 32)              # a growing store is not captured


def test_ik16_mirror_follows_append_rewind():
    """the fp16 key mirror is derived state: incremental on in-place appends, sliced on rewind, rebuilt on compaction / a foreign buffer."""
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.tokidx import append_keys, keys16
    o = get_ops("torch")
    from kyojin_core.spec.state_iface import TokenIndexKeys
    torch.manual_seed(0)
    k = torch.randn(12, 16)
    pos = torch.arange(12, dtype=torch.long)
    st = {"ik": k[:0], "ipos": pos[:0]}
    append_keys(o, st, k[:5], pos[:5])
    assert torch.equal(keys16(o, st), st["ik"].half())
    si = TokenIndexKeys()
    snap = si.snapshot(st)
    append_keys(o, st, k[5:9], pos[5:9])                                   # in-place growth of the same buffer: only the new rows converted
    assert torch.equal(keys16(o, st), st["ik"].half()) and st["_ik16"][1] == 9
    assert si.rewind(st, snap, 1) and st["ik"].shape[0] == 6
    assert torch.equal(keys16(o, st), st["ik"].half())
    append_keys(o, st, k[9:10], pos[9:10])
    assert torch.equal(keys16(o, st), st["ik"].half())
    si.reset(st)
    assert keys16(o, st).shape == (0, 16)


@gpu
def test_token_indexer_batch_not_eligible_falls_back():
    dev = "cuda"
    D, H, d, K = 3072, 4, 32, 16
    be = _be(dev)
    g = torch.Generator(device=dev).manual_seed(3)
    x = torch.randn(2, D, generator=g, device=dev)
    kw = dict(n_head=H, head_dim=d, top_k=K, eps=1e-6, q_norm=torch.ones(D, device=dev), q_norm_bias=torch.zeros(D, device=dev),
              k_norm=torch.ones(d, device=dev), k_norm_bias=torch.zeros(d, device=dev),
              wq=torch.randn(H * d, D, generator=g, device=dev), wk=torch.randn(d, D, generator=g, device=dev),
              wts=torch.randn(H, D, generator=g, device=dev))
    st = [{}, {}]
    pos = torch.tensor([0, 1], device=dev)
    assert be.token_indexer_batch(x, pos, states=st, rows=2, **kw) is None              # rows != 1: per-session loop
    assert be.token_indexer_batch(x[:1], pos[:1], states=st[:1], rows=1, **kw) is None   # one session: the plain path


@hip
@pytest.mark.parametrize("K", [512, 3072])
def test_dense_linear_row_bits_independent_of_row_count(K):
    """the batched hook runs self.linear on N stacked rows; a row's bits must not depend on how many rows are in the call (R15a)."""
    dev = "cuda"
    be = _be(dev)
    g = torch.Generator(device=dev).manual_seed(5 + K)
    for wd in (torch.bfloat16, torch.float32):
        w = torch.randn(64, K, generator=g, device=dev).to(wd)
        x = torch.randn(8, K, generator=g, device=dev) * 0.5
        y = be.linear(x, weight=w)
        y1 = be.linear(x[2:3].contiguous(), weight=w)
        assert torch.equal(y[2], y1[0]), f"{wd} K={K}: M=8 row 2 != M=1 row"


def test_a_rewind_copies_no_key_and_keeps_every_snapshot():
    """rows cut by a rejected draft are written over in the same buffer, their fp16 copy follows; rows a prefix snapshot views are never written"""
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.tokidx import append_keys, keys16
    from kyojin_core.spec.state_iface import TokenIndexKeys
    o, si = get_ops("torch"), TokenIndexKeys()
    k, pos = torch.randn(40, 16), torch.arange(40)
    st = {"ik": k[:0], "ipos": pos[:0]}
    append_keys(o, st, k[:10], pos[:10])
    keys16(o, st)
    append_keys(o, st, k[10:14], pos[10:14])
    buf, buf16 = st["_ikbuf"], keys16(o, st)
    assert si.rewind(st, {"n": 10}, 1)
    append_keys(o, st, k[20:23], pos[11:14])
    assert st["_ikbuf"] is buf and keys16(o, st).data_ptr() == buf16.data_ptr()
    assert torch.equal(st["ik"], torch.cat([k[:11], k[20:23]])) and torch.equal(keys16(o, st), st["ik"].half())
    snap = si.prefix_snapshot(st)
    kept = snap["ik"].clone()
    append_keys(o, st, k[23:25], pos[14:16])
    assert si.rewind(st, {"n": 14}, 0)
    append_keys(o, st, k[30:31], pos[14:15])                          # above the snapshot: in place
    assert st["_ikbuf"] is buf and torch.equal(snap["ik"], kept)
    assert si.rewind(st, {"n": 12}, 0)
    append_keys(o, st, k[31:33], pos[12:14])                          # inside the snapshot: a fresh buffer
    assert st["_ikbuf"] is not buf and torch.equal(snap["ik"], kept)
    assert torch.equal(st["ik"], torch.cat([kept[:12], k[31:33]])) and torch.equal(keys16(o, st), st["ik"].half())
    assert si.prefix_restore(st, snap)
    append_keys(o, st, k[33:34], pos[14:15])
    assert torch.equal(snap["ik"], kept) and torch.equal(keys16(o, st), torch.cat([kept, k[33:34]]).half())
