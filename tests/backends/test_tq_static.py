"""kv/tq_static: the TurboQuant static KV store (KYOJIN_TQ) of the torch GQA attentions vs the numpy reference of the shared format
(kv/tq_format.attn_tq_decode_ref over make_cache of the same raw K / V). CPU: torch fallback op; CUDA: the native op."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_tq import TorchTq  # noqa: E402
from kyojin_core.kv import tq_format as F  # noqa: E402
from kyojin_core.kv import tq_static as TQ  # noqa: E402
from kyojin_core.kv import tq_torch as TT  # noqa: E402

DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
HQ, HK, D = 8, 2, 128
CFG = (6, 6, 4, 32)                    # kbits, vbits, sink, window (small window so the pool path is exercised)


def _op(*a, **k):
    return TorchTq().attn_tq_decode(*a, **k)


def _seq(L, seed=0):
    g = np.random.default_rng(seed)
    q = g.standard_normal((L, HQ, D)).astype(np.float32)
    k = g.standard_normal((L, HK, D)).astype(np.float32)
    v = g.standard_normal((L, HK, D)).astype(np.float32)
    return q, k, v


def _ref_rows(q, k, v, L, T):
    """reference output of query rows [L - T, L) over keys [0, L): [T, HQ*D]"""
    kp, vp, sink, ring = F.make_cache(k[:L].transpose(1, 0, 2)[None], v[:L].transpose(1, 0, 2)[None], kbits=CFG[0], vbits=CFG[1], sink_n=CFG[2],
                                      window=CFG[3], margin=TQ.margin())
    qq = q[L - T:L].transpose(1, 0, 2)[None]
    o = F.attn_tq_decode_ref(qq, kp, vp, sink, ring, length=L, scale=D ** -0.5, window=CFG[3], sink_n=CFG[2], kbits=CFG[0], vbits=CFG[1])
    return np.asarray(o, np.float32)[0].transpose(1, 0, 2).reshape(T, HQ * D)


def _run(st, q, k, v, n0, T, dev):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a[n0:n0 + T].reshape(T, -1))).to(dev)
    o = TQ.attend(st, t(q), t(k), t(v), n0, n_head=HQ, n_kv=HK, head_dim=D, op=_op)
    st["n"] = n0 + T
    return o.cpu().numpy()


def _close(o, r):
    assert np.abs(o - r).max() / np.abs(r).max() <= 4e-3
    cos = (o * r).sum(-1) / (np.linalg.norm(o, axis=-1) * np.linalg.norm(r, axis=-1))
    assert cos.min() >= 0.9999


def _state(dev, cap=64):
    st = {}
    TQ.alloc(st, cap, HK, D, CFG, torch.device(dev))
    return st


@pytest.mark.parametrize("dev", DEVS)
def test_prefill_chunks_then_decode_match_reference(dev):
    q, k, v = _seq(220)
    st = _state(dev)
    _run(st, q, k, v, 0, 100, dev)
    o = _run(st, q, k, v, 100, 100, dev)                   # second chunk: past keys from the pool / sink / ring, the store grows past cap 64 -> 256
    r = _ref_rows(q, k, v, 200, 8)                         # last 8 rows; prefill reads its own chunk at fp16 (finer than the decode rule): TQ-error close
    assert np.abs(o[-8:] - r).max() / np.abs(r).max() <= 3e-2
    _close(o[:1], _ref_rows(q, k, v, 101, 1))             # first row: its window keys (sink + ring of the previous chunk) are fp16 exactly like the decode rule
    for n in range(200, 210):
        _close(_run(st, q, k, v, n, 1, dev), _ref_rows(q, k, v, n + 1, 1))
    _close(_run(st, q, k, v, 210, 5, dev), _ref_rows(q, k, v, 215, 5))          # verify rows


@pytest.mark.parametrize("dev", DEVS)
def test_verify_rewind_then_decode(dev):
    q, k, v = _seq(260, 1)
    st = _state(dev)
    _run(st, q, k, v, 0, 150, dev)
    g = np.random.default_rng(9)
    junk = [x.copy() for x in (q, k, v)]
    for x in junk:
        x[150:158] = g.standard_normal(x[150:158].shape)                  # drafted rows that get rejected
    _run(st, *junk, 150, 8, dev)
    st["n"] = 150                                                          # rewind: keep none of the drafted rows (spec rewind = n moves back)
    _run(st, q, k, v, 150, 1, dev)
    for n in range(151, 160):
        _close(_run(st, q, k, v, n, 1, dev), _ref_rows(q, k, v, n + 1, 1))


@pytest.mark.parametrize("dev", DEVS)
def test_deep_rewind_refills_ring(dev):
    """prefix reuse: n moves back far more than the margin; the overwritten ring rows come back from the pool (TQ precision, not fp16)"""
    q, k, v = _seq(400, 2)
    st = _state(dev)
    _run(st, q, k, v, 0, 120, dev)
    _run(st, q, k, v, 120, 250, dev)                     # writes up to 370: the ring slots of positions < 370 - NRm are gone
    st["n"] = 120
    _run(st, q, k, v, 120, 1, dev)
    o = _run(st, q, k, v, 121, 1, dev)
    r = _ref_rows(q, k, v, 122, 1)
    rel = np.abs(o - r).max() / np.abs(r).max()
    assert rel <= 3e-2                                     # window rows [122 - 32, 122) come from the pool dequant (6 bit), not fp16


def test_config_parse(monkeypatch):
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:256")
    assert TQ.config() == (6, 6, 4, 256)
    for off in ("", "0", "off"):
        monkeypatch.setenv("KYOJIN_TQ", off)
        assert TQ.config() is None
    monkeypatch.setenv("KYOJIN_TQ", "6:6")
    with pytest.raises(ValueError):
        TQ.config()


def test_supported():
    assert TQ.supported(24, 4, 256, (6, 6, 4, 256))
    assert not TQ.supported(24, 4, 96, (6, 6, 4, 256))
    assert not TQ.supported(64, 2, 128, (6, 6, 4, 256))                  # 32 heads per kv head: group > 16
    assert not TQ.supported(24, 4, 256, None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture")
@pytest.mark.parametrize("kb,vb", [(6, 6), (3, 3), (2, 2), (2, 4)])
@pytest.mark.parametrize("T", [1, 4])
def test_captured_decode_replays_match_reference(T, kb, vb, monkeypatch):
    """one CUDA graph of the device-length step (positions + length read on the device), replayed over growing lengths, equals the reference"""
    pytest.importorskip("triton")
    monkeypatch.setitem(globals(), "CFG", (kb, vb, *CFG[2:]))
    dev = "cuda"
    q, k, v = _seq(260, 3)
    st = _state(dev, cap=512)
    _run(st, q, k, v, 0, 150, dev)
    pos = torch.zeros(T, dtype=torch.long, device=dev)
    qb, kb_, vb_ = (torch.zeros(T, HQ * D, device=dev), torch.zeros(T, HK * D, device=dev), torch.zeros(T, HK * D, device=dev))
    def feed(n0):
        pos.copy_(torch.arange(n0, n0 + T, device=dev))
        for buf, a in ((qb, q), (kb_, k), (vb_, v)):
            buf.copy_(torch.from_numpy(np.ascontiguousarray(a[n0:n0 + T].reshape(T, -1))).to(dev))
    feed(150)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        TQ.attend(st, qb, kb_, vb_, 150, n_head=HQ, n_kv=HK, head_dim=D, op=_op, pos=pos)        # warm-up (Triton compile) outside the capture
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = TQ.attend(st, qb, kb_, vb_, 150, n_head=HQ, n_kv=HK, head_dim=D, op=_op, pos=pos)
    n = 150
    for _ in range(12):
        feed(n)
        g.replay()
        torch.cuda.synchronize()
        _close(out.cpu().numpy(), _ref_rows(q, k, v, n + T, T))
        n += T


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_device_path_is_taken_on_cuda(monkeypatch):
    called = []
    from kyojin_core.engine import tq_store as S
    real = S.device_rows
    monkeypatch.setattr(S, "device_rows", lambda *a, **k: called.append(1) or real(*a, **k))       # the store's device-position path
    q, k, v = _seq(40, 4)
    st = _state("cuda")
    _run(st, q, k, v, 0, 30, "cuda")
    _run(st, q, k, v, 30, 1, "cuda")
    assert called
    monkeypatch.setattr(TQ, "dev_enabled", lambda *a: False)
    called.clear()
    _run(st, q, k, v, 31, 1, "cuda")
    assert not called


def test_prefix_snapshot_restore_and_clone():
    """prefix reuse on a TQ store: snapshot = n, restore / clone move n back and the next call refills the overwritten ring slots from the pool"""
    from kyojin_core.spec import state_iface as SI
    q, k, v = _seq(700, 9)
    st = _state("cpu")
    _run(st, q, k, v, 0, 400, "cpu")
    sn = SI.snapshot_prefix({"a": st})
    assert sn is not None and SI.prefix_rewinds_anywhere({"a": st}) is True
    _run(st, q, k, v, 400, 300, "cpu")                                  # far past the ring (NRm rows)
    dst = {}
    assert SI.clone_prefix({"a": st}, {"a": dst}, 400, src_pos=700)
    assert SI.restore_prefix({"a": st}, sn) and st["n"] == 400
    r = _ref_rows(q, k, v, 401, 1)
    for s_ in (st, dst):
        o = _run(s_, q, k, v, 400, 1, "cpu")
        assert np.abs(o - r).max() / np.abs(r).max() <= 3e-2           # window rows refilled from the pool dequant (6 bit), as test_deep_rewind_refills_ring


def test_batch_spec_margin_is_larger_with_tq(monkeypatch):
    from kyojin_core.spec import batch_spec as BS
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    assert BS._margin_gib() == 1.0 and BS._margin_gib(0.75) == 0.75
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:256")
    assert BS._margin_gib() == 2.0 and BS._margin_gib(0.75) == 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / HIP")
@pytest.mark.parametrize("D,kb,vb", [(64, 4, 4), (128, 6, 4), (128, 5, 5), (256, 6, 6), (64, 2, 2), (128, 3, 3), (256, 2, 6)])
def test_fused_write_matches_torch_write(D, kb, vb):
    """tq_attn.write (raw rows -> rotation + quantize + pack + pool / sink / ring stores in one kernel) == rotation GEMM + tq_write +
    index_copy of _write_dev: same words (but a rare midpoint tie), scales, sink and ring rows; junk sink row past the sink only"""
    from kyojin_core.backends.torch_kv import tq_attn as TK
    if not TK.widths_ok(D, kb, vb):
        pytest.skip("no native TQ kernels for these code widths in this ext build")
    dev, n_kv, T = "cuda", 3, 4
    g = torch.Generator().manual_seed(D + kb)
    sts = []
    for _ in range(2):
        st = {}
        TQ.alloc(st, 64, n_kv, D, (kb, vb, 4, 8), dev)
        sts.append(st)
    R = TT.rot_matrix(D, torch.device(dev))
    for n0 in (0, 2, 9, 30):
        k = (torch.randn(T, n_kv * D, generator=g) * 3).half().to(dev)
        v = torch.randn(T, n_kv * D, generator=g).half().to(dev)
        p = torch.arange(n0, n0 + T, device=dev)
        TK.write(sts[0], k, v, p, n_kv, D)
        TQ._write_dev(sts[1], *TQ._rot(k, v, n_kv, D, R), p)
    torch.cuda.synchronize()
    a, b = sts
    for c in "kv":
        wa, wb = a[f"tq_{c}w"], b[f"tq_{c}w"]
        assert (wa != wb).float().mean().item() < 2e-3, c                     # a midpoint tie may flip one code (one or two words)
        assert torch.allclose(a[f"tq_{c}s"].float(), b[f"tq_{c}s"].float(), rtol=2e-3, atol=0), c
        for buf, n in ((f"tq_s{c}", 4), (f"tq_r{c}", None)):           # sink rows [0, 4) only: the junk row 4 takes every write past the sink, any order
            x, y = a[buf][0, :, :n].float(), b[buf][0, :, :n].float()
            assert ((x - y).abs() <= 2e-3 * y.abs() + 1e-4).all().item(), buf   # one fp16 rounding of an fp32 rotation summed in another order
    assert a["tq_kw"][0, :, 34:].abs().sum().item() == 0                     # rows never written stay zero


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA / HIP")
def test_fused_write_is_taken(monkeypatch):
    from kyojin_core.backends.torch_kv import tq_attn as TK
    called = []
    real = TK.write
    monkeypatch.setattr(TK, "write", lambda *a, **k: called.append(1) or real(*a, **k))
    q, k, v = _seq(40, 4)
    st = _state("cuda")
    _run(st, q, k, v, 0, 30, "cuda")                                    # prefill: torch write
    assert not called
    _close(_run(st, q, k, v, 30, 1, "cuda"), _ref_rows(q, k, v, 31, 1))   # decode row: fused write
    assert called


@pytest.mark.parametrize("dev", DEVS)
def test_chunked_prefill_matches_one_shot(dev, monkeypatch):
    q, k, v = _seq(900, 3)
    outs = []
    for chunked in (False, True):
        monkeypatch.setattr(TQ, "CHUNK_MIN", 0 if chunked else 1000000)
        monkeypatch.setattr(TQ, "CHUNK_BYTES", 0)                          # 256-row key chunks
        st = _state(dev)
        _run(st, q, k, v, 0, 400, dev)
        outs.append(_run(st, q, k, v, 400, 300, dev))                    # past 400 rows: 2 chunks (sink + ring + pool rows)
        outs.append(_run(st, q, k, v, 700, 200, dev))
    assert np.abs(outs[0] - outs[2]).max() <= 2e-2 * np.abs(outs[0]).max()
    assert np.abs(outs[1] - outs[3]).max() <= 2e-2 * np.abs(outs[1]).max()


def test_reserve_rows_presizes_pool():
    TQ.reserve_rows(5000)
    try:
        st = {}
        TQ.alloc(st, TQ.initial_cap(10), HK, D, CFG, torch.device("cpu"))
        assert st["tq_kw"].shape[2] >= 5000
    finally:
        TQ.reserve_rows(0)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kb,vb", [(2, 2), (3, 3), (3, 6), (6, 2)])
def test_low_widths_match_the_reference(dev, kb, vb):
    """2 / 3 bit codes: the native kernels take them where the ext is built, the shared score path elsewhere (the old kernel raised IndexError)"""
    from kyojin_core.backends.torch_kv import tq_attn as TK
    assert TQ.dev_enabled(D, kb, vb) == (TK.ext() is not None)
    L, g = 100, np.random.default_rng(kb * 10 + vb)
    k, v = (g.standard_normal((1, HK, L, D)).astype(np.float32) for _ in range(2))
    up = lambda xs: tuple(torch.from_numpy(np.ascontiguousarray(x.view(np.int32) if x.dtype == np.uint32 else x)).to(dev) for x in xs)
    kp, vp, sink, ring = F.make_cache(k, v, kbits=kb, vbits=vb, sink_n=4, window=32)
    kw = dict(length=L, scale=D ** -0.5, window=32, sink_n=4, kbits=kb, vbits=vb)
    for T in (1, 4):
        q = g.standard_normal((1, HQ, T, D)).astype(np.float32)
        got = _op(torch.from_numpy(q).to(dev), up(kp), up(vp), up(sink), up(ring), **kw)
        _close(got.float().cpu().numpy(), np.asarray(F.attn_tq_decode_ref(q, kp, vp, sink, ring, **kw), np.float32))
