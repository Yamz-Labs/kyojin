# SPDX-License-Identifier: MIT
"""rocm/kernels/mla_dec_wmma: split-K full-context MLA decode on the gfx11 WMMA vs an fp64 reference (T rows, heads, latent / rope
widths, cache dtypes, sinks, idle splits at short contexts, rows past pos never read), refusals, and the kpool_triton entry points
(mla_full_decode / _multi) with the kernel and with their Triton fallback, and the one-shot not-applicable log. Block-selected (DSA
top-k) variant: selected blocks + the current partial block vs an fp64 reference with every other row NaN, mla_sparse_decode
with the kernel and their Triton fallback, graph replay after in-place selection / position updates. q8 latent store (int8 codes + fp16
scale per 64-value group): read in place vs the reference on the dequantised rows (unread rows carry a NaN scale), and vs the Triton Q8 path."""
import math

import pytest

torch = pytest.importorskip("torch")

_HIP = torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))


def _mw():
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW
    return MW if MW._lib() is not None else None


def _need():
    if _mw() is None:
        pytest.skip("mla_dec_wmma library not available")
    return _mw()


def _ref(q, k, pos, scale, da, sinks=None):
    outs = []
    for t in range(q.shape[0]):
        hi = int(pos[t]) + 1
        s = q[t].double() @ k[:hi].double().t() * scale
        if sinks is not None:
            s = torch.cat([s, sinks.double()[:, None]], 1)
        outs.append(torch.softmax(s, -1)[:, :hi] @ k[:hi, :da].double())
    return torch.stack(outs)


def _rel(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


def _case(T, H, da, dr, dt, ps, seed=0, pad=37):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = (torch.randn(max(ps) + 1 + pad, da + dr, device="cuda", generator=g) * 0.7).to(dt)
    k[max(ps) + 1:] = float("nan")
    q = (torch.randn(T, H, da + dr, device="cuda", generator=g) * 0.7).to(dt)
    return q, k, torch.tensor(ps, dtype=torch.int64, device="cuda")


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T,H,da,dr,dt,ps", [
    (1, 64, 512, 64, torch.bfloat16, [8191]), (1, 64, 512, 64, torch.bfloat16, [0]), (1, 64, 512, 64, torch.bfloat16, [100]),
    (3, 64, 512, 64, torch.bfloat16, [5000, 17, 300]), (1, 16, 512, 0, torch.bfloat16, [3000]), (1, 32, 512, 16, torch.float16, [4099]),
    (2, 48, 256, 128, torch.bfloat16, [2047, 999]), (1, 128, 512, 64, torch.bfloat16, [70000]), (1, 64, 512, 32, torch.float16, [40000])])
def test_vs_reference(T, H, da, dr, dt, ps):
    """bf16 caches within 3e-3 (P / V in fp16, the score exact), fp16 within 5e-4; NaN rows past pos never reach the result"""
    MW = _need()
    q, k, pos = _case(T, H, da, dr, dt, ps)
    sc = 1.0 / math.sqrt(192)
    sinks = torch.randn(H, device="cuda") if H == 48 else None
    o = MW.mla_decode(q, k, pos, sc, sinks, da)
    assert o is not None and o.shape == (T, H, da) and o.dtype == dt
    assert not torch.isnan(o).any()
    assert _rel(o, _ref(q, k, pos, sc, da, sinks)) < (3e-3 if dt == torch.bfloat16 else 5e-4)


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("sp,minch", [(1, 1), (7, 16), (160, 256), (3, 4096)])
def test_split_args(sp, minch):
    """any split count / smallest split gives the same result (idle splits skipped by the merge)"""
    MW = _need()
    q, k, pos = _case(1, 64, 512, 64, torch.bfloat16, [2500], seed=3)
    o = MW._decode(q, k, pos, 0.07, None, 512, sp, minch)
    assert _rel(o, _ref(q, k, pos, 0.07, 512)) < 3e-3


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_refusals():
    """shapes / dtypes outside the kernel return None (callers keep their path)"""
    MW = _need()
    q, k, pos = _case(1, 64, 512, 64, torch.bfloat16, [99])
    assert MW.mla_decode(q, k, pos, 0.1, None, 384) is None                       # latent width
    assert MW.mla_decode(q[:, :8], k, pos, 0.1, None, 512) is None                # heads % 16
    assert MW.mla_decode(q.half(), k, pos, 0.1, None, 512) is None                # q / cache dtype mismatch
    assert MW.mla_decode(q, k, pos.int(), 0.1, None, 512) is None                 # pos dtype
    assert MW.mla_decode(q.float(), k.float(), pos, 0.1, None, 512) is None       # fp32


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T", [1, 4])
def test_kpool_entry_and_fallback(monkeypatch, T):
    """mla_full_decode (T rows) takes the WMMA path and match the Triton path they keep when the kernel does not cover the call"""
    _need()
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW
    q, k, pos = _case(T, 64, 512, 64, torch.bfloat16, [4000 + 3 * t for t in range(T)], seed=5)
    k = torch.nan_to_num(k, nan=0.0)
    fn = KP.mla_full_decode
    calls = []
    real = MW.mla_decode
    monkeypatch.setattr(MW, "mla_decode", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    on = fn(q, k, pos, 0.05, None, 512)
    assert calls
    monkeypatch.setattr(MW, "mla_decode", lambda *a, **kw: None)
    off = fn(q, k, pos, 0.05, None, 512)
    ref = _ref(q, k, pos, 0.05, 512)
    assert _rel(on, ref) < 3e-3 and _rel(off, ref) < 3e-3
    assert _rel(on, off.double()) < 3e-3


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_not_applicable_logs_once(monkeypatch, capsys):
    """library / arch not applicable: one log line at load, every call returns None, kpool keeps the Triton path"""
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW
    monkeypatch.setattr(MW, "_LIB", [])
    from kyojin_core.backends.rocm import kernels

    def no_lib(*a, **k):
        raise OSError("test reason")

    monkeypatch.setattr(kernels, "so_path", no_lib)
    q, k, pos = _case(1, 64, 512, 64, torch.bfloat16, [300], seed=9)
    k = torch.nan_to_num(k, nan=0.0)
    assert MW.mla_decode(q, k, pos, 0.05, None, 512) is None
    assert MW.mla_decode(q, k, pos, 0.05, None, 512) is None
    o = KP.mla_full_decode(q, k, pos, 0.05, None, 512)
    assert _rel(o, _ref(q, k, pos, 0.05, 512)) < 3e-3
    assert capsys.readouterr().out.count("MLA full decode: Triton path (library unavailable (OSError: test reason))") == 1


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_graph_capture_follows_device_pos():
    """captured once, replayed at a later device pos: same result as an eager call at that pos (fixed grid, pos read on device)"""
    MW = _need()
    q, k, _ = _case(1, 64, 512, 64, torch.bfloat16, [6000], seed=7)
    k = torch.nan_to_num(k, nan=0.0)
    pos = torch.tensor([1000], dtype=torch.int64, device="cuda")
    MW.mla_decode(q, k, pos, 0.05, None, 512)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = MW.mla_decode(q, k, pos, 0.05, None, 512)
    pos.fill_(5999)
    g.replay()
    torch.cuda.synchronize()
    assert _rel(out, _ref(q, k, pos, 0.05, 512)) < 3e-3


def _tail0(p, kb, select_tail):
    if select_tail:
        return p - p % kb
    rem = (p + 1) % kb
    return p + 1 if rem == 0 else p + 1 - rem


def _sparse_ref(q, k, tp, vp, pos, kb, select_tail, scale, da, sinks=None):
    outs = []
    for t in range(q.shape[0]):
        p = int(pos[t])
        rows = [int(b) * kb + o for b, v in zip(tp[t].tolist(), vp[t].tolist()) if v for o in range(kb)]
        rows += list(range(_tail0(p, kb, select_tail), p + 1))
        kk = k[torch.tensor(rows, dtype=torch.long, device=k.device)].double()
        s = q[t].double() @ kk.t() * scale
        if sinks is not None:
            s = torch.cat([s, sinks.double()[:, None]], 1)
        outs.append(torch.softmax(s, -1)[:, :len(rows)] @ kk[:, :da])
    return torch.stack(outs)


def _sparse_case(T, H, da, dr, dt, kb, n_top, select_tail, ctx=6000, seed=0, nan=True):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = (torch.randn(ctx + 64, da + dr, device="cuda", generator=g) * 0.7).to(dt)
    q = (torch.randn(T, H, da + dr, device="cuda", generator=g) * 0.7).to(dt)
    pos = torch.tensor([ctx - 1 - 3 * t for t in range(T)], dtype=torch.int64, device="cuda")
    nb = (ctx - 3 * T) // kb - 1
    tp = torch.stack([torch.randperm(nb, device="cuda", generator=g)[:n_top] for _ in range(T)]).contiguous()
    vp = torch.rand(T, n_top, device="cuda", generator=g) > 0.1
    if nan:                                          # rows neither selected nor in the tail must never be read
        keep = torch.zeros(k.shape[0], dtype=torch.bool, device="cuda")
        for t in range(T):
            keep[(tp[t][:, None] * kb + torch.arange(kb, device="cuda")).reshape(-1)] = True
            keep[_tail0(int(pos[t]), kb, select_tail):int(pos[t]) + 1] = True
        k[~keep] = float("nan")
    return q, k, tp, vp, pos


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T,H,da,dr,dt,kb,n_top,st", [
    (1, 64, 512, 0, torch.bfloat16, 4, 512, True), (1, 32, 512, 64, torch.bfloat16, 4, 512, True), (4, 32, 512, 64, torch.bfloat16, 4, 512, True),
    (3, 64, 512, 0, torch.bfloat16, 4, 512, False), (2, 16, 256, 32, torch.float16, 1, 300, True), (1, 48, 512, 64, torch.bfloat16, 16, 64, False),
    (2, 32, 512, 128, torch.float16, 64, 20, True), (1, 64, 512, 64, torch.bfloat16, 4, 0, True)])
def test_sparse_vs_reference(T, H, da, dr, dt, kb, n_top, st):
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(T, H, da, dr, dt, kb, n_top, st)
    sinks = torch.randn(H, device="cuda") if H in (32, 48) else None
    o = MW.sparse_decode(q, k, tp, vp, pos, kb, st, 0.06, sinks, da)
    assert o is not None and o.shape == (T, H, da) and not torch.isnan(o).any()
    assert _rel(o, _sparse_ref(q, k, tp, vp, pos, kb, st, 0.06, da, sinks)) < (3e-3 if dt == torch.bfloat16 else 5e-4)


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("sp,minch", [(1, 16), (5, 16), (33, 64), (300, 16)])
def test_sparse_split_args(sp, minch):
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(2, 32, 512, 64, torch.bfloat16, 4, 512, True, seed=4)
    o = MW._sparse(q, k, tp, vp, pos, 4, True, 0.06, None, 512, sp, minch)
    assert _rel(o, _sparse_ref(q, k, tp, vp, pos, 4, True, 0.06, 512)) < 3e-3


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T", [2, 4, 8])
def test_sparse_verify_rows_match_one_row(T):
    """a verify call of up to ROW_EXACT_MAX_T rows: every row is bitwise the same row decoded alone (same key splits as T = 1)"""
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(T, 64, 512, 64, torch.bfloat16, 4, 512, True, seed=6, nan=False)
    o = MW.sparse_decode(q, k, tp, vp, pos, 4, True, 0.06, None, 512)
    for t in range(T):
        o1 = MW.sparse_decode(q[t:t + 1].contiguous(), k, tp[t:t + 1].contiguous(), vp[t:t + 1].contiguous(), pos[t:t + 1].contiguous(), 4, True, 0.06, None, 512)
        assert torch.equal(o[t], o1[0]), t


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_sparse_refusals():
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(1, 32, 512, 64, torch.bfloat16, 4, 64, True, nan=False)
    assert MW.sparse_decode(q, k, tp.int(), vp, pos, 4, True, 0.1, None, 512) is None       # block ids int64 only
    assert MW.sparse_decode(q, k, tp, vp, pos, 3, True, 0.1, None, 512) is None             # block size power of two
    assert MW.sparse_decode(q, k, tp, vp, pos, 128, True, 0.1, None, 512) is None           # block size <= 64
    assert MW.sparse_decode(q, k, tp[:, ::2], vp[:, ::2], pos, 4, True, 0.1, None, 512) is None   # strided selection


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T", [1, 3])
def test_kpool_sparse_entry_and_fallback(monkeypatch, T):
    """mla_sparse_decode (T = 1 and T > 1) takes the WMMA path and match their Triton path"""
    _need()
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW
    q, k, tp, vp, pos = _sparse_case(T, 32, 512, 64, torch.bfloat16, 4, 512, True, seed=6, nan=False)
    sinks = torch.randn(32, device="cuda")

    def run():
        return KP.mla_sparse_decode(q, k, tp, vp, pos, 4, True, 0.06, sinks, 512)
    calls = []
    real = MW.sparse_decode
    monkeypatch.setattr(MW, "sparse_decode", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    on = run()
    assert calls
    monkeypatch.setattr(MW, "sparse_decode", lambda *a, **kw: None)
    off = run()
    ref = _sparse_ref(q, k, tp, vp, pos, 4, True, 0.06, 512, sinks)
    assert _rel(on, ref) < 3e-3 and _rel(off, ref) < 3e-3


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_sparse_graph_replay_follows_selection():
    """captured once; selection, validity and positions updated in place -> replay equals the reference at the new values"""
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(2, 32, 512, 64, torch.bfloat16, 4, 512, True, seed=8, nan=False)
    q2, _, tp2, vp2, _ = _sparse_case(2, 32, 512, 64, torch.bfloat16, 4, 512, True, seed=9, nan=False)
    MW.sparse_decode(q, k, tp, vp, pos, 4, True, 0.06, None, 512)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = MW.sparse_decode(q, k, tp, vp, pos, 4, True, 0.06, None, 512)
    q.copy_(q2); tp.copy_(tp2); vp.copy_(vp2); pos.sub_(1001)
    g.replay()
    torch.cuda.synchronize()
    assert _rel(out, _sparse_ref(q, k, tp, vp, pos, 4, True, 0.06, 512)) < 3e-3


def _q8(k, da):
    """the q8 store of rows k [N, DA + DR] (kv/mla_q8 layout): codes int8, scales fp16 [N, DA / 64 + (DR > 0)], dequantised rows in fp32"""
    n, d = k.shape
    grp = torch.tensor([min(j, da) // 64 for j in range(d)], device=k.device)
    ng = da // 64 + (1 if d > da else 0)
    kf = torch.nan_to_num(k.float(), nan=0.0)
    amax = torch.zeros(n, ng, device=k.device).scatter_reduce(1, grp.expand(n, -1), kf.abs(), "amax")
    ks = (amax / 127.0).clamp_min(1e-6).half()
    codes = torch.round(kf / ks.float()[:, grp]).clamp(-127, 127).to(torch.int8)
    return codes, ks, grp


def _deq(codes, ks, grp, dt):
    return (codes.float() * ks.float()[:, grp]).to(dt)


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T,H,da,dr,dt,kb,n_top,st", [
    (1, 64, 512, 0, torch.bfloat16, 4, 512, True), (4, 32, 512, 64, torch.bfloat16, 4, 512, True), (2, 16, 256, 128, torch.float16, 16, 40, False),
    (1, 32, 512, 64, torch.float16, 1, 300, True)])
def test_sparse_q8_vs_reference(T, H, da, dr, dt, kb, n_top, st):
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(T, H, da, dr, dt, kb, n_top, st, seed=11)
    codes, ks, grp = _q8(k, da)
    ks[torch.isnan(k).any(1)] = float("nan")         # rows neither selected nor in the tail: a NaN scale, never read
    sinks = torch.randn(H, device="cuda") if H == 32 else None
    o = MW.sparse_decode(q, codes, tp, vp, pos, kb, st, 0.06, sinks, da, ks=ks)
    assert o is not None and not torch.isnan(o).any()
    assert _rel(o, _sparse_ref(q, _deq(codes, ks, grp, dt), tp, vp, pos, kb, st, 0.06, da, sinks)) < (3e-3 if dt == torch.bfloat16 else 5e-4)


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T,H,da,dr,dt,ps", [(1, 64, 512, 64, torch.bfloat16, [8191]), (3, 16, 512, 0, torch.float16, [3000, 5, 77])])
def test_full_q8_vs_reference(T, H, da, dr, dt, ps):
    MW = _need()
    q, k, pos = _case(T, H, da, dr, dt, ps, seed=12)
    codes, ks, grp = _q8(k, da)
    ks[max(ps) + 1:] = float("nan")
    o = MW.mla_decode(q, codes, pos, 0.05, None, da, ks=ks)
    assert o is not None and not torch.isnan(o).any()
    assert _rel(o, _ref(q, _deq(codes, ks, grp, dt), pos, 0.05, da)) < (3e-3 if dt == torch.bfloat16 else 5e-4)


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_q8_refusals():
    MW = _need()
    q, k, tp, vp, pos = _sparse_case(1, 32, 512, 64, torch.bfloat16, 4, 64, True, nan=False)
    codes, ks, _ = _q8(k, 512)
    assert MW.sparse_decode(q, codes, tp, vp, pos, 4, True, 0.1, None, 512) is None                  # int8 cache without scales
    assert MW.sparse_decode(q, codes, tp, vp, pos, 4, True, 0.1, None, 512, ks=ks[:, :8]) is None    # scale groups != DA / 64 + 1
    assert MW.sparse_decode(q, codes, tp, vp, pos, 4, True, 0.1, None, 512, ks=ks.float()) is None   # fp16 scales only
    q2, k2, tp2, vp2, pos2 = _sparse_case(1, 32, 512, 32, torch.bfloat16, 4, 64, True, nan=False)
    c2, ks2, _ = _q8(k2, 512)
    assert MW.sparse_decode(q2, c2, tp2, vp2, pos2, 4, True, 0.1, None, 512, ks=ks2) is None         # q8 rope tail is 64 or 128 values


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("T", [1, 3])
def test_kpool_sparse_q8_in_place(monkeypatch, T):
    """mla_sparse_decode on a q8 store take the WMMA path and match the Triton Q8 kernels"""
    _need()
    from kyojin_core.backends import kpool_triton as KP
    from kyojin_core.backends.rocm.kernels import mla_dec_wmma as MW
    q, k, tp, vp, pos = _sparse_case(T, 64, 512, 0, torch.bfloat16, 4, 512, True, seed=13, nan=False)
    codes, ks, grp = _q8(k, 512)

    def run():
        return KP.mla_sparse_decode(q, codes, tp, vp, pos, 4, True, 0.06, None, 512, ks=ks)
    calls = []
    real = MW.sparse_decode
    monkeypatch.setattr(MW, "sparse_decode", lambda *a, **kw: calls.append(1) or real(*a, **kw))
    on = run()
    assert calls
    monkeypatch.setattr(MW, "sparse_decode", lambda *a, **kw: None)
    off = run()
    ref = _sparse_ref(q, _deq(codes, ks, grp, torch.bfloat16), tp, vp, pos, 4, True, 0.06, 512)
    assert _rel(on, ref) < 3e-3 and _rel(off, ref) < 3e-3
