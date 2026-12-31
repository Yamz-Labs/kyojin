"""kv/qc_sparse (Triton, the packed twin of the fp16 QSA sparse decode + the prefill dequant) against kv/qc_rows' torch path on the same
packed store: decode T = 1 and verify T = 4 over random block selections + the tail block, head dims 128 / 256, 2 and 8 kv heads; the dequant
kernel against dequant_rows. CPU part: the selection unpacking (sel_args) and the coverage gate."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")                       # kpool_triton imports triton at module level: the whole file needs it (CUDA / ROCm hosts)
from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402
from kyojin_core.kv import qc_rows, qc_sparse, qc_static as QC  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available() or not qc_sparse.HAVE, reason="needs a CUDA / ROCm device and triton")


def _allow(T, n_top, n0, k, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.arange(n0, n0 + T, dtype=torch.long)
    tail0 = int(pos[0]) - int(pos[0]) % k
    top = torch.stack([torch.randperm(tail0 // k, generator=g)[:n_top] for _ in range(T)])
    valid = torch.rand(T, n_top, generator=g) > 0.1
    return PoolRows(top_p=top.to(dev), valid_p=valid.to(dev), pos=pos.to(dev), k=k, select_tail=True)


def test_sel_args_shapes():
    a = _allow(1, 8, 100, 4, "cpu")
    tp, vp, pa, k, st = qc_sparse.sel_args(a, 1)
    assert tp.shape == (1, 8) and vp.shape == (1, 8) and pa.shape == (1,) and k == 4 and st
    rows = [PoolRows(top_p=a.top_p, valid_p=a.valid_p, pos=a.pos.reshape(-1)[:1] + i, k=4, select_tail=True) for i in range(3)]
    tp, vp, pa, k, _ = qc_sparse.sel_args(rows, 3)
    assert tp.shape == (3, 8) and pa.tolist() == [100, 101, 102]
    assert qc_sparse.sel_args(torch.ones(1, 10, dtype=torch.bool), 1) is None
    assert qc_sparse.sel_args(rows, 2) is None                         # a list must hold one selection per row


def test_covers_needs_gpu_and_packed_state():
    st = {"_kvfmt": (4, 4)}
    assert not qc_sparse.covers(st, 24, 2, 256, 4, "cpu")
    assert not qc_sparse.covers({}, 24, 2, 256, 4, "cuda")
    assert not qc_sparse.covers(st, 24, 2, 256, 3, "cuda")            # blocks of a non power-of-two size


def _state(nkv, hd, n, kb, vb, seed=0):
    torch.manual_seed(seed)
    st = {}
    QC.alloc(st, n + 64, nkv, hd, kb, vb, "cuda")
    QC.write(st, torch.randn(n, nkv * hd, device="cuda").half() * 2, torch.randn(n, nkv * hd, device="cuda").half(), 0, n_kv=nkv, head_dim=hd)
    return st


@gpu
@pytest.mark.parametrize("nh,nkv,hd", [(24, 2, 256), (32, 8, 128)])
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("bits", [(4, 4), (8, 4)])
def test_sparse_decode_matches_torch_path(monkeypatch, nh, nkv, hd, T, bits):
    n0 = 3001
    st = _state(nkv, hd, n0 + T, *bits)
    q = torch.randn(T, nh * hd, device="cuda")
    allow = _allow(T, 64, n0, 4, "cuda")
    fast = qc_rows.attend_sel(st, q, n0, allow, n_head=nh, n_kv=nkv, head_dim=hd)
    monkeypatch.setattr(qc_sparse, "covers", lambda *a, **k: False)
    ref = qc_rows.attend_sel(st, q, n0, allow, n_head=nh, n_kv=nkv, head_dim=hd)
    torch.cuda.synchronize()
    err = float((fast - ref).abs().max())
    assert err < 2e-2 * max(1.0, float(ref.abs().max())), err


@gpu
@pytest.mark.parametrize("nkv,hd,bits", [(2, 256, 4), (8, 128, 4), (2, 256, 8)])
def test_dequant_matches_dequant_rows(nkv, hd, bits):
    n = 777
    st = _state(nkv, hd, n, bits, bits)
    K, V = qc_sparse.dequant(st, n, n_kv=nkv, head_dim=hd)
    rk = qc_rows.dequant_rows(st["kk"][0, :n], st["sk"][0, :n], bits).reshape(n, nkv, hd).transpose(0, 1)
    rv = qc_rows.dequant_rows(st["vv"][0, :n], st["sv"][0, :n], bits).reshape(n, nkv, hd).transpose(0, 1)
    assert K.shape == (nkv, n, hd) and K.dtype == torch.float16
    assert float((K.float() - rk).abs().max()) < 1e-2 * float(rk.abs().max())
    assert float((V.float() - rv).abs().max()) < 1e-2 * float(rv.abs().max())


@gpu
@pytest.mark.parametrize("T", [1, 4])
@pytest.mark.parametrize("n0", [100, 3000])
def test_relbias_split_qc_matches_fp16_flash(T, n0):
    """attn_relbias_sink_pf.attn_static_qc (global relbias + sink layer, packed store, gated and not) == the fp16 flash kernel over the same
    dequantised rows"""
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as R
    nh, nkv, hd, ext = 24, 8, 128, 1024
    st = _state(nkv, hd, n0 + T, 4, 4, seed=1)
    q = torch.randn(T, nh, hd, device="cuda")
    tab = torch.randn(T, nh, ext, device="cuda") * 0.5
    sinks = torch.randn(T, nh, device="cuda")
    pos = torch.arange(n0, n0 + T, device="cuda")
    out = R.attn_static_qc(q, st, tab, sinks, pos, ext)
    K, V = qc_sparse.dequant(st, n0 + T, n_kv=nkv, head_dim=hd)
    ref = R.attn_prefill(q.half(), K, V, tab.half(), sinks.float(), n0, 0, False, 0, ext)
    torch.cuda.synchronize()
    err = float((out - ref.float()).abs().max())
    assert err < 2e-2, err
    gate = torch.randn(T, nh * hd, device="cuda")
    og = R.attn_static_qc(q, st, tab, sinks, pos, ext, gate=gate)
    assert float((og.reshape(T, -1) - ref.float().reshape(T, -1) * torch.sigmoid(gate)).abs().max()) < 2e-2


@gpu
def test_attend_packed_prefill_then_decode(monkeypatch):
    """attn_relbias_sink_pf.attend_packed (the op both backends call): a fresh state is allocated packed, prefill rows == the fp16 flash
    kernel over the dequantised rows, then a gated T = 1 decode step == the same kernel gated; n follows"""
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as R
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    nh, nkv, hd, ext, T = 24, 8, 128, 1024, 300
    torch.manual_seed(2)
    st = {}
    q, k, v = (torch.randn(T + 1, n * hd, device="cuda") for n in (nh, nkv, nkv))
    tab = torch.randn(T + 1, nh, ext, device="cuda") * 0.5
    sinks = torch.randn(T + 1, nh, device="cuda")
    o = QC.attend_relbias(R, q[:T], k[:T], v[:T], tab[:T], sinks[:T], torch.arange(T, device="cuda"), n_head=nh, n_kv=nkv, head_dim=hd, ext=ext, state=st)
    assert QC.is_packed(st) and st["n"] == T
    K, V = qc_sparse.dequant(st, T, n_kv=nkv, head_dim=hd)
    ref = R.attn_prefill(q[:T].reshape(T, nh, hd).half(), K, V, tab[:T], sinks[:T].float(), 0, 0, False, 0, ext).reshape(T, -1)
    assert float((o - ref).abs().max()) < 2e-2
    gate = torch.randn(1, nh * hd, device="cuda")
    od = QC.attend_relbias(R, q[T:], k[T:], v[T:], tab[T:], sinks[T:], torch.tensor([T], device="cuda"), n_head=nh, n_kv=nkv, head_dim=hd, ext=ext,
                         state=st, gate=gate)
    assert st["n"] == T + 1
    K, V = qc_sparse.dequant(st, T + 1, n_kv=nkv, head_dim=hd)
    rd = R.attn_prefill(q[T:].reshape(1, nh, hd).half(), K, V, tab[T:], sinks[T:].float(), T, 0, False, 0, ext).reshape(1, -1)
    assert float((od - rd * torch.sigmoid(gate)).abs().max()) < 2e-2


@gpu
def test_rocm_backend_global_layer_packs(monkeypatch):
    """the torch-ROCm backend's attn_gqa_bias_sink: a global layer goes packed under KYOJIN_KV_BITS (8,8 ~ fp16), a windowed one stays fp16"""
    try:
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        be = TorchRocmBackend("cuda")
    except Exception as e:                                                # noqa: BLE001
        pytest.skip(f"no torch-ROCm backend here: {e}")
    nh, nkv, hd, ext, T = 24, 8, 128, 1024, 200
    torch.manual_seed(3)
    q, k, v = (torch.randn(T, n * hd, device="cuda").reshape(T, n, hd) for n in (nh, nkv, nkv))
    tab = torch.randn(T, nh, ext, device="cuda") * 0.5
    sinks = torch.randn(nh, device="cuda").expand(T, nh).contiguous()
    pos = torch.arange(T, device="cuda")
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, ext=ext)
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    ref = be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, glob=True, window=0, state={}, **kw).float()
    monkeypatch.setenv("KYOJIN_KV_BITS", "8,8")
    st, sw = {}, {}
    got = be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, glob=True, window=0, state=st, **kw).float()
    be.attn_gqa_bias_sink(q, k, v, tab, sinks, pos, glob=False, window=64, state=sw, **kw)
    assert QC.is_packed(st) and not QC.is_packed(sw)
    assert float((got - ref).norm() / ref.norm()) < 2e-2
