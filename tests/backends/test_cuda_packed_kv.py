"""CudaBackend packed KV wiring: KYOJIN_KV_BITS=4,4 takes the packed static store through CudaBackend.attn_gqa
(QcAttnMixin on the backend and its _FastRef), including a QSA selection `allow`, and the load-time check_graph gate
sees the layout on this backend. CPU only: the quant writer is the torch twin (kv/qc_rows.quant_rows_ref)."""
from types import SimpleNamespace

import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.backends.cuda.backend import CudaBackend
from kyojin_core.kv import qc_rows as R
from kyojin_core.kv import qc_static as QC

NH, NKV, HD = 4, 2, 64
F = torch.nn.functional


def _writer(monkeypatch):
    class W:
        @staticmethod
        def quant_cache_paged(kq, qk, sk, vq, qv, sv, seq, bt, page, T):
            p0 = int(seq.reshape(-1)[0])
            for src, words, sc in ((kq, qk, sk), (vq, qv, sv)):
                bits = words.shape[-1] // sc.shape[-1]
                w, s = R.quant_rows_ref(src.reshape(T, -1), bits)
                words.view(-1, words.shape[-1])[p0:p0 + T] = w
                sc.view(-1, sc.shape[-1])[p0:p0 + T] = s
    monkeypatch.setattr(QC, "kernels", lambda: (W, None))


def _ref_attn(st, q, rows, mask, kb=4, vb=4):
    n = mask.shape[-1]
    K = R.dequant_rows(st["kk"][0, :n], st["sk"][0, :n], kb).reshape(n, NKV, HD).transpose(0, 1)
    V = R.dequant_rows(st["vv"][0, :n], st["sv"][0, :n], vb).reshape(n, NKV, HD).transpose(0, 1)
    g = NH // NKV
    K, V = K.repeat_interleave(g, 0), V.repeat_interleave(g, 0)
    T = q.shape[0]
    qh = q.reshape(T, NH, HD).transpose(0, 1)[None].float()
    o = F.scaled_dot_product_attention(qh, K[None], V[None], attn_mask=mask[None, None])
    return o[0].transpose(0, 1).reshape(T, NH * HD)


def test_cuda_backend_is_packed_kv_backend():
    from kyojin_core.kv.qc_static import QcAttnMixin
    be = CudaBackend("cpu")
    assert isinstance(be, QcAttnMixin) and isinstance(be.fast, QcAttnMixin)
    assert type(be.fast).attn_gqa is QcAttnMixin.attn_gqa


def test_fresh_state_packs_with_explicit_bits_and_dense_allow(monkeypatch):
    _writer(monkeypatch)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    monkeypatch.setattr(QC.caps, "on_accel", lambda d: True)          # CPU unit test: exercise the fresh-state alloc branch
    torch.manual_seed(0)
    be = CudaBackend("cpu")
    T = 5
    q = torch.randn(T, NH * HD) * 0.3
    k = torch.randn(T, NKV * HD) * 0.3
    v = torch.randn(T, NKV * HD)
    allow = torch.tril(torch.ones(T, T, dtype=torch.bool))
    st = {"spec": {}}
    out = be.attn_gqa(q, k, v, torch.arange(T), allow, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st)
    assert QC.is_packed(st) and st["n"] == T
    assert st["kk"].dtype == torch.int32 and st["kk"].shape == (1, QC.page_cap(T), (NKV * HD // 32) * 4)
    assert "k" not in st
    ref = _ref_attn(st, q, range(T), allow)
    assert torch.allclose(out, ref, atol=1e-3, rtol=1e-3)


def test_sparse_block_allow_decode_stays_packed(monkeypatch):
    """T=1 decode with the QSA PoolRows shape (top_p / valid_p / pos / k / select_tail): the selected rows only,
    same output as the packed dense mask, and the state stays the packed store."""
    _writer(monkeypatch)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    torch.manual_seed(1)
    be = CudaBackend("cpu")
    P, k = 24, 4
    q0, k0, v0 = torch.randn(P, NH * HD) * 0.3, torch.randn(P, NKV * HD) * 0.3, torch.randn(P, NKV * HD)
    st0 = {}
    QC.alloc(st0, 64, NKV, HD, 4, 4, "cpu")
    st0["n"] = 0
    be.attn_gqa(q0, k0, v0, torch.arange(P), torch.tril(torch.ones(P, P, dtype=torch.bool)),
                n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st0)
    assert QC.is_packed(st0)
    q1, k1, v1 = torch.randn(1, NH * HD), torch.randn(1, NKV * HD), torch.randn(1, NKV * HD)
    allow = SimpleNamespace(top_p=torch.tensor([[0, 4]]), valid_p=torch.tensor([[True, True]]),
                            pos=torch.tensor([P]), k=k, select_tail=True)
    idx, ok = R.rows_of(allow, 1, "cpu")
    mask = torch.zeros(1, P + 1, dtype=torch.bool)
    mask[0, idx[0][ok[0]]] = True
    st_sparse = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in st0.items()}
    st_dense = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in st0.items()}
    a = be.attn_gqa(q1, k1, v1, torch.tensor([P]), allow, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st_sparse)
    b = be.attn_gqa(q1, k1, v1, torch.tensor([P]), mask, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st_dense)
    assert QC.is_packed(st_sparse) and st_sparse["n"] == P + 1
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_check_graph_sees_cuda_backend_and_keeps_sparse_default_note(monkeypatch):
    """Explicit KYOJIN_KV_BITS is accepted on a q35-shaped QSA graph (CudaBackend is a packed backend now); the served
    default still reports the SEQUENCE selection-sparse reason (default stays fp16), and a bad head_dim is refused."""
    be = CudaBackend("cpu")
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    node = SimpleNamespace(id="l3.attn", block="attn_gqa", params={"n_head": 16, "n_kv": 2, "head_dim": 256, "window": 0},
                           weights={}, ins=(1, 2, 3, 4, 5))
    g = SimpleNamespace(nodes=[node])
    assert QC.check_graph(g, be) == []
    assert "selection-sparse" in QC.default_skip(g)
    bad = SimpleNamespace(nodes=[SimpleNamespace(id="l3.attn", block="attn_gqa", params={"n_head": 16, "n_kv": 2, "head_dim": 48, "window": 0},
                                                weights={}, ins=(1, 2, 3, 4, 5))])
    with pytest.raises(ValueError, match="head_dim"):
        QC.check_graph(bad, be)
