import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402
from kyojin_core.kv import qc_static as QC
from kyojin_core.kv.live import ensure_rows


def test_bits_config(monkeypatch):
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    assert QC.bits() is None
    for v, want in (("16", None), ("off", None), ("4,4", (4, 4)), ("4", (4, 4)), ("8,4", (8, 4)), ("6/5", (6, 5))):
        monkeypatch.setenv("KYOJIN_KV_BITS", v)
        assert QC.bits() == want


def test_alloc_and_growth_keep_pages_and_scales():
    st = {}
    QC.alloc(st, 300, 4, 256, 4, 4, "cpu")
    assert st["kk"].shape == (1, 512, 4 * 256 // 32 * 4) and st["sk"].shape == (1, 512, 32)
    st["sk"][0, :10] = 1.5
    assert ensure_rows(st, ("kk", "vv"), 700, 10)
    cap = st["kk"].shape[1]
    assert cap % QC.PAGE == 0 and cap >= 700
    assert st["sk"].shape[1] == cap and st["sv"].shape[1] == cap and st["vv"].shape[1] == cap
    assert torch.all(st["sk"][0, :10] == 1.5)
    assert QC.is_packed(st) and QC.kv_bytes_per_token(4, 256, 4, 4) < 0.3 * (4 * 256 * 2 * 2)   # k4v4 + scales: 0.28x the fp16 bytes


class _Ref:
    """the next class (an fp16-store attention): a packed state must never reach it (it reads the bit-plane words as fp16 rows)"""
    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        assert not QC.is_packed(state), "packed KV state handed to the fp16-store attention"
        return "ref"


class _B(QC.QcAttnMixin, _Ref):
    pass


def test_mixin_hands_cpu_and_window_calls_to_the_next_class(monkeypatch):
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    q = torch.zeros(1, 2 * 64); k = torch.zeros(1, 64)
    assert _B().attn_gqa(q, k, k, torch.zeros(1, dtype=torch.long), n_head=2, n_kv=1, head_dim=64, window=0, state={}) == "ref"
    assert _B().attn_gqa(q, k, k, torch.zeros(1, dtype=torch.long), n_head=2, n_kv=1, head_dim=64, window=128, state={}) == "ref"


def _ref_writer(monkeypatch):
    """QC.kernels() on the CPU: the packed writer is qc_rows.quant_rows_ref (bit-identical to qwrite_triton, tests/backends/test_kv_qc_rows.py)"""
    class W:
        @staticmethod
        def quant_cache_paged(kq, qk, sk, vq, qv, sv, seq, bt, page, T):
            from kyojin_core.kv import qc_rows
            p0 = int(seq.reshape(-1)[0])
            for src, words, sc in ((kq, qk, sk), (vq, qv, sv)):
                b = words.shape[-1] // sc.shape[-1]
                w, s = qc_rows.quant_rows_ref(src.reshape(T, -1), b)
                words.view(-1, words.shape[-1])[p0:p0 + T] = w
                sc.view(-1, sc.shape[-1])[p0:p0 + T] = s
    monkeypatch.setattr(QC, "kernels", lambda: (W, None))


def test_packed_state_with_a_qsa_selection_stays_on_the_packed_store(monkeypatch):
    """Strix qwen4_exp at KYOJIN_KV_BITS=4: the QSA indexer hands attn_gqa a PoolRows on every GPU decode step. The mixin took the
    packed path only for allow is None, so the packed state went to AttnKernels.attn_gqa, which read kk [1, cap, n_kv*hd/32*4] int32 as an
    fp16 [n_kv, cap, hd] store: 'shape [1, 64] is invalid for input of size 512' (n_kv 2, hd 256) at warm-up, a 64 vs 256 mismatch per request.
    Here: 2 kv heads of 64, k4v4, 37 rows, 4-row blocks; the selection must run on the packed store and equal the dense-mask attention over
    the dequantized rows."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tq"))
    import triton_shim
    kp = triton_shim.load_module("kpool_triton")
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    _ref_writer(monkeypatch)
    torch.manual_seed(0)
    nh, nkv, hd, n0 = 4, 2, 64, 36
    st = {}
    QC.alloc(st, 64, nkv, hd, 4, 4, "cpu")
    qk, sk, qv, sv, bt = QC._paged(st)                                 # the 36 past rows, through the same writer
    QC.kernels()[0].quant_cache_paged(torch.randn(1, n0, nkv, hd).half(), qk, sk, torch.randn(1, n0, nkv, hd).half(), qv, sv,
                                      torch.tensor([0], dtype=torch.int32), bt, QC.PAGE, n0)
    st["n"] = n0
    q, k, v = torch.randn(1, nh * hd), torch.randn(1, nkv * hd), torch.randn(1, nkv * hd)
    pos = torch.tensor([n0])
    allow = PoolRows(top_p=torch.tensor([[1, 7, 3]]), valid_p=torch.tensor([[True, True, False]]), pos=pos, k=4, select_tail=True)
    out = _B().attn_gqa(q, k, v, pos, allow, n_head=nh, n_kv=nkv, head_dim=hd, window=0, state=st)
    assert torch.is_tensor(out) and out.shape == (1, nh * hd) and st["n"] == n0 + 1
    from kyojin_core.kv import qc_rows
    K = qc_rows.dequant_rows(st["kk"][0, :n0 + 1], st["sk"][0, :n0 + 1], 4).reshape(-1, nkv, hd).transpose(0, 1).repeat_interleave(2, 0)
    V = qc_rows.dequant_rows(st["vv"][0, :n0 + 1], st["sv"][0, :n0 + 1], 4).reshape(-1, nkv, hd).transpose(0, 1).repeat_interleave(2, 0)
    m = allow.to_dense_mask(n0 + 1)
    assert m[0].nonzero().reshape(-1).tolist() == [4, 5, 6, 7, 28, 29, 30, 31, 36]
    ref = torch.nn.functional.scaled_dot_product_attention(q.reshape(nh, 1, hd), K, V, attn_mask=m[0][None, None])
    assert torch.allclose(out, ref.reshape(1, -1), atol=1e-5, rtol=1e-5)


def test_check_graph_names_windowed_and_refused_layers_by_node_id(monkeypatch):
    """a graph with a windowed layer died at load under KYOJIN_KV_BITS (Node has no `name`)"""
    from kyojin_core.graph.spec import Node
    from kyojin_core.kv import qc_static as QC
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    node = lambda i, hd, window: Node(i, "attn_gqa", (), (), {"head_dim": hd, "n_kv": 2, "window": window})
    graph = type("G", (), {"nodes": (node("L0.attn", 128, 512), node("L1.attn", 128, 0))})()
    assert QC.check_graph(graph) == ["L0.attn: window / sinks -> fp16 KV"]
    graph.nodes = (node("L2.attn", 48, 0),)
    with pytest.raises(ValueError, match="L2.attn"):
        QC.check_graph(graph)
