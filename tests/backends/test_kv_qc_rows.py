"""kv/qc_rows.py: selected-row attention over the packed static KV store (QSA / kpool `allow` on KYOJIN_KV_BITS), on the CPU.
- the torch writer twin is bit-identical to the real qwrite_triton kernel run over the numpy Triton shim (tests/tq/triton_shim.py, extended
  here with the ops that kernel uses), every width pair;
- the read-back is exact to the format: in the rotated domain every value lies within half a code step of the original;
- the row selection equals PoolRows.to_dense_mask (the real class, via the shim) without duplicates;
- the mixin keeps every packed call on the packed store (1 row, verify rows, lists, bool masks, a fresh state), and
- qc_static.check_graph refuses at load the layouts the packed store cannot hold."""
import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph.qsa_allow import PoolRows  # noqa: E402
from kyojin_core.kv import qc_rows as R
from kyojin_core.kv import qc_static as QC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tq"))
import triton_shim as TS  # noqa: E402

F = torch.nn.functional


class _TLX(TS._tl):
    """the shim plus the ops of qwrite_triton (reshape / permute / split / join / floor / math.div_rn), int-preserving sum, axis keyword max"""

    def __init__(self):
        super().__init__()
        self.math = types.SimpleNamespace(div_rn=lambda a, b: TS._ta(np.asarray(a, np.float32) / np.asarray(b, np.float32)))

    def program_id(self, a):                                      # the shim launcher sets the pid on its own tl instance
        return TS._ta(np.int32(TS.tl.pid[a]))

    def reshape(self, x, shape):
        return TS._ta(np.reshape(np.asarray(x), shape))

    def permute(self, x, dims):
        return TS._ta(np.transpose(np.asarray(x), dims))

    def split(self, x):
        a = np.asarray(x)
        return TS._ta(a[..., 0]), TS._ta(a[..., 1])

    def join(self, a, b):
        return TS._ta(np.stack((np.asarray(a), np.asarray(b)), -1))

    def floor(self, x):
        return TS._ta(np.floor(np.asarray(x)))

    def max(self, a, ax=None, axis=None):
        return TS._ta(np.max(np.asarray(a), axis if axis is not None else ax))

    def sum(self, a, ax=None, axis=None):
        a = np.asarray(a)
        ax = axis if axis is not None else ax
        if np.issubdtype(a.dtype, np.integer):                    # int32 words: wrap like the device (the bit fields are disjoint)
            return TS._ta((np.sum(a.astype(np.int64), ax) & 0xFFFFFFFF).astype(np.uint32).view(np.int32))
        return TS._ta(np.sum(a, ax, dtype=np.float32))


@pytest.fixture(scope="module")
def qwrite():
    """kyojin_core.ext.attn_fn.qwrite_triton imported fresh over the extended shim. sys.modules and the package attributes are restored
    BEFORE the tests run: a module first imported while the shim was installed (triton_paged) stayed bound to it for the whole process"""
    tlx = _TLX()
    tr = types.ModuleType("triton")
    tr.jit, tr.language, tr.cdiv = TS._Jit, tlx, (lambda a, b: -(-int(a) // int(b)))
    pkg = importlib.import_module("kyojin_core.ext.attn_fn")
    subs = ("qwrite_triton", "qc_unpack")                        # qc_unpack is imported by qwrite_triton, so it binds the shim too
    names = [f"{pkg.__name__}.{n}" for n in subs]
    old = {k: sys.modules.get(k) for k in ("triton", "triton.language", *names)}
    prev = {n: pkg.__dict__[n] for n in subs if n in pkg.__dict__}
    sys.modules["triton"], sys.modules["triton.language"] = tr, tlx
    for k in names:
        sys.modules.pop(k, None)
    try:
        mod = importlib.import_module(names[0])
    finally:
        for n in subs:                                           # `from pkg import x` reads the package attribute before sys.modules
            pkg.__dict__.pop(n, None)
        pkg.__dict__.update(prev)
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return mod


@pytest.fixture(scope="module")
def kp():
    return TS.load_module("kpool_triton")


@pytest.mark.parametrize("kb,vb", [(2, 2), (3, 5), (4, 4), (5, 3), (6, 2), (7, 8), (8, 8)])
def test_ref_writer_is_the_triton_writer_bit_for_bit(qwrite, kb, vb):
    torch.manual_seed(kb * 10 + vb)
    nkv, hd, T, page, p0 = 2, 96, 3, 256, 7                       # 6 groups: a masked group tile (BG 16)
    G = nkv * hd // 32
    k = (torch.randn(1, T, nkv, hd) * 4).half()
    v = torch.randn(1, T, nkv, hd).half()
    qk, qv = torch.zeros(1, page, G * kb, dtype=torch.int32), torch.zeros(1, page, G * vb, dtype=torch.int32)
    sk, sv = torch.zeros(1, page, G, dtype=torch.half), torch.zeros(1, page, G, dtype=torch.half)
    qwrite.quant_cache_paged(k, qk, sk, v, qv, sv, torch.tensor([p0], dtype=torch.int32), torch.zeros(1, 1, dtype=torch.int32), page, T)
    wk, ssk = R.quant_rows_ref(k.reshape(T, -1), kb)
    wv, ssv = R.quant_rows_ref(v.reshape(T, -1), vb)
    assert torch.equal(qk[0, p0:p0 + T], wk) and torch.equal(qv[0, p0:p0 + T], wv)
    assert torch.equal(sk[0, p0:p0 + T], ssk) and torch.equal(sv[0, p0:p0 + T], ssv)
    assert not qk[0, :p0].any() and not qk[0, p0 + T:].any()


@pytest.mark.parametrize("bits", range(2, 9))
def test_read_back_is_within_half_a_code_step(bits):
    """rotated domain: |H32 x_hat / sqrt(32) - H32 x / sqrt(32)| <= s / 2^bits per value (half the step s / 2^(B-1)) plus the fp16 rounding of
    the scale (<= |v| s 2^-11, |v| <= 1); a wrong plane order or bit offset breaks it by whole steps"""
    torch.manual_seed(bits)
    x = torch.randn(64, 4 * 32) * torch.rand(64, 1) * 10
    w, s = R.quant_rows_ref(x, bits)
    xh = R.dequant_rows(w, s, bits)
    H = R.h32("cpu") * 0.17677669529663688
    rot = lambda t: (t.reshape(64, 4, 32) @ H)
    err = (rot(xh) - rot(x)).abs()
    bound = s.float()[..., None] * (1.0 / (1 << bits) + 2.0 ** -10) + 1e-5
    assert (err <= bound).all(), float((err / bound).max())
    assert float((xh - x).abs().max() / x.abs().max()) < 4.0 / (1 << bits)


def test_planes_layout_by_hand():
    """one 32-value group at 5 bits = a 4-bit plane (4 words, 8 values each) + a 1-bit plane (1 word): value i in word i // 8 at bit 4 (i % 8),
    and bit i of the last word"""
    c = torch.arange(32) % 32
    w4 = [sum(int(c[8 * j + i] >> 1) << (4 * i) for i in range(8)) for j in range(4)]
    w1 = sum(int(c[i] & 1) << i for i in range(32))
    words = torch.tensor([[x - (1 << 32) if x >= 1 << 31 else x for x in w4 + [w1]]], dtype=torch.int32)
    s = torch.tensor([[2.0]], dtype=torch.half)
    v = (c.float() - 15.5) * 2.0 / 16
    assert torch.allclose(R.dequant_rows(words, s, 5)[0], v @ R.h32("cpu") * 0.17677669529663688, atol=1e-6)


def _dense_rows(a, n_tot):
    return a.to_dense_mask(n_tot)[0].nonzero().reshape(-1).tolist()


def test_rows_equal_to_dense_mask(kp):
    torch.manual_seed(0)
    for _ in range(200):
        k = int(np.random.choice([1, 2, 4, 8, 16]))
        p = int(torch.randint(0, 200, ()))
        nb = int(torch.randint(1, min(6, p // k + 2) + 1, ()))
        top = torch.randperm(p // k + 2)[:nb][None]                  # distinct, as topk; may hit the tail block or past p: dropped as in the dense mask
        val = torch.rand(1, nb) < 0.7
        for tail in (True, False):
            a = PoolRows(top_p=top, valid_p=val, pos=torch.tensor([p]), k=k, select_tail=tail)
            idx, ok = R.rows_of(a, 1, "cpu")
            got = idx[ok].tolist()
            assert len(got) == len(set(got)), (k, p, top, val, tail)
            assert sorted(got) == _dense_rows(a, p + 1), (k, p, top, val, tail)


def _writer(monkeypatch):
    class W:
        @staticmethod
        def quant_cache_paged(kq, qk, sk, vq, qv, sv, seq, bt, page, T):
            p0 = int(seq.reshape(-1)[0])
            for src, words, sc in ((kq, qk, sk), (vq, qv, sv)):
                w, s = R.quant_rows_ref(src.reshape(T, -1), words.shape[-1] // sc.shape[-1])
                words.view(-1, words.shape[-1])[p0:p0 + T] = w
                sc.view(-1, sc.shape[-1])[p0:p0 + T] = s
    monkeypatch.setattr(QC, "kernels", lambda: (W, None))
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")


class _Next:
    def attn_gqa(self, q, k_new, v_new, pos, allow=None, *, n_head, n_kv, head_dim, window, sinks=None, state):
        assert not QC.is_packed(state), "packed KV state handed to the fp16-store attention"
        return "next"


class _B(QC.QcAttnMixin, _Next):
    pass


NH, NKV, HD = 4, 2, 64


def _packed(n0, kb=4, vb=4, cap=64):
    st = {}
    QC.alloc(st, cap, NKV, HD, kb, vb, "cpu")
    qk, sk, qv, sv, bt = QC._paged(st)
    QC.kernels()[0].quant_cache_paged(torch.randn(1, n0, NKV, HD).half(), qk, sk, torch.randn(1, n0, NKV, HD).half(), qv, sv,
                                      torch.tensor([0], dtype=torch.int32), bt, QC.PAGE, n0)
    st["n"] = n0
    return st


def _ref_row(st, q_row, mask_row, kb=4, vb=4):
    n = mask_row.shape[0]
    K = R.dequant_rows(st["kk"][0, :n], st["sk"][0, :n], kb).reshape(n, NKV, HD).transpose(0, 1).repeat_interleave(NH // NKV, 0)
    V = R.dequant_rows(st["vv"][0, :n], st["sv"][0, :n], vb).reshape(n, NKV, HD).transpose(0, 1).repeat_interleave(NH // NKV, 0)
    return F.scaled_dot_product_attention(q_row.reshape(NH, 1, HD), K, V, attn_mask=mask_row[None, None]).reshape(-1)


def test_verify_rows_and_lists_stay_packed(monkeypatch, kp):
    """T = 3 verify rows with per-row selections (the multi PoolRows of qsa_indexer), then the same as a list of single-row ones"""
    _writer(monkeypatch)
    torch.manual_seed(1)
    for as_list in (False, True):
        n0, T, k = 40, 3, 4
        st = _packed(n0)
        q, kn, vn = torch.randn(T, NH * HD), torch.randn(T, NKV * HD), torch.randn(T, NKV * HD)
        pos = torch.arange(n0, n0 + T)
        top, val = torch.tensor([[0, 5, 9], [2, 9, 3], [7, 1, 9]]), torch.tensor([[True, True, False], [True, True, True], [False, True, True]])
        a = PoolRows(top_p=top, valid_p=val, pos=pos, k=k, select_tail=True)
        rows = [PoolRows(top_p=top[t:t + 1], valid_p=val[t:t + 1], pos=pos[t:t + 1], k=k, select_tail=True) for t in range(T)]
        out = _B().attn_gqa(q, kn, vn, pos, rows if as_list else a, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st)
        assert out.shape == (T, NH * HD) and st["n"] == n0 + T
        for t in range(T):
            ref = _ref_row(st, q[t], rows[t].to_dense_mask(n0 + t + 1)[0])
            assert torch.allclose(out[t], ref, atol=1e-5, rtol=1e-5), t


def test_bool_mask_prefill_stays_packed(monkeypatch):
    """prefill past the QSA budget: a bool allow [T, n0 + T] (causal inside)"""
    _writer(monkeypatch)
    torch.manual_seed(2)
    n0, T = 30, 6
    st = _packed(n0)
    q, kn, vn = torch.randn(T, NH * HD), torch.randn(T, NKV * HD), torch.randn(T, NKV * HD)
    m = torch.rand(T, n0 + T) < 0.4
    for t in range(T):
        m[t, n0 + t] = True
        m[t, n0 + t + 1:] = False
    out = _B().attn_gqa(q, kn, vn, torch.arange(n0, n0 + T), m, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st)
    assert st["n"] == n0 + T
    for t in range(T):
        assert torch.allclose(out[t], _ref_row(st, q[t], m[t]), atol=1e-5, rtol=1e-5), t


class _GpuLike(torch.Tensor):
    """a CPU tensor that reports is_cuda (the fresh-state gate of the mixin), so the first-call allocation is testable on a CPU box"""
    @property
    def is_cuda(self):
        return True


def test_first_call_with_a_selection_allocates_the_packed_store(monkeypatch, kp):
    """a fresh state whose FIRST call carries an allow (decode right after an fp16-free load): packed, not the fp16 store"""
    _writer(monkeypatch)
    monkeypatch.setattr(QC, "supported", lambda n_kv, head_dim, dev: head_dim % 32 == 0)
    q = torch.Tensor._make_subclass(_GpuLike, torch.randn(1, NH * HD))
    kn, vn = torch.randn(1, NKV * HD), torch.randn(1, NKV * HD)
    a = PoolRows(top_p=torch.zeros(1, 2, dtype=torch.long), valid_p=torch.zeros(1, 2, dtype=torch.bool), pos=torch.tensor([0]), k=4,
                            select_tail=True)
    st = {}
    out = _B().attn_gqa(q, kn, vn, torch.tensor([0]), a, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st)
    assert QC.is_packed(st) and st["n"] == 1 and out.shape == (1, NH * HD)
    vh = R.dequant_rows(st["vv"][0, :1], st["sv"][0, :1], 4).reshape(NKV, HD).repeat_interleave(NH // NKV, 0).reshape(-1)
    assert torch.allclose(torch.as_tensor(out).reshape(-1), vh, atol=1e-5)          # one row: the output is that row's (dequantized) value


def test_k8v8_selection_tracks_the_fp32_attention(monkeypatch, kp):
    """end to end vs unquantized fp32 attention over the same rows: k8v8 within 2 %"""
    monkeypatch.setattr(QC, "bits", lambda: (8, 8))
    _writer(monkeypatch)
    torch.manual_seed(3)
    n0 = 47
    st = {}
    QC.alloc(st, 64, NKV, HD, 8, 8, "cpu")
    kp_, vp_ = torch.randn(n0, NKV * HD).half(), torch.randn(n0, NKV * HD).half()
    qk, sk, qv, sv, bt = QC._paged(st)
    QC.kernels()[0].quant_cache_paged(kp_.reshape(1, n0, NKV, HD), qk, sk, vp_.reshape(1, n0, NKV, HD), qv, sv, torch.tensor([0], dtype=torch.int32),
                                      bt, QC.PAGE, n0)
    st["n"] = n0
    q, kn, vn = torch.randn(1, NH * HD), torch.randn(1, NKV * HD).half().float(), torch.randn(1, NKV * HD).half().float()
    a = PoolRows(top_p=torch.tensor([[3, 0, 8]]), valid_p=torch.ones(1, 3, dtype=torch.bool), pos=torch.tensor([n0]), k=4, select_tail=True)
    out = _B().attn_gqa(q, kn, vn, torch.tensor([n0]), a, n_head=NH, n_kv=NKV, head_dim=HD, window=0, state=st)
    m = a.to_dense_mask(n0 + 1)[0]
    Kf = torch.cat([kp_.float(), kn]).reshape(-1, NKV, HD).transpose(0, 1).repeat_interleave(2, 0)
    Vf = torch.cat([vp_.float(), vn]).reshape(-1, NKV, HD).transpose(0, 1).repeat_interleave(2, 0)
    ref = F.scaled_dot_product_attention(q.reshape(NH, 1, HD), Kf, Vf, attn_mask=m[None, None]).reshape(1, -1)
    assert float((out - ref).norm() / ref.norm()) < 0.02


def test_packed_state_on_a_window_call_is_an_error(monkeypatch):
    _writer(monkeypatch)
    st = _packed(4)
    with pytest.raises(ValueError, match="windowed"):
        _B().attn_gqa(torch.randn(1, NH * HD), torch.randn(1, NKV * HD), torch.randn(1, NKV * HD), torch.tensor([4]), n_head=NH, n_kv=NKV,
                      head_dim=HD, window=128, state=st)


def _graph(*layers):
    return SimpleNamespace(nodes=[SimpleNamespace(id=f"l{i}.attn", block=b, params=p, weights=w) for i, (b, p, w) in enumerate(layers)])


def test_check_graph_refuses_at_load(monkeypatch):
    full = lambda hd, nkv=2: ("attn_gqa", {"n_kv": nkv, "head_dim": hd, "window": 0}, {})
    g = _graph(full(256), full(80), ("attn_gqa", {"n_kv": 2, "head_dim": 80, "window": 512}, {}), ("attn_mla", {}, {}))
    be = _B()
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    assert QC.check_graph(g, be) == []
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    with pytest.raises(ValueError, match=r"l1\.attn \(n_kv 2, head_dim 80\).*KYOJIN_KV_BITS unset"):
        QC.check_graph(g, be)
    assert QC.check_graph(_graph(full(256), full(512, 1), g.nodes[2] and ("attn_gqa", {"n_kv": 2, "head_dim": 80, "window": 512}, {})), be) == \
        ["l2.attn: window / sinks -> fp16 KV"]
    assert QC.check_graph(g, object()) == []                                         # no packed attention on that backend: not its gate
    with pytest.raises(ValueError):
        QC.check_graph(_graph(full(1024)), None)
