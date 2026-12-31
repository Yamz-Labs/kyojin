import struct

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_weights_backend as G


def ref_q4_k(block):
    d, dmin = np.frombuffer(block[0:4], np.float16).astype(np.float32)
    sc = block[4:16]
    q = block[16:144]
    out = np.zeros(256, np.float32)

    def sm(j):
        if j < 4:
            return sc[j] & 63, sc[j + 4] & 63
        return (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
    y, qi, is_ = 0, 0, 0
    for _ in range(0, 256, 64):
        s1, m1 = sm(is_)
        s2, m2 = sm(is_ + 1)
        for l in range(32):
            out[y + l] = d * s1 * (q[qi + l] & 15) - dmin * m1
        for l in range(32):
            out[y + 32 + l] = d * s2 * (q[qi + l] >> 4) - dmin * m2
        y, qi, is_ = y + 64, qi + 32, is_ + 2
    return out


def ref_q3_k(block):
    hm, q, sc = block[0:32], block[32:96], block[96:108]
    d = np.frombuffer(block[108:110], np.float16).astype(np.float32)[0]
    aux = list(struct.unpack("<3I", sc)) + [0]
    k1, k2 = 0x03030303, 0x0f0f0f0f
    tmp = aux[2]
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4)
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4)
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4)
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4)
    scales = np.frombuffer(struct.pack("<4I", *aux), np.int8)
    out, y, is_, m, qo = np.zeros(256, np.float32), 0, 0, 1, 0
    for _n in range(0, 256, 128):
        shift = 0
        for _j in range(4):
            dl = d * (int(scales[is_]) - 32)
            is_ += 1
            for l in range(16):
                out[y] = dl * (((q[qo + l] >> shift) & 3) - (0 if hm[l] & m else 4))
                y += 1
            dl = d * (int(scales[is_]) - 32)
            is_ += 1
            for l in range(16):
                out[y] = dl * (((q[qo + l + 16] >> shift) & 3) - (0 if hm[l + 16] & m else 4))
                y += 1
            shift += 2
            m <<= 1
        qo += 32
    return out


def _blocks(nb, size, seed, half_at):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (nb, size), dtype=np.uint8)
    for r in range(nb):                                         # finite, small fp16 scales
        for off in half_at:
            b[r, off:off + 2] = np.frombuffer(np.float16(rng.uniform(0.01, 0.2)).tobytes(), np.uint8)
    return b


def test_q4_k_matches_the_ggml_loop():
    b = _blocks(6, 144, 1, (0, 2))
    got = G.dequant(torch.from_numpy(b.reshape(-1)), "q4_k", (6, 256)).numpy()
    want = np.stack([ref_q4_k(bytes(r)) for r in b])
    assert np.allclose(got, want, rtol=1e-5, atol=1e-6)


def test_q3_k_matches_the_ggml_loop():
    b = _blocks(6, 110, 2, (108,))
    got = G.dequant(torch.from_numpy(b.reshape(-1)), "q3_k", (6, 256)).numpy()
    want = np.stack([ref_q3_k(bytes(r)) for r in b])
    assert np.allclose(got, want, rtol=1e-5, atol=1e-6)


def test_q8_0_and_float_formats():
    rng = np.random.default_rng(3)
    q = rng.integers(-127, 127, (2, 32), dtype=np.int8)
    d = np.float16([0.5, 0.25])
    blk = np.concatenate([np.frombuffer(d[i:i + 1].tobytes(), np.uint8).tolist() + q[i].view(np.uint8).tolist() for i in range(2)]).astype(np.uint8)
    got = G.dequant(torch.from_numpy(blk), "q8_0", (2, 32)).numpy()
    assert np.allclose(got, q.astype(np.float32) * d.astype(np.float32)[:, None])
    x = torch.randn(3, 4)
    assert torch.equal(G.dequant(x.view(torch.uint8), "f32", (3, 4)), x)


class _T:
    loc = None

    def __init__(self, fmt, shape, arr):
        self.fmt, self.shape, self.arr = fmt, shape, arr
        self.nbytes = arr.nbytes

    def view(self):
        return self.arr

    def slice0(self, i):
        return _T(self.fmt, self.shape[1:], self.arr[i])


def test_lazy_stack_reads_one_expert_and_caches():
    b = _blocks(2 * 3 * 1, 144, 4, (0, 2)).reshape(2, 3, 144)       # E=2, N=3 rows of K=256 -> one block per row
    st = G.LazyStack(_T("q4_k", (2, 3, 256), b), "cpu", dtype=torch.float32)
    w1 = st[1]
    assert w1.shape == (3, 256) and 1 in st.cache and 0 not in st.cache
    want = np.stack([ref_q4_k(bytes(b[1, r])) for r in range(3)])
    assert np.allclose(w1.numpy(), want, rtol=1e-5, atol=1e-6)
    x = torch.randn(5, 256)
    assert torch.allclose(st.mm(1, x), x @ w1.T, atol=1e-5)


def test_row_table_fp8_gather():
    a = np.arange(40, dtype=np.uint8).reshape(10, 4)
    rt = G.RowTable(_T("f8_e4m3", (10, 4), a))
    ids = torch.tensor([[3, 7], [0, 9]])
    r = rt.rows(ids)
    assert r.shape == (2, 2, 4)
    assert torch.equal(r[0, 0], torch.from_numpy(a[3]).view(torch.float8_e4m3fn).float())


def test_embed_accepts_a_raw_weights_tensor_and_the_name_alias(tmp_path):
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.weights.source import WeightSource
    a = np.random.default_rng(0).standard_normal((6, 4)).astype(np.float16)
    f = tmp_path / "t.bin"
    f.write_bytes(b"\0" * 8 + a.tobytes())
    from kyojin_core.weights.tensor import Tensor as _Stored             # embed dispatches on the real stored-tensor type
    raw = _Stored(name="embed.weight", native="token_embd.weight", fmt="f16", shape=(6, 4), nbytes=a.nbytes,
                  _view=lambda: np.frombuffer(a.tobytes(), np.uint8).reshape(6, 8), loc=(str(f), 8))
    be = TorchRef.__new__(TorchRef)
    be.dev = torch.device("cpu")
    out = TorchRef.embed(be, [4, 1], norm_eps=0.0, table=raw)
    assert torch.allclose(out, torch.from_numpy(a[[4, 1]].astype(np.float32)))
    ws = WeightSource("gguf", "hy4", {})
    class _N:
        native, name = "token_embd.weight", "embed.weight"
    ws._t["embed.weight"] = _N()
    assert "token_embd.weight" in ws and ws.get("token_embd.weight") is ws._t["embed.weight"] and "nope" not in ws


def test_linear_with_a_bf16_weight_under_fp32_activations():
    from kyojin_core.backends.torch_ref import TorchRef
    x = torch.randn(4, 8)
    w = torch.randn(5, 8).to(torch.bfloat16)
    y = TorchRef.linear(None, x, weight=w)
    assert y.dtype == torch.float32 and torch.allclose(y, x @ w.float().T, rtol=2e-2, atol=2e-2)


def test_dense_or_raw_materialises_only_small_dense_floats():
    class T_:
        def __init__(self, fmt, shape, arr):
            self.fmt, self.shape, self.arr, self.nbytes, self.loc = fmt, shape, arr, arr.nbytes, ("f", 0)
        def view(self):
            return self.arr
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    packed = T_("exl3", (4, 4), np.zeros(8, np.uint8))
    ws = {"n": T_("f32", (2, 3), a.view(np.uint8).reshape(-1)), "p": packed}
    class W(dict):
        def get(self, k, *d): return self[k]
    get = G.dense_or_raw(W(ws), "cpu")
    assert torch.equal(get("n"), torch.from_numpy(a)) and get("p") is packed and get("zz") is None


def test_only_the_graphs_moe_experts_are_lazy_stacks():
    b = _blocks(2 * 3, 144, 5, (0, 2)).reshape(2, 3, 144)
    class W(dict):
        def get(self, k, *d): return self[k]
    ws = W({"experts": _T("q4_k", (2, 3, 256), b), "v_b": _T("q4_k", (2, 3, 256), b)})
    get = G.weights(ws, "cpu", expert_names=["experts"])
    assert isinstance(get("experts"), G.LazyStack)
    v = get("v_b")
    assert torch.is_tensor(v) and v.shape == (2, 3, 256)


def test_gguf_kv_keeps_long_arrays(tmp_path):
    """Hy4: engram.token_map has 120832 entries; the old minimal reader turned any array over 4096 into the string '<array N>' (list() of it = characters)"""
    from kyojin_core.add import source as S
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    body = s("x.token_map") + struct.pack("<I", 9) + struct.pack("<IQ", 4, 5000) + struct.pack("<5000I", *range(5000))
    body += s("general.architecture") + struct.pack("<I", 8) + s("x")
    p = tmp_path / "m.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, 2) + body)
    kv = S._gguf_kv(str(p))
    assert isinstance(kv["x.token_map"], list) and len(kv["x.token_map"]) == 5000 and kv["x.token_map"][4999] == 4999
    assert isinstance(S._gguf_kv_min(str(p))["x.token_map"], str)               # the fallback keeps the old behaviour


def test_per_expert_stack_is_found_by_the_stacked_name():
    class T_:
        def __init__(s, w): s.w, s.shape, s.fmt, s.nbytes = w, tuple(w.shape), "exl3", 0          # packed: the backend reads it as stored
    class WS(dict):
        def get(s, k): return dict.__getitem__(s, k)
    ws = WS({f"layers.3.moe.experts.{e}.down.weight": T_(torch.randn(4, 6)) for e in range(5)})
    class BE:
        def linear(s, x, weight): return x @ weight.w.T
    get = G.dense_or_raw(ws, "cpu", backend=BE())
    st = get("layers.3.moe.experts.down.weight")
    assert st.n_experts == 5 and st.n_in == 6 and get("layers.3.moe.experts.down.weight") is st
    x = torch.randn(2, 6)
    assert torch.allclose(st.mm(3, x), x @ ws["layers.3.moe.experts.3.down.weight"].w.T)
    assert G.dense_or_raw(ws, "cpu")("layers.3.moe.experts.down.weight") is None        # no backend: unchanged behaviour


def test_row_table_file_backed_rows_equal_bytes(tmp_path):
    """file-backed path (shared SsdRowTable reader, offset 3): decoded rows identical to the file bytes, repeated + shuffled ids"""
    a = np.random.default_rng(4).integers(0, 256, (300, 12), dtype=np.uint8)
    f = tmp_path / "tab.bin"
    f.write_bytes(b"pad" + a.tobytes())
    t = _T("bf16", (300, 6), a)
    t.loc = (str(f), 3)
    rt = G.RowTable(t, threads=4)
    for n in (3, 8, 40, 200):
        ids = np.random.default_rng(n).integers(0, 300, n)
        np.testing.assert_array_equal(rt.rows(ids).numpy(), torch.from_numpy(a[ids]).view(torch.bfloat16).float().numpy())
    rt.close()
