"""The reduced draft head: the drafter's EXL3 lm_head cut to its first N output rows is a self-contained EXL3 linear whose weight equals the
first N columns of the full head (CPU oracle dequant, bitwise), it is off by default, and the MTP heads draft on it when asked."""
import numpy as np
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.graph.exl3_block import to_torch as _to_torch
from kyojin_core.ref.exl3 import dequant
from kyojin_core.spec.heads import draft_vocab as DV
from kyojin_core.weights.tensor import Tensor

K_IN, OUT, KB = 256, 1024, 4                       # head [OUT, K_IN], 4 bits per weight: trellis [K_IN / 16, OUT / 16, 16 * KB] int16


def _np_part(name, arr, fmt, shape):
    raw = np.ascontiguousarray(arr).view(np.uint8).reshape(tuple(shape[:-1]) + (-1,))
    return Tensor(name, name, fmt, tuple(shape), raw.nbytes, lambda: raw)


def _head(seed=0):
    g = np.random.default_rng(seed)
    tr = g.integers(-32768, 32767, size=(K_IN // 16, OUT // 16, 16 * KB), dtype=np.int16)
    suh = (g.standard_normal(K_IN) * 0.1).astype(np.float16)
    svh = (g.standard_normal(OUT) * 0.1).astype(np.float16)
    mul1 = np.array([0], dtype=np.int32)
    parts = {"trellis": _np_part("head.trellis", tr, "i16", tr.shape), "suh": _np_part("head.suh", suh, "f16", suh.shape),
             "svh": _np_part("head.svh", svh, "f16", svh.shape), "mul1": _np_part("head.mul1", mul1, "i32", (1,))}
    return Tensor("head.weight", "lm_head", "exl3", (OUT, K_IN), tr.nbytes, parts=parts, meta={"bits": KB})


def _dq(w):
    p = {k: _to_torch(v, "cpu") for k, v in w.parts.items()}
    return dequant(p["trellis"], p["suh"], p["svh"])                     # W [in, out]


def test_off_by_default(monkeypatch):
    w = _head()
    assert DV.draft_head(w, 1000) == (w, 1000)


def _rows(monkeypatch, n):
    monkeypatch.setattr(DV, "_default_n", lambda: n)


@pytest.mark.parametrize("req, n", [("512", 512), ("700", 512), ("256", 256)])
def test_prefix_head_equals_first_rows(monkeypatch, req, n):
    _rows(monkeypatch, int(req))
    w = _head()
    sub, vocab = DV.draft_head(w, 1000)
    assert vocab == n and sub is not w and sub.name != w.name and sub.shape == (n, K_IN)
    assert tuple(sub.parts["trellis"].shape) == (K_IN // 16, n // 16, 16 * KB) and tuple(sub.parts["svh"].shape) == (n,)
    assert sub.parts["suh"] is w.parts["suh"] and sub.parts["mul1"] is w.parts["mul1"]
    full, cut = _dq(w), _dq(sub)
    assert cut.shape == (K_IN, n)
    assert torch.equal(cut, full[:, :n])                                  # bitwise: the first n output rows are a self-contained EXL3 linear
    x = torch.randn(3, K_IN, dtype=torch.float32)
    assert torch.equal(x @ cut.float(), x @ full[:, :n].float())


def test_not_smaller_or_not_exl3_is_unchanged(monkeypatch):
    _rows(monkeypatch, 1024)
    w = _head()
    assert DV.draft_head(w, 1000) == (w, 1000)                            # N >= vocab: full head
    _rows(monkeypatch, 100)
    assert DV.draft_head(w, 1000) == (w, 1000)                            # below one 256-row unit: off
    _rows(monkeypatch, 512)
    dense = torch.zeros(OUT, K_IN)
    assert DV.draft_head(dense, 1000)[0] is dense


class _BE:
    def __init__(self):
        self.calls = []

    def lm_head(self, y, *, vocab, softcap, weight):
        self.calls.append((vocab, weight.name))
        return torch.zeros(y.shape[0], vocab)


def test_mtp_gqa_drafts_on_the_cut_head(monkeypatch):
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    w = _head()
    for n, want in ((0, (1000, "head.weight")), (512, (512, "head.weight#draft512"))):
        _rows(monkeypatch, n)
        m = PackMTPHead.__new__(PackMTPHead)
        m.be, m.vocab, m.streams, m._head_nodes = _BE(), 1000, False, []
        m.dhead, m.dvocab = DV.draft_head(w, m.vocab)
        lg = m.logits(torch.zeros(2, K_IN)).float()
        assert m.be.calls == [want] and lg.shape == (2, want[0])


@pytest.mark.parametrize("cuda,hip,want", [(True, None, 98304), (True, "6.4", 98304), (False, "6.4", 0), (False, None, 0)])
def test_default_on_where_the_view_reads_in_place_or_memory_is_unified(monkeypatch, cuda, hip, want):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    assert DV.draft_rows(248320, 248320) == want
    assert DV.draft_rows(65536, 65536) == 0                               # vocab not larger than N: the full head


def test_a_quantized_copy_is_cut_at_half_the_vocabulary_and_never_under_the_default():
    from kyojin_core.spec.heads.draft_vocab import ALIGN, DEFAULT_N, cut_rows
    assert cut_rows(262144) == 131072 and cut_rows(151936) == DEFAULT_N and cut_rows(248320) % ALIGN == 0
    assert cut_rows(DEFAULT_N) == cut_rows(32000) == 0


def test_a_dense_16_bit_head_gives_the_drafts_a_4_bit_copy_never_an_8_bit_one(monkeypatch):
    from types import SimpleNamespace as NS
    from kyojin_core.spec.heads import mtp_head as M
    V, D, asked = 131072, 1024, []
    dense, handle = NS(shape=(V, D), device="cuda"), NS(shape=(V, D), device=None, fmt="bf16")
    be = NS(draft_head_q8=lambda w, v, bits: asked.append((w, v, bits)) or "q4k", Wraw=lambda w: dense)
    free = [1 << 40]
    monkeypatch.setattr(M.caps, "on_accel", lambda d: d == "cuda")
    monkeypatch.setattr(M.caps, "alloc_free_bytes", lambda d: free[0])
    assert M.packed_copy(be, handle, V) == "q4k" and asked == [(dense, V, 4)]      # a stored handle is read as the device matrix
    assert M.packed_copy(be, NS(shape=(V, 1000), device="cuda"), V) is None        # a width the 4-bit blocks cannot hold
    assert M.packed_copy(be, NS(shape=(V, D), device="cpu"), V) is None
    free[0] = 1 << 30
    assert M.packed_copy(be, dense, V) is None                                     # no room: the drafts keep the stored head
    free[0], be.draft_head_q8 = 1 << 40, lambda w, v, bits: ("int8", "scale")
    assert M.packed_copy(be, dense, V) is None
