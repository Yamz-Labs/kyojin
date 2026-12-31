"""Draft-only dense expert stacks (an MTP layer's bf16 experts, read by no trunk moe_experts block) are held as int8 rows + fp32 scales."""
import numpy as np
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

import kyojin_core.backends.torch_ref as tr
from kyojin_core.backends import torch_weights_backend as gt
from kyojin_core.weights import gguf_common as gt_cfg
from kyojin_core.graph.moe_block import MoeCall

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (triton)")


class _T:
    """a stored bf16 tensor: fmt, shape, view() -> raw uint8 bytes"""
    def __init__(self, a, name):
        self.name, self.fmt, self.shape = name, "bf16", tuple(a.shape)
        self._b = a.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint8).reshape(-1)

    def view(self):
        return self._b


class _WS(dict):
    def get(self, key, default=None):
        return dict.__getitem__(self, key) if key in self else default


def _bf16(*s, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*s, generator=g) * 0.05).to(torch.bfloat16)


class _LocT(_T):
    """the same stored tensor at a file location (weights.Tensor.loc): the mapped view must not be read"""
    def __init__(self, a, name, path, off):
        super().__init__(a, name)
        self.nbytes, self.loc = int(self._b.nbytes), (str(path), off)
        with open(path, "wb") as f:
            f.write(b"\x7f" * off + self._b.tobytes() + b"\x7f" * 64)

    def view(self):
        raise AssertionError("mapped view read: the file pages would stay cached next to the int8 copy")


def test_from_tensor_located_reads_nocache_bitwise(tmp_path, monkeypatch):
    """a located tensor is read by read_nocache chunk by chunk (never the mmap view): int8 rows and scales bitwise those of the in-memory bytes"""
    from kyojin_core.weights import residency
    a = _bf16(7, 12, 32, seed=3)
    want = gt.Q8DenseStack.from_tensor(_T(a, "blk.9.ffn_up_exps.weight"), "cpu", chunk=3)
    calls = []
    real = residency.read_nocache
    monkeypatch.setattr(residency, "read_nocache", lambda p, off, out: calls.append((off, out.nbytes)) or real(p, off, out))
    got = gt.Q8DenseStack.from_tensor(_LocT(a, "blk.9.ffn_up_exps.weight", tmp_path / "w.bin", 4096 + 6), "cpu", chunk=3)
    per = 12 * 32 * 2
    assert calls == [(4102, 3 * per), (4102 + 3 * per, 3 * per), (4102 + 6 * per, per)]
    assert torch.equal(got.t, want.t) and torch.equal(got.s, want.s)


def test_from_tensor_chunked_matches_rowwise_int8():
    a = _bf16(7, 12, 32)
    st = gt.Q8DenseStack.from_tensor(_T(a, "blk.9.ffn_up_exps.weight"), "cpu", chunk=3)
    assert st.t.dtype == torch.int8 and st.t.shape == (7, 12, 32) and st.s.shape == (7, 12)
    w = st.t.float() * st.s[..., None]
    assert torch.allclose(w, a.float(), atol=float(st.s.max()) * 0.51)
    x = torch.randn(2, 32)
    assert torch.allclose(st.mm(4, x), x @ w[4].T, rtol=1e-5, atol=1e-6)


def test_loader_keeps_trunk_stacks_and_quantizes_draft_stacks(monkeypatch):
    monkeypatch.setattr(gt_cfg, "_DRAFT_EXPERTS_Q8", True)
    trunk, draft = "blk.0.ffn_up_exps.weight", "blk.42.ffn_up_exps.weight"
    ws = _WS({trunk: _T(_bf16(4, 8, 16), trunk), draft: _T(_bf16(4, 8, 16, seed=1), draft)})
    get = gt.weights(ws, "cpu", expert_names=[trunk])
    assert isinstance(get(trunk), gt.LazyStack)
    assert isinstance(get(draft), gt.Q8DenseStack)
    monkeypatch.setattr(gt_cfg, "_DRAFT_EXPERTS_Q8", False)
    get = gt.weights(ws, "cpu", expert_names=[trunk])
    d = get(draft)
    assert isinstance(d, torch.Tensor) and d.dim() == 3


@cuda
@pytest.mark.parametrize("T", [1, 3])
def test_indexed_int8_matches_loop(T):
    g = torch.Generator().manual_seed(T)
    E, H, FF, K = 12, 256, 128, 4
    mk = lambda nm, *s: gt.Q8DenseStack.from_tensor(_T(_bf16(*s, seed=len(nm)), nm), "cuda")
    gate, up, down = mk("ga", E, FF, H), mk("upp", E, FF, H), mk("downn", E, H, FF)
    x = torch.randn(T, H, generator=g).cuda()
    sel = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).cuda()
    w = torch.softmax(torch.randn(T, K, generator=g), -1).cuda()
    be = tr.TorchRef("cuda")
    ref = tr._ref_loop(MoeCall(be, x, sel, w, act="swiglu_clamp@7.0", n_expert=E, down=down, gate=gate, up=up))
    got = be.moe_experts(x, sel, w, act="swiglu_clamp@7.0", n_expert=E, down=down, gate=gate, up=up)
    assert torch.allclose(got, ref, rtol=1e-3, atol=1e-4), (got - ref).abs().max()
