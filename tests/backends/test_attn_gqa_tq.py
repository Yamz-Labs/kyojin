"""ROCm/CUDA generic GQA attention (graph/gqa_block.attn_gqa_static): KYOJIN_TQ routes a fresh eager state to the shared kv/tq_static store."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import caps, torch_static_store as SS  # noqa: E402
from kyojin_core.backends.torch_tq import TorchTq  # noqa: E402
from kyojin_core.graph import gqa_block as GB  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.kv import tq_static as TQ  # noqa: E402

DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
HQ, HK, D = 8, 2, 128


def _qkv(T, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    mk = lambda h: torch.randn(T, h * D, generator=g).to(dev)
    return mk(HQ), mk(HK), mk(HK)


class _Be(TorchTq):
    gqa_ops, gqa_static_kern = get_ops("torch"), SS.RowsKern


def _call(st, q, k, v, n0, dev, allow=None, capturing=False, p0=None):
    p0 = n0 if p0 is None else p0
    st.setdefault("n", n0)
    pos = torch.arange(p0, p0 + q.shape[0], device=dev)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(caps, "capturing", lambda: capturing)
        return GB.attn_gqa_static(_Be(), q, k, v, pos, allow, n_head=HQ, n_kv=HK, head_dim=D, state=st)


@pytest.mark.parametrize("dev", DEVS)
def test_tq_on_matches_store_and_stays_tq(monkeypatch, dev):
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:32")
    q, k, v = _qkv(40, dev)
    st = {}
    a = _call(st, q[:32], k[:32], v[:32], 0, dev)
    assert TQ.is_tq(st) and st["n"] == 32 and a.shape == (32, HQ * D)
    ref = {}
    TQ.alloc(ref, 64, HK, D, TQ.config(), torch.device(dev))
    r = TQ.attend(ref, q[:32], k[:32], v[:32], 0, n_head=HQ, n_kv=HK, head_dim=D, op=TorchTq().attn_tq_decode)
    assert torch.allclose(a, r, atol=1e-5)
    for n in range(32, 40):                                                        # decode rows on the TQ state
        o = _call(st, q[n:n + 1], k[n:n + 1], v[n:n + 1], n, dev)
        assert o.shape == (1, HQ * D) and torch.isfinite(o).all() and st["n"] == n + 1


@pytest.mark.parametrize("dev", DEVS)
def test_tq_off_or_unfit_keeps_fp16_path(monkeypatch, dev):
    q, k, v = _qkv(4, dev)
    monkeypatch.delenv("KYOJIN_TQ", raising=False)
    if dev == "cpu":                                                               # the split-K kernels are not on the CPU
        monkeypatch.setattr(SS.RowsKern, "_splitk", lambda self, q, K, V: q.half())
    fp16 = lambda st: "kk" in st and not TQ.is_tq(st)
    st = {}
    _call(st, q, k, v, 0, dev)
    assert fp16(st)
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:32")
    _call(st, q, k, v, 4, dev)
    assert fp16(st) and st["n"] == 8                                              # an fp16 state stays fp16
    mask = torch.ones(4, 4, dtype=torch.bool, device=dev).tril()
    for kw in (dict(capturing=True), dict(allow=mask), dict(p0=5)):               # inside a capture, under a mask, rows not at position 0
        st = {}
        _call(st, q, k, v, 0, dev, **kw)
        assert fp16(st), kw


def test_tq_state_refuses_capture_on_the_host_length_path(monkeypatch):
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:32")
    monkeypatch.setattr(TQ, "dev_enabled", lambda *a: False)
    q, k, v = _qkv(4, "cpu")
    st = {}
    _call(st, q, k, v, 0, "cpu")
    with pytest.raises(RuntimeError):
        _call(st, q[:1], k[:1], v[:1], 4, "cpu", capturing=True)


def test_rocm_graph_allowed_with_tq_on_the_device_path(monkeypatch):
    """KYOJIN_TQ no longer forces eager on ROCm when the device-length (capturable) TQ decode path is on; without it the old refusal stays"""
    from kyojin_core.backends.torch_tables import tq_off
    from kyojin_core.kv import tq_static as TQ
    monkeypatch.setenv("KYOJIN_TQ", "6:6:4:256")
    monkeypatch.setattr(TQ, "dev_enabled", lambda *a: True)
    assert tq_off()
    monkeypatch.setattr(TQ, "dev_enabled", lambda *a: False)
    assert not tq_off()
    monkeypatch.delenv("KYOJIN_TQ")
    assert tq_off()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA/ROCm device")
@pytest.mark.parametrize("T", [1, 4, 6, 8])
def test_tq_gqa_group_12_device_matches_cpu(monkeypatch, T):
    """24 q heads / 2 kv heads (group 12, D256; flashnext / qwen4_exp): the Triton decode / verify kernel matches the CPU reference store"""
    monkeypatch.setenv("KYOJIN_TQ", "4:4:4:32")
    hq, hk, d, n = 24, 2, 256, 300
    g = torch.Generator().manual_seed(3)
    mk = lambda r, h: torch.randn(r, h * d, generator=g)
    q, k, v = mk(n + T, hq), mk(n + T, hk), mk(n + T, hk)
    outs = []
    for dev in ("cpu", "cuda"):
        assert TQ.supported(hq, hk, d, TQ.config())
        st = {}
        TQ.alloc(st, 512, hk, d, TQ.config(), torch.device(dev))
        kw = dict(n_head=hq, n_kv=hk, head_dim=d, op=TorchTq().attn_tq_decode)
        TQ.attend(st, q[:n].to(dev), k[:n].to(dev), v[:n].to(dev), 0, **kw)
        pos = torch.arange(n, n + T, device=dev)
        outs.append(TQ.attend(st, q[n:].to(dev), k[n:].to(dev), v[n:].to(dev), n, pos=pos, **kw).cpu())
    assert torch.isfinite(outs[1]).all()
    cos = torch.nn.functional.cosine_similarity(outs[0], outs[1], dim=-1).min()
    assert cos > 0.999, float(cos)
