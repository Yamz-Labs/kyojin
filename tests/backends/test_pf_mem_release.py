import pytest

torch = pytest.importorskip("torch")

import kyojin_core.ext as kyojin_ext
from kyojin_core.backends import exl3_kernels as EK
from kyojin_core.spec import state_iface as SI


class _Stk:
    H, I, n, cbk, groups = 128, 64, 4, 0, [(1.0, 1.0)]
    tabs = {k: (None, None, None) for k in "gud"}


class _Ext:
    def exl3_moe_prefill_wmma(self, x2, out, *a, **k):
        pass


def _run(cache, T=8):
    sel = torch.zeros(T, 2, dtype=torch.long)
    return EK.grouped_situ(torch.zeros(T, 128), sel, torch.zeros(T, 2), _Stk(), cache=cache)


def test_fused_scratch_reused_across_layers_and_released_after_prefill(monkeypatch):
    from kyojin_core.graph import sessions
    monkeypatch.setattr(sessions, "_alloc_keep", lambda: False)        # a ROCm iGPU host keeps its blocks by design
    owner = type("Owner", (), {"_k1": {"moe_pf_bufs": {("meta", "cpu", 4): ("keep_meta",)}}})()
    cache = owner._k1["moe_pf_bufs"]
    monkeypatch.setattr(kyojin_ext, "load_ext", lambda: _Ext())
    _run(cache)
    fused_keys = [k for k in cache if k[0] == "fused"]
    assert len(fused_keys) == 1
    buf = cache[fused_keys[0]][0]
    _run(cache, T=4)
    assert cache[fused_keys[0]][0] is buf                     # reused across MoE layers inside a prefill (0 alloc churn)
    sessions._release_pf_scratch(owner)
    assert [k for k in cache if k[0] == "fused"] == []        # released once prefill ends (0 bytes pinned at rest)
    assert ("meta", "cpu", 4) in cache


def test_like_and_inplace_clone_cpu():
    t = torch.arange(6.0).view(2, 3)
    c = SI._like(t, t)
    assert c is not t and torch.equal(c, t)
    assert SI._like(t, None) is not t
    st = {"S": t, "n": 3}
    out = SI._clone_inplace(st)
    assert set(out) == {"S"} and out["S"] is not t and torch.equal(out["S"], t)


def test_like_without_ref_uses_sibling_device():
    host = torch.ones(2, 3)
    sib = torch.empty(4, device="meta")              # stands for a live accelerator tensor of the slot
    out = SI._like(host, None, {"n": 3, "other": sib})
    assert out.device.type == "meta"
    assert SI._like(host, None, {"n": 3}).device.type == "cpu"
