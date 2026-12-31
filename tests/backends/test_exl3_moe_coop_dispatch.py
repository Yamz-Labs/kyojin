"""Coop-kernel dispatch of moe_experts_dec / moe_experts_coop (CPU, a fake ext: no GPU needed): eligibility, argument order, scratch sizing, fallbacks."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as EK  # noqa: E402
from kyojin_core.weights.exl3_stack import CB_MCG, CB_MUL1  # noqa: E402


class FakeExt:
    def __init__(self, coop=True):
        self.calls = []
        if coop:
            self.exl3_moe_coop = self._coop

    def _coop(self, *a):
        self.calls.append(a)
        out = a[-4]
        out.fill_(1.0)


def _stk(groups=((4.0, 4.0),), H=512, I=256, cbk=CB_MUL1):
    t = tuple(torch.arange(8, dtype=torch.long) for _ in range(3))
    return SimpleNamespace(groups=list(groups), H=H, I=I, cbk=cbk, tabs={"g": t, "u": t, "d": t})


def test_eligibility(monkeypatch):
    e = FakeExt()
    assert EK.coop_eligible(e, _stk(), 1, 8, 0.0, 0.0)
    assert EK.coop_eligible(e, _stk(), EK.coop_rows(8), 8, 0.0, 0.0)
    assert not EK.coop_eligible(e, _stk(), EK.coop_rows(8) + 1, 8, 0.0, 0.0)       # more rows than the scratch
    assert not EK.coop_eligible(e, _stk(groups=((4.0, 4.0), (3.0, 4.0))), 1, 8, 0.0, 0.0)   # mixed K: the grouped dec path
    assert not EK.coop_eligible(e, _stk(groups=((2.5, 4.0),)), 1, 8, 0.0, 0.0)               # a half-bit K is not a coop instance
    assert not EK.coop_eligible(e, _stk(), 1, 8, 1.0, 0.0)                                   # SiTU
    assert not EK.coop_eligible(FakeExt(coop=False), _stk(), 1, 8, 0.0, 0.0)                 # extension built without it
    assert EK.coop_rows(8) == 32 and EK.coop_rows(64) == 4 and EK.coop_rows(300) == 0


def test_coop_call_layout_and_scratch(monkeypatch):
    e, stk, bufs = FakeExt(), _stk(H=512, I=256, cbk=CB_MCG), {}
    x = torch.zeros(3, 512, dtype=torch.half)
    sel = torch.zeros(3, 8, dtype=torch.long)
    w = torch.ones(3, 8, dtype=torch.half)
    out = EK.moe_experts_coop(e, stk, x, sel, w, bufs, 7.0)
    assert out.shape == (3, 512) and out.dtype == torch.float32 and float(out.min()) == 1.0
    a = e.calls[0]
    assert a[3:5] == (-1, -1) and a[5] == 512                                         # no expert-range filter, Hi
    assert a[6:15] == (*stk.tabs["g"], *stk.tabs["u"], *stk.tabs["d"])                # gate / up / down pointer tables
    assert a[15:18] == (None, None, None) and a[18:21] == (4, 4, 4)                   # biases, Kg Ku Kd
    assert a[21] is True and a[22] is False and a[23] == 0 and a[24] == 7.0 and a[25] is True   # mcg, mul1, silu, act_limit, gated
    had_g, had_u, gu_g, gu_u, act, d_out, ctr, o = a[26:34]
    slots = 32 * 8
    assert had_g.shape == (slots, 512) and gu_u.shape == (slots, 256) and d_out.dtype == torch.float32 and o.shape == (32, 512)
    assert ctr.numel() == slots * 2 + 32 * 4 + 2 + (slots + 1) + slots                  # exl3_moe_coop_ctr_len(slots, rows, I, Ho)
    assert a[34:] == (None, None, 0)                                                  # sh_out, sh_gate_w, sh_event: none
    EK.moe_experts_coop(e, stk, x, sel, w, bufs, 0.0)
    assert len([k for k in bufs if k[0] == "coop"]) == 1                              # scratch allocated once, shared
    out[:] = 5
    again = EK.moe_experts_coop(e, stk, x, sel, w, bufs, 0.0)
    assert float(again.max()) == 1.0 and float(out.min()) == 5.0                       # each call owns its result: written in place, never a shared buffer
    assert "out" not in bufs[("coop", 32, 8, 512, 256)]
