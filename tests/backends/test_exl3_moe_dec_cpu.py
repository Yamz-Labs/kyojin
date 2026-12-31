"""exl3_kernels.moe_experts_dec on CPU tensors with a fake extension: the orchestration around the launches (scratch, slicing, K groups) runs
without a GPU. A missing scratch line once reached the trunk because only GPU tests called this body."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import kyojin_core.ext as ext_mod  # noqa: E402
from kyojin_core.backends import exl3_kernels as EK  # noqa: E402
from kyojin_core.weights.exl3_stack import CB_MUL1  # noqa: E402


class _Ext:
    def __init__(self):
        self.calls = []

    def exl3_dec_moe(self, x, out, sel, w, *a):
        self.calls.append(("one", x.shape[0]))
        out.fill_(1.0) if not a[-5] else out.add_(1.0)

    def exl3_dec_moe_union(self, x, out, sel, w, *a):
        self.calls.append(("union", x.shape[0]))
        out.fill_(1.0)


def _stk(groups):
    t = (torch.zeros(4, dtype=torch.long),) * 3
    return SimpleNamespace(H=64, I=32, groups=groups, cbk=CB_MUL1, dev="cpu", tabs={"g": t, "u": t, "d": t},
                           gid=torch.zeros(4, dtype=torch.long), first=[0])


@pytest.mark.parametrize("rows,want", [(1, [("one", 1)]), (3, [("union", 3)]), (9, [("union", 9)]), (513, [("union", 512), ("one", 1)])])
def test_moe_experts_dec_runs_every_slice(monkeypatch, rows, want):
    ext = _Ext()
    monkeypatch.setattr(ext_mod, "load_ext", lambda: ext)
    monkeypatch.setattr(EK, "_ws", lambda dev: (torch.zeros(8), torch.zeros(8, dtype=torch.int), {}))
    owner = SimpleNamespace()
    x, sel, w = torch.randn(rows, 64), torch.zeros(rows, 2, dtype=torch.long), torch.ones(rows, 2)
    y = EK.moe_experts_dec(owner, x, sel, w, gate=None, up=None, down=None, stk=_stk([(4.0, 4.0)]))
    assert ext.calls == want and y.shape == x.shape and torch.equal(y, torch.ones_like(x))
    assert EK.stats(owner)["kernel"] == 1
