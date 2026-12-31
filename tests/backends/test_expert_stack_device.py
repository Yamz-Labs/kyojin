"""ExpertStack parts-device guard: a pack loaded on "cuda" holds its parts on cuda:<current>; torch.device("cuda") != torch.device("cuda:0"),
so the guard must compare resolved devices (else every stack refuses and MoE prefill falls back to the per-expert loop). Parts on another
index still refuse. CPU-only: fake parts carry a device attribute, device tables are built on the CPU."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import exl3_kernels as X  # noqa: E402
from kyojin_core.graph.exl3_experts import ExpertStack  # noqa: E402


class _Part:
    def __init__(self, dev):
        self.device = torch.device(dev)

    def data_ptr(self):
        return 4096


class _Mat:
    def __init__(self, n, dev):
        self._p = [{"trellis": _Part(dev), "suh": _Part(dev), "svh": _Part(dev)} for _ in range(n)]

    def get(self, e):
        return types.SimpleNamespace(op=types.SimpleNamespace(parts=self._p[e]))


@pytest.fixture
def cpu_tables(monkeypatch):
    import numpy as np
    from kyojin_core.weights.exl3_stack import StackShape
    n = 2
    monkeypatch.setattr(X, "_precheck_raw_stack", lambda g, u, d, purpose="any": StackShape((n, 32, 32, 0, [6] * n, [6] * n, [(3.0, 3.0)], True), np.full(n, 32, np.int32), True))
    monkeypatch.setattr(X.torch.cuda, "current_device", lambda: 0)
    orig = X.torch.as_tensor
    monkeypatch.setattr(X.torch, "as_tensor", lambda *a, device=None, **k: orig(*a, **k))
    from kyojin_core.graph.ops import get_ops                  # the pointer tables are sent to the stack's device: they stay on the host here
    monkeypatch.setattr(type(get_ops("torch")), "send", lambda self, a, dev: torch.from_numpy(np.ascontiguousarray(a)))
    return n


def test_cuda_alias_accepts_parts_on_current_index(cpu_tables):
    n = cpu_tables
    st = ExpertStack(X, _Mat(n, "cuda:0"), _Mat(n, "cuda:0"), _Mat(n, "cuda:0"), "cuda", purpose="prefill")
    assert set(st.tabs) == {"g", "u", "d"}
    assert len(st.keep) == 3 * n


def test_parts_on_other_index_still_refuse(cpu_tables):
    n = cpu_tables
    with pytest.raises(ValueError, match="parts live on cuda:1"):
        ExpertStack(X, _Mat(n, "cuda:1"), _Mat(n, "cuda:1"), _Mat(n, "cuda:1"), "cuda", purpose="prefill")
