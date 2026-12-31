"""opprof cost of a packed MXFP4 expert stack (Nano shapes): bytes / FLOPs were ~0 because the stack object has no .nbytes"""
import sys, types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from types import SimpleNamespace  # noqa: E402

from kyojin_core.graph.packed_experts import PackedExperts  # noqa: E402
from opprof import cost as C  # noqa: E402


class _T:
    def __init__(self, n):
        self._n = n

    def numel(self):
        return self._n

    def element_size(self):
        return 1


def _Mx(E, N, K):
    """the shape and format of a layer's stack, no 850 MB of weights behind it"""
    plane = lambda n: SimpleNamespace(nbytes=n)  # noqa: E731
    st = PackedExperts(None, None, "mxfp4", shape=(E, N, K))
    st.q, st.scales = plane(E * N * K // 2), plane(E * N * K // 32)
    return st


def test_runtime_info_packed_experts():
    fmt, nb, sh = C.runtime_info(_Mx(512, 4096, 768))
    assert fmt == "mxfp4" and sh == (512, 4096, 768) and nb == 512 * 4096 * 768 * 17 // 32


def test_node_cost_nano_prefill_experts():
    E, FF, KI, D, K, T = 512, 4096, 768, 768, 10, 2048
    node = types.SimpleNamespace(block="moe_experts", params={"n_expert": E})
    winfo = {"gate": C.runtime_info(_Mx(E, FF, KI)), "down": C.runtime_info(_Mx(E, D, FF))}
    by, fl = C.node_cost(node, T, 0, winfo, K)
    assert abs(fl - 2.0 * T * K * (FF * KI + D * FF) / 1.0) / fl < 1e-9          # 2 T k (up + down params) = 258 GF per layer
    assert by > 0.99 * (E * (FF * KI + D * FF) * 17 / 32)                          # T=2048 x k=10 hits ~all 512 experts
