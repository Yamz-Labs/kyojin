"""MlxStExpertStack.packs: the per-expert reads run on load_workers() threads (on by default). The Packs must come back in
expert order, identical to the serial path, and a non-quantised expert must still raise. Host only (no GPU, no pack on disk)."""
import threading
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx")

from kyojin_core.backends.mlx_pack_backend import MlxStExpertStack


class _Owner:
    def __init__(self, bad=None):
        self.ws = {f"e{i}": i for i in range(64)}
        self.bad = bad
        self.threads = set()

    def st_linear_pack(self, t):
        self.threads.add(threading.get_ident())
        time.sleep(0.002 * ((t * 7) % 5))                     # uneven read times: a completion-order bug would reorder the experts
        if t == self.bad:
            return None
        return {"fmt": "nvfp4"}, SimpleNamespace(fmt="nvfp4", n=32, k=64, tag=t)


def test_packs_order_and_threads(monkeypatch):
    monkeypatch.setenv("KYOJIN_LOAD_THREADS", "8")
    o = _Owner()
    st = MlxStExpertStack(o, [f"e{i}" for i in range(64)])
    assert [p.tag for p in st.packs()] == list(range(64))
    assert len(o.threads) > 1


def test_packs_bad_expert_raises():
    st = MlxStExpertStack(_Owner(bad=37), [f"e{i}" for i in range(64)])
    with pytest.raises(ValueError, match="e37"):
        st.packs()
