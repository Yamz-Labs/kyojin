# SPDX-License-Identifier: MIT
"""The context planner costs a packed KV row as the backend's store lays it out (backends/registry.kv_caps.kv_bytes_per_token)."""
import pytest

from kyojin_core.backends import registry
from kyojin_core.engine import ctx_plan as CP

GQA = {"kind": "kv", "n_kv": 8, "head_dim": 128}


@pytest.mark.parametrize("fmt", ["tq4", "q8"])
def test_planned_bytes_per_token_are_the_allocated_ones(fmt):
    pytest.importorskip("torch")
    from kyojin_core.kv import qc_static
    from kyojin_core.server.fit import kv_row_bytes
    st: dict = {}
    qc_static.alloc(st, 512, GQA["n_kv"], GQA["head_dim"], *CP.FORMATS[fmt], "cpu")
    planned = CP.slot_cost(GQA, {}, fmt, backend="cuda")[0]
    allocated = sum(st[k].nbytes for k in ("kk", "vv", "sk", "sv")) / st["kk"].shape[1]
    assert planned == allocated == kv_row_bytes({0: st})


def test_each_backend_costs_its_own_store():
    from kyojin_core.kv import tq_format
    for fmt in ("tq4", "q8"):
        kb, vb = CP.FORMATS[fmt]
        assert CP.slot_cost(GQA, {}, fmt, backend="mlx")[0] == tq_format.bytes_per_token(8, 128, kb, vb)
        for dev in ("cuda", "cuda:1", "rocm"):
            assert CP.slot_cost(GQA, {}, fmt, backend=dev)[0] == registry.kv_caps(dev).kv_bytes_per_token(8, 128, kb, vb)
    assert CP.slot_cost(GQA, {}, "tq4", backend="cpu")[0] == CP.slot_cost(GQA, {}, "fp16")[0]     # no packed store there


def test_the_fit_and_the_served_bytes_use_the_backend():
    states, n = {"a": dict(GQA)}, 1_000_000
    per = CP.state_cost(states, {}, "tq4", backend="cuda")
    assert per.per_token > CP.state_cost(states, {}, "tq4", backend="mlx").per_token
    need = int(per.per_token * n + per.fixed)
    assert CP.fits(states, {}, need, "tq4", n, backend="cuda") and not CP.fits(states, {}, need - 1, "tq4", n, backend="cuda")
    assert CP.served_bytes(states, {}, n, env={"KYOJIN_KV_BITS": "4,4"}, backend="cuda") == need
