# SPDX-License-Identifier: MIT
"""graph/block_exp.KV_PLANNED under a KV format the caller set (KYOJIN_MLA_KV=q8, KYOJIN_KV_BITS, KYOJIN_TQ): each store costed in the format it is served in."""
import pytest

from kyojin_core.engine import ctx_plan as CP
from kyojin_core.graph import block_exp as BX

LATENT = {"kind": "kv", "kv_lora": 512, "rope_dim": 64}
GQA = {"kind": "kv", "n_kv": 8, "head_dim": 128}
STATES = {"a": LATENT, "b": GQA}


def test_served_formats():
    assert CP.served_formats({}) == ("fp16", "fp16")
    assert CP.served_formats({"KYOJIN_MLA_KV": "q8"}) == ("fp16", "q8")
    assert CP.served_formats({"KYOJIN_KV_BITS": "8,8"}) == ("q8", "fp16")
    assert CP.served_formats({"KYOJIN_KV_BITS": "4"}) == ("tq4", "fp16")
    assert CP.served_formats({"KYOJIN_TQ": "6:5:4:256"}) == ("tq6", "fp16")
    assert CP.served_formats({"KYOJIN_KV_BITS": "16"}) == ("fp16", "fp16")


def test_the_latent_store_alone_shrinks_under_mla_q8():
    fp16 = CP.served_bytes(STATES, {}, 1000, 4, env={})
    q8 = CP.served_bytes(STATES, {}, 1000, 4, env={"KYOJIN_MLA_KV": "q8"})
    gqa = CP.served_bytes({"b": GQA}, {}, 1000, 4, env={})
    assert gqa == CP.served_bytes({"b": GQA}, {}, 1000, 4, env={"KYOJIN_MLA_KV": "q8"})
    assert gqa < q8 < fp16


@pytest.mark.parametrize("fmt", ["explicit", "engine-default"])
def test_the_plan_is_made_for_a_callers_format(monkeypatch, fmt):
    from kyojin_core.server import fit
    monkeypatch.setattr(BX, "KV_PLANNED", 0)
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    got = fit.plan_copies(STATES, {}, 1000, 4, fmt, free=100 << 30, log=lambda m: None)
    assert got == BX.KV_PLANNED == CP.served_bytes(STATES, {}, 1000, 4, window_ctx=1000) > 0


def test_the_mac_server_plans_too(monkeypatch):
    from kyojin_core.backends import mlx_memory as M
    monkeypatch.setattr(BX, "KV_PLANNED", 0)
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    monkeypatch.setattr(M, "states_room", lambda meta, log=print, **kw: (4096, STATES, 100 << 30))
    meta = type("Meta", (), {"cfg": {}})()
    assert M.plan_copies(meta, 1000, 4) == BX.KV_PLANNED == CP.served_bytes(STATES, {}, 1000, 4) > 0
    monkeypatch.setattr(M, "states_room", lambda meta, log=print, **kw: (4096, STATES, None))
    assert M.plan_copies(meta, 1000, 4, log=lambda m: None) == 0 == BX.KV_PLANNED


def test_both_server_paths_call_the_plan():
    """static: the torch path plans whatever the format's origin, the MLX path before its engine"""
    import inspect

    from kyojin_core.server import __main__ as S
    src = inspect.getsource(S)
    assert "plan_copies(states, raw, ctx, req_slots, fmt" in src and "plan_copies(meta, ctx, req_slots" in src
    assert src.index("plan_copies(meta, ctx, req_slots") < src.index("MlxEngine.from_pack(")
