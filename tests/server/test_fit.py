"""A runtime whose latent store slides pays a windowed MLA layer once, whatever the context."""
from kyojin_core.engine import ctx_plan as CP
from kyojin_core.graph.mla_state import window_store_rows

SPEC = {"kind": "kv", "kv_lora": 512, "rope_dim": 64}
STATES = {**{f"kv{i}": {**SPEC, "window": 512} for i in range(30)}, **{f"kv{i}": {**SPEC, "glob": True} for i in range(30, 42)}}


def test_windowed_layers_are_a_fixed_cost():
    c = CP.state_cost(STATES, {}, window_ctx=400000)
    assert c.per_token == 12 * 576 * 2 and c.fixed == 30 * 576 * 2 * window_store_rows(512)
    assert CP.state_cost(STATES, {}, window_ctx=1000).fixed == 30 * 576 * 2 * 1016
    assert CP.state_cost(STATES, {}).per_token == 42 * 576 * 2          # a store that holds every row


def test_the_fit_test_uses_it():
    room = 4 * (12 * 576 * 2 * 400000 + 30 * 576 * 2 * window_store_rows(512))
    assert CP.fits(STATES, {}, room, "fp16", 400000, 4, window_ctx=400000)
    assert not CP.fits(STATES, {}, room, "fp16", 400000, 4)


def test_a_lone_only_drafter_keeps_the_single_sessions_hit():
    from types import SimpleNamespace
    from kyojin_core.server.batch_slots import BatchSlotsMixin
    dr = SimpleNamespace(slot_head=False, can_reuse_prefix=lambda ids, cached: cached <= len(ids))
    eng = SimpleNamespace(sid=1, pool=SimpleNamespace(sess={1: {"gspec": SimpleNamespace(dr=dr)}}), _feed=lambda s: s)
    assert BatchSlotsMixin._single_continues(eng, [1, 2, 3], 2)
    assert not BatchSlotsMixin._single_continues(eng, [1, 2, 3], 0)
    dr.can_reuse_prefix = None                                         # a drafter with no prefix rule (tokens only)
    assert not BatchSlotsMixin._single_continues(eng, [1, 2, 3], 2)
    dr.can_reuse_prefix = lambda ids, cached: True
    dr.slot_head = True                                                # a batch head: the batch rules decide
    assert not BatchSlotsMixin._single_continues(eng, [1, 2, 3], 2)


def test_the_static_pooled_key_store_is_billed_per_block():
    spec, cfg = {"kind": "kpool", "kpool": 4}, {"index_head_dim": 128}
    assert CP.slot_cost(spec, cfg, window_ctx=400000) == ((128 * 4 + 4) / 4, 2 * 128 * 4 * 4, True)
    assert CP.slot_cost(spec, cfg)[0] == 2 * 128 * 4 + 128 * 2 / 4                        # an appending store: a key and a gate row per token
