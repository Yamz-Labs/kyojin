from kyojin_core.engine import kv_budget as KB

G = KB.GIB


def test_remaining_and_fmt():
    assert KB.remaining_bytes(None, 1) is None
    assert KB.remaining_bytes(10 * G, 2 * G, None, G) == 7 * G
    assert KB.fmt_gib(None) == "n/a" and KB.fmt_gib(3 * G // 2) == "1.5"


def test_plan_and_note_share_terms():
    tr, margin, usable = KB.slot_plan_terms(100 * G, 2 * G, 1024, None, False)
    assert tr == 1024 * KB.CHUNK_ROW_BYTES and margin == 8 * G and usable == 100 * G - tr - margin    # cache == transient: one buffer set
    assert KB.plan_slots(None, 100 * G, 10 * G, cap=4, pf_chunk=1024, cache_bytes=2 * G) == min(4, KB.lane_fit(usable, 10 * G))
    assert f"usable {KB.fmt_gib(usable)}" in KB.slot_budget_note(100 * G, 0, 2 * G, 10 * G, None, None, 1024)
    assert KB.slot_plan_terms(None, 0, 1024, 5, True) == (5, None, None)


def test_tight_machine_keeps_its_slots():
    """198 GiB of weights, 23.4 GiB free, 8 GiB allocator cache, 7.7 GiB measured prefill peak, 0.3 GiB lanes: 8 slots and snapshot room,
    and the worst case (cache and transient stacked) stays under the free memory"""
    free, cache, tr, lane = int(23.4 * G), 8 * G, int(7.7 * G), int(0.3 * G)
    assert KB.plan_slots(8, free, lane, active_bytes=198 * G, ram_bytes=256 * G, cache_bytes=cache, pf_chunk=4096, transient=tr) == 8
    assert KB.snapshot_budget(free, cache, tr, 8 * G, 8 * lane, 64 * G) > 2 * G
    for c, t in ((8 * G, tr), (16 * G, 10 * G), (2 * G, 40 * G), (0, 0)):
        assert KB.plan_held(c, t, 8 * G) >= c + t and KB.plan_held(c, t, 8 * G) >= max(c, t) + 8 * G


def test_row_cache_budget_bytes():
    floor, cap = KB.ROW_CACHE_DEFAULT_BYTES, KB.ROW_CACHE_MAX_BYTES
    assert floor == 448 * KB.MIB and cap == 4 * G
    assert KB.row_cache_budget_bytes(None, env={}) == floor
    assert KB.row_cache_budget_bytes(0, env={}) == floor
    assert KB.row_cache_budget_bytes(2 * G, env={}) == floor
    assert KB.row_cache_budget_bytes(34 * G, env={}) == int(0.10 * 34 * G)
    assert KB.row_cache_budget_bytes(40 * G, env={}) == cap
    assert KB.row_cache_budget_bytes(128 * G, env={}) == cap
    assert KB.row_cache_budget_bytes(64 * G, env={KB.ROW_CACHE_ENV: "256"}) == 256 * KB.MIB
    assert KB.row_cache_budget_bytes(64 * G, env={KB.ROW_CACHE_ENV: "0"}) == 0
    assert KB.row_cache_budget_bytes(128 * G, env={KB.ROW_CACHE_ENV: "bad"}) == cap
