from kyojin_core.engine import kv_budget as K

MIB = 2 ** 20


def test_margin_floor_and_row_activations():
    assert K.admit_margin(False, 0, 512) == 1024 * MIB and K.admit_margin(True, 0, 512) == 4096 * MIB
    assert K.admit_margin(False, 2.7 * MIB, 512) == 2.7 * MIB * 512        # 1 GiB < 512 x 2.7 MiB


def test_demand_counts_only_rows_still_to_allocate():
    act = [(1000, 600, 50, 0, False), (500, 800, 100, 0, False)]               # the second one already holds more rows than it wants
    kv, hard, need, owed = K.admit_demand(2.0, 100, 0.0, False, 300, act)
    assert kv == 2.0 * 300 + 2.0 * 400 and owed == 50 + 0
    assert hard == kv + 100 + owed and need == kv + 200 + owed


def test_drafter_rows_follow_spec_head_and_live_drafters():
    act = [(1000, 1000, 0, 200, False), (1000, 1000, 0, 0, False), (1000, 1000, 0, 0, True)]
    kv, *_ = K.admit_demand(0.0, 0, 1.0, True, 100, act)
    assert kv == 100 + 800 + 1000                                              # the new one + the drafter-capped active + the one with a drafter
    kv, *_ = K.admit_demand(0.0, 0, 1.0, False, 100, act)
    assert kv == 800 + 1000


def test_rocm_apu_b_8th_user_real_numbers_hold_only_by_margin():
    """W-GLUE 12-26 reproduction (CPU, no GPU): Nano rocm-apu-b, slots 8, ctx 12288. Server fit: fp16 0.8 GiB for 12288 x 8 rows (8738 B/row)
    in a room of 1.6 GiB after weights. Seven lanes hold their rows; the 8th asks for 12288. Unified APU margin = 4 GiB (admit_margin floor).
    The rule holds the 8th user while free (1.6 GiB) < hard + margin, and admits at the 61.5 GiB free of the launch line (pre-weights)."""
    G = 2 ** 30
    per = 0.8 * G / (12288 * 8)
    act = [(12288, 12288, 0, 0, False)] * 7
    kv, hard, need, owed = K.admit_demand(per, 0, 0.0, False, 12288, act)
    margin = K.admit_margin(True, 0, 512)
    assert margin == 4 * G
    assert not (hard <= 1.6 * G - margin)                     # 1.6 GiB room: HOLD (the 8.8 s wait)
    assert hard <= 61.5 * G - margin                          # the launch free line: admit


def test_admit_bytes_takes_the_margin_from_the_memory_numbers_and_evicts_before_it_queues():
    free, kept = {"b": 1500 * MIB}, [1]

    def ask(unified, running=1):
        ops = K.NoRoom(0, running)
        ops.kept, ops.spare = lambda: len(kept), lambda: set()
        ops.drop_kept = lambda: (kept.clear(), free.update(b=free["b"] + 4096 * MIB))
        return K.admit_bytes(MIB, 0, 0.0, False, 100, [], row_bytes=0, mix_rows=512, unified=unified,
                             dev_free=lambda _u: free["b"], ops=ops)

    assert ask(False) and kept                                # discrete: 1 GiB margin, 100 MiB fits in 1500 MiB
    assert ask(True) and not kept                             # unified: 4 GiB margin, the kept session goes first
    free["b"] = 0
    assert not ask(False) and ask(False, running=0)
