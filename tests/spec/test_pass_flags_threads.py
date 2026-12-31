"""What a running pass tells the code inside it (state_iface: prefill_reach, verify_pass, head_last_row, head_pick, draft_fn) belongs to its thread: two engines in one
process do not see each other's. One value for the process gave test_kv_grow_prefill_once red once: prefill_end() was another engine's 111 outside any prefill."""
import threading

import pytest

from kyojin_core.spec import state_iface as SI


def _other_thread(enter, leave, ctx):
    """a thread inside ctx() from the moment `enter` is set until `leave` is"""
    def run():
        with ctx():
            enter.set()
            leave.wait(10)
    t = threading.Thread(target=run)
    t.start()
    assert enter.wait(10)
    return t


def test_a_prefill_of_another_thread_is_not_ours():
    enter, leave = threading.Event(), threading.Event()
    t = _other_thread(enter, leave, lambda: SI.prefill_reach(111))
    try:
        assert SI.prefill_end() == 0 and not SI.prefill_release_once()
        with SI.prefill_reach(50):
            assert SI.prefill_end() == 50 and SI.prefill_release_once() and not SI.prefill_release_once()
    finally:
        leave.set()
        t.join()
    assert SI.prefill_end() == 0


def test_overlapping_prefills_leave_nothing_behind():
    """ours opens first and closes first, inside the other's: the other must not put our end back when it closes"""
    enter, leave = threading.Event(), threading.Event()
    with SI.prefill_reach(50):
        t = _other_thread(enter, leave, lambda: SI.prefill_reach(111))
    leave.set()
    t.join()
    assert SI.prefill_end() == 0


@pytest.mark.parametrize("ctx,inside", [(SI.verify_pass, SI.in_verify), (SI.head_last_row, SI.in_head_last), (SI.head_pick, SI.in_head_pick), (SI.draft_fn, SI.in_draft_fn)])
def test_flags_of_another_thread_are_not_ours(ctx, inside):
    enter, leave = threading.Event(), threading.Event()
    t = _other_thread(enter, leave, ctx)
    try:
        assert not inside()
        with ctx():
            assert inside()
    finally:
        leave.set()
        t.join()
    assert not inside()
