from kyojin_core.spec.state_iface import StateKind, register, rewind_states, snapshot_states, restore_states, KINDS


def test_append_kv_rewind():
    st = {"a": {"k": [0] * 8, "n": 3}}
    sn = snapshot_states(st)
    st["a"]["n"] = 8                                   # a 5-row call wrote rows 3..7
    assert rewind_states(st, sn, 2) and st["a"]["n"] == 5


def test_recurrent_needs_replay_and_restore():
    st = {"r": {"rec": [1.0]}}
    sn = snapshot_states(st)
    st["r"]["rec"] = [9.0]
    assert not rewind_states(st, sn, 1)
    restore_states(st, sn)
    assert st["r"]["rec"] == [1.0]


def test_unknown_slot_means_replay_and_custom_kind_wins():
    st = {"x": {"foo": 1}}
    sn = snapshot_states(st)
    assert not rewind_states(st, sn, 1)

    class Foo(StateKind):
        def matches(self, s): return "foo" in s
        def rewind(self, s, snap, keep): s["foo"] = snap["foo"] + keep; return True
    register(Foo())
    try:
        assert rewind_states(st, sn, 2) and st["x"]["foo"] == 3
    finally:
        KINDS.pop(0)
