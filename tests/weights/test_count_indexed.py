from kyojin_core.weights.source import count_indexed


def test_count_indexed():
    ws = {f"a.{i}.w" for i in range(4)} | {"a.7.w", "b.1.w"}
    assert count_indexed(ws, "a.{}.w") == 4
    assert count_indexed(ws, "a.{}.w", 1) == 3
    assert count_indexed(ws, "b.{}.w") == 0
    assert count_indexed(ws, "z.{}.w") == 0


def test_a_stack_of_dense_experts_is_not_read_to_learn_its_format():
    """is_exl3_stack() is asked of every weight of a captured step each time one is planned: a stack that builds [e] on the host (MxStack: MXFP4 to
    dense floats) must answer without building one (a second of host time per plan on a 28-layer hybrid MoE)"""
    from kyojin_core.weights.exl3_stack import is_exl3_stack
    from kyojin_core.weights.params_json import MxStack

    class Raw:
        shape = (4, 16)

    built = []
    st = MxStack(lambda name: Raw(), "layers.0", "w1", 8, to_tensor=lambda *a: None)
    st.dense = lambda e: built.append(e)
    assert not is_exl3_stack(st) and not built
