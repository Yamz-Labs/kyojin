"""ctx plan after load (server/mlx_engine.MlxEngine._verify_copy_bytes): a fixed (in-place updated) state whose kind's snapshot still references
its buffers costs one full copy per speculative verify step (MLX cannot update an array in place while another reference lives): the plan
counts it per sequence; a kind whose snapshot holds no array costs nothing; without speculation nothing is counted."""
import types

import pytest

mx = pytest.importorskip("mlx.core")


class _Fixed(dict):
    fixed = True


class _RefFixed(_Fixed):
    pass


def _engine(spec_depth, states):
    from kyojin_core.server import mlx_engine as ME
    eng = ME.MlxEngine.__new__(ME.MlxEngine)
    eng.spec_depth, eng.drafter = spec_depth, None
    eng.st = types.SimpleNamespace(ex=types.SimpleNamespace(state=states))
    return eng


def test_verify_copy_bytes(monkeypatch):
    from kyojin_core.spec import state_iface as SI

    class RefKind(SI.StateKind):                                   # snapshot = shallow copy: keeps the buffers alive
        name = "test_ref_fixed"

        def matches(self, state):
            return type(state).__name__ == "_RefFixed"

        def rewind(self, state, snap, keep):
            return True

    class PosKind(RefKind):                                        # position-indexed: no reference
        name = "test_pos_fixed"

        def matches(self, state):
            return type(state).__name__ == "_Fixed"

        def snapshot(self, state):
            return {}

    monkeypatch.setattr(SI, "KINDS", [RefKind(), PosKind()] + list(SI.KINDS))
    ref, pos, grow = _RefFixed(), _Fixed(), {"k": mx.zeros((64, 8), dtype=mx.float16)}
    ref["k"], ref["v"] = mx.zeros((1024, 8), dtype=mx.float16), mx.zeros((1024, 8), dtype=mx.float16)
    pos["k"] = mx.zeros((4096, 8), dtype=mx.float16)
    states = {"a": ref, "b": pos, "c": grow}                       # a growing (non-fixed) dict is never counted: its writes allocate anyway
    assert _engine(3, states)._verify_copy_bytes() == 2 * 1024 * 8 * 2
    assert _engine(0, states)._verify_copy_bytes() == 0            # no speculation: no verify copy
    assert _engine(3, {"b": pos, "c": grow})._verify_copy_bytes() == 0
