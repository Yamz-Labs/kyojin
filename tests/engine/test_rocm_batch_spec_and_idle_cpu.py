# SPDX-License-Identifier: MIT
"""An idle ROCm server must not keep a CPU core busy (the runtime's AsyncEventsLoop, ROCm/TheRock#7051). CPU only."""
from types import SimpleNamespace

import pytest

from kyojin_core.server import __main__ as cli


def test_the_idle_spin_switch_is_set_for_a_plain_server():
    env = {}
    cli.quiet_idle_runtime(env)
    assert env == {"ROCPROFILER_REGISTER_ENABLED": "0"}


@pytest.mark.parametrize("given", [{"ROCPROFILER_REGISTER_ENABLED": "1"}, {"ROCP_TOOL_LIBRARIES": "/x/tool.so"}, {"HSA_TOOLS_LIB": "/x/tool.so"}])
def test_a_profiler_or_the_callers_value_is_left_alone(given):
    env = dict(given)
    cli.quiet_idle_runtime(env)
    assert env == given


def test_the_server_sets_it_before_anything_else(monkeypatch):
    """the runtime reads it at init: main() sets it before it parses a flag, so before any device call"""
    seen = []

    def stop(*a, **k):
        seen.append(True)
        raise SystemExit(0)

    monkeypatch.setattr(cli, "quiet_idle_runtime", stop)
    with pytest.raises(SystemExit):
        cli.main(["--help-not-reached"])
    assert seen


def test_an_mtp_layer_graph_can_be_disabled_via_env(monkeypatch):
    """KYOJIN_SPEC_BATCH_MTP=0 disables batched MTP binding without reading any head weights"""
    from kyojin_core.spec import binder

    monkeypatch.setenv("KYOJIN_SPEC_BATCH_MTP", "0")
    monkeypatch.setattr(binder, "find_head", lambda *a, **k: pytest.fail("the head was looked for"))
    assert binder.bind_batch_mtp(object()) is None


def test_the_batch_explains_when_spec_head_is_absent():
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine

    said = []
    eng = SimpleNamespace(pool=SimpleNamespace(sess={1: {}}, spec_head=None), _spec_off=said.append, _head_only=lambda: False, _plan_ctx=0)
    slot = SimpleNamespace(sid=1, pick=None)
    BatchGraphEngine._init_slot_dr(eng, slot)
    assert said and "KYOJIN_SPEC_BATCH_MTP=0" in said[0]
