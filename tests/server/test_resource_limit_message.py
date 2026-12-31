"""is_handle_limit / is_oom / resource_limit_message: the exact cause of a device resource limit, KYOJIN_MEM_BUDGET_GIB named only when it is set."""
import pytest

from kyojin_core.engine.lanes import fail_end, is_handle_limit, is_oom, resource_limit_message

METAL = RuntimeError("[metal::malloc] Resource limit (499000) exceeded")
CUDA = RuntimeError("CUDA error: cudaErrorMemoryAllocation: out of memory")
HIP = type("OutOfMemoryError", (RuntimeError,), {})("HIP out of memory. Tried to allocate 2.00 GiB")
BUDGET = RuntimeError("prompt too long for the memory budget: 9000 tokens (KYOJIN_MEM_BUDGET_GIB)")


@pytest.mark.parametrize("exc", [METAL, CUDA, HIP])
def test_classified(exc):
    assert is_handle_limit(exc) or is_oom(exc)
    assert not (lambda e: is_handle_limit(e) or is_oom(e))(ValueError("bad shape"))
    assert is_handle_limit(METAL) and not is_oom(METAL) and is_oom(CUDA) and is_oom(HIP)


@pytest.mark.parametrize("env", [None, "0", "64"])
def test_message_cause(monkeypatch, env):
    monkeypatch.delenv("KYOJIN_MEM_BUDGET_GIB", raising=False)
    if env is not None:
        monkeypatch.setenv("KYOJIN_MEM_BUDGET_GIB", env)
    assert resource_limit_message(METAL).startswith("Metal buffer resource limit exceeded")
    for exc in (CUDA, HIP):
        assert resource_limit_message(exc).startswith("device out of memory")
    for exc in (METAL, CUDA, HIP):
        assert "KYOJIN_MEM_BUDGET_GIB" not in resource_limit_message(exc)
    msg = resource_limit_message(BUDGET)
    assert ("KYOJIN_MEM_BUDGET_GIB=64" in msg) == (env == "64")
    assert fail_end(CUDA) == ("memory", {"error": resource_limit_message(CUDA)})
    assert fail_end(METAL)[0] == "error"
