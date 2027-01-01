# SPDX-License-Identifier: MIT
"""Suite-wide hooks. The process guard (tests/proc_guard.py): a test that leaves a child process running is failed by name, the process killed.
The env guard (tests/env_guard.py): KYOJIN_* / EXL3_* / QWEN_* variables and torch's deterministic mode are restored after every test."""
import os

os.environ.setdefault("KYOJIN_SLOT_ARENA", "0")      # arena is default-on on CUDA: tests with fake pools opt in explicitly
from tests.env_guard import MODULE_ENV, _env_state_restored  # noqa: F401
from tests.proc_guard import _no_leaked_processes, pytest_configure, pytest_sessionfinish  # noqa: F401


import pytest  # noqa: E402
from tests.card_copies import _exact_card_copies  # noqa: E402,F401


def _caches_in_tmp(mp, tmp_path_factory) -> None:
    """the two caches the engine fills under the user's home: the disk tier (on by default on MLX) and the tokenizers built from a model file.
    Redirected where the path is read: KYOJIN_KV_DISK would turn the tier on for torch engines, XDG_CACHE_HOME is not read on macOS"""
    try:
        from kyojin_core.engine import kv_disk
        from kyojin_core.server import tok_dir
    except Exception:
        return
    made: list = []

    def root() -> str:
        if not made:
            made.append(str(tmp_path_factory.mktemp("kvdisk")))
        return made[0]
    mp.setattr(kv_disk, "default_root", root)
    mp.setattr(tok_dir, "_CACHE", str(tmp_path_factory.getbasetemp() / "gguf_tok"))


@pytest.fixture(scope="session", autouse=True)
def _session_caches_in_tmp(tmp_path_factory):
    """module- and session-scoped fixtures load engines before any per-test fixture runs"""
    with pytest.MonkeyPatch.context() as mp:
        _caches_in_tmp(mp, tmp_path_factory)
        yield


@pytest.fixture(autouse=True)
def _test_caches_in_tmp(monkeypatch, tmp_path_factory):
    """each test starts with an empty disk tier: no snapshot of an earlier one answers it"""
    _caches_in_tmp(monkeypatch, tmp_path_factory)


@pytest.fixture(autouse=True)
def _served_slots_restored():
    """graph_spec._SERVED_SLOTS is process-global (BatchGraphEngine sets it): a test that builds a multi-slot engine must not change the tight-VRAM chunk gates of the tests after it"""
    try:
        from kyojin_core.spec import graph_spec
    except Exception:
        yield
        return
    saved = list(graph_spec._SERVED_SLOTS)
    yield
    graph_spec._SERVED_SLOTS[:] = saved


@pytest.fixture(autouse=True)
def _mlx_memory_records_restored():
    """backends/mlx_memory keeps the process's memory records in module globals (the load's probe, the piece cost, the cache bounds): a test that
    plans or probes leaves its figures there, and the wired-memory bound of a later test would read them"""
    try:
        from kyojin_core.backends import mlx_memory as m
    except Exception:
        yield
        return
    names = ("CACHE_LIMIT", "CACHE_GOV", "CACHE_INFO", "PRESSURE", "PIECE", "PROBE", "HOT", "BESIDE", "BASELINE")
    saved = [(n, v, v.copy() if isinstance(v, (list, dict)) else v) for n, v in ((n, getattr(m, n)) for n in names)]
    yield
    for name, obj, was in saved:
        if isinstance(obj, list):
            obj[:] = was
        elif isinstance(obj, dict):
            obj.clear()
            obj.update(was)
        setattr(m, name, obj)


@pytest.fixture(autouse=True)
def _allocator_counters_follow_torch(monkeypatch):
    """a test that fakes torch.cuda.memory_allocated / memory_reserved / max_memory_allocated fakes the counters the engine reads (caps.allocator_bytes,
    which reads torch's statistics tree); untouched, the real read runs"""
    try:
        import torch
        from kyojin_core.backends import caps
    except Exception:
        yield
        return
    real, names = caps.allocator_bytes, ("memory_allocated", "memory_reserved", "max_memory_allocated")
    public = [getattr(torch.cuda, n) for n in names]

    def read(device=None, what="current"):
        if [getattr(torch.cuda, n) for n in names] == public:
            return real(device, what)
        active = torch.cuda.max_memory_allocated() if what == "peak" else torch.cuda.memory_allocated(device)
        return int(active), int(torch.cuda.memory_reserved(device))
    monkeypatch.setattr(caps, "allocator_bytes", read)
    yield


# --- MLX default device: process-global, and several test modules pin it to the CPU at import (`mx.set_default_device(mx.cpu)`). Left alone, the
# first such module collected turned every later MLX test (any file) into a CPU run: GPU-only gates (gemv_rows32.supported, ...) failed by collection order.
# Each module keeps the device it set at import for ITS tests; every other test sees the device the session started with.
_MLX_DEV: dict = {}
try:                                                             # the session's device, read before any module can change it
    import mlx.core as _mx0
    _MLX_DEV["base"] = _mx0.default_device()
except Exception:                                                # no mlx in this interpreter: nothing to pin
    pass


def _mlx_core():
    import sys
    return sys.modules.get("mlx.core")


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    flags = MODULE_ENV.flags()
    yield
    if isinstance(collector, pytest.Module):
        MODULE_ENV.collected(str(collector.path), flags)
    mx = _mlx_core()                                             # the module under collection may be the one importing mlx
    if isinstance(collector, pytest.Module) and mx is not None and "base" in _MLX_DEV:
        base = _MLX_DEV["base"]
        after = mx.default_device()
        if after != base:
            _MLX_DEV[str(collector.path)] = after
            mx.set_default_device(base)


def pytest_configure(config):
    config.addinivalue_line("markers", "own_process_card: loads a model on the card in a process of its own: runs before any other test")


def pytest_collection_modifyitems(items):
    """the tests that start a model in another process run first: later in the run this one holds most of the card for good (19 GiB reserved
    that empty_cache cannot return, after the attention tests), and the other process went out of memory"""
    items.sort(key=lambda item: item.get_closest_marker("own_process_card") is None)     # stable: the rest keeps its order


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    MODULE_ENV.enter(str(item.path))
    mx = _mlx_core()
    if mx is not None and "base" in _MLX_DEV:
        mx.set_default_device(_MLX_DEV.get(str(item.path), _MLX_DEV["base"]))


@pytest.fixture(autouse=True)
def _mlx_engine_on_a_machine_with_room(monkeypatch):
    """MlxEngine sizes its lanes and its prefix cache from the free memory of the machine: with a heavy neighbour the toy engines got no snapshot at all
    (0 cached tokens) or fewer lanes, and their tests failed by the load of the moment. They see 64 GiB free; a test that sets its own reading
    (mlx_memory.free_unified_bytes, MlxEngine._read_memory) keeps it."""
    if _mlx_core() is not None:
        from kyojin_core.backends import mlx_memory
        from kyojin_core.server.mlx_engine import MlxEngine
        read, real = MlxEngine._read_memory, mlx_memory.free_unified_bytes

        def fixed(self, active_fail=None):
            active, free, cache = read(self, active_fail)
            return active, 64 << 30 if free is not None and mlx_memory.free_unified_bytes is real else free, cache
        monkeypatch.setattr(MlxEngine, "_read_memory", fixed)
    yield


@pytest.fixture
def mlx_cpu():
    """the test compares MLX against a CPU / numpy reference at a tolerance the Metal GPU does not meet (fp32 matmul order): run it on the MLX CPU device"""
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)                  # tests/env_guard restores the session device after the test
    yield
