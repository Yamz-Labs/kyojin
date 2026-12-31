"""SessionPool.chunk: rows per prefill forward = the constructor's chunk, else KYOJIN_PREFILL_CHUNK (read per call), else 2048 (CPU, tiny qwen3_5)."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(__file__))
from test_prefix_snapshot import _qpool  # noqa: E402


def test_default_2048(monkeypatch):
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)
    assert _qpool(chunk=None).chunk == 2048


@pytest.mark.parametrize("env,want", [("4096", 4096), ("8192", 8192), ("0", 2048), ("junk", 2048), ("", 2048)])
def test_env_read_per_call(monkeypatch, env, want):
    pool = _qpool(chunk=None)                                    # built before the env is set: the served profile applies it with setdefault later
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", env)
    assert pool.chunk == want


def test_explicit_chunk_wins(monkeypatch):
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "4096")
    pool = _qpool(chunk=16)
    assert pool.chunk == 16
    pool.chunk = 32
    assert pool.chunk == 32


def test_prefill_forwards_follow_the_env(monkeypatch):
    pool = _qpool(chunk=None, max_ctx=256)
    sid = pool.open()
    sizes, run = [], pool.run
    pool.run = lambda ex, part, p0: (sizes.append(len(part)), run(ex, part, p0))[1]
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "24")
    lg = pool.prefill(sid, list(range(1, 61)))
    assert sizes == [24, 24, 12] and pool.sess[sid]["pos"] == 60 and lg is not None
