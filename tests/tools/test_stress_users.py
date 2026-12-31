"""CPU tests of tools/stress_users.py against its own mock server: token counting (content / reasoning_content / usage) and a mutant check."""
import argparse, os, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import stress_users as su


def _run(mode, n_users=3, n_new=12):
    srv, url = su.mock_server(mode)
    try:
        a = argparse.Namespace(mix=[5], prefix_share=0.5, prefix_words=5, n_new=n_new, timeout=30)
        import threading
        res, _ = su.wave(a, url, "mock", n_users, threading.Event())
    finally:
        srv.shutdown()
    return res


def test_content_chunks_counted():
    assert [r["tokens"] for r in _run("content")] == [12] * 3


def test_reasoning_only_stream_counted():
    r = _run("reasoning")
    assert [x["tokens"] for x in r] == [12] * 3 and all(x["err"] is None and x["tps"] for x in r)


def test_usage_completion_tokens_preferred():
    assert [r["tokens"] for r in _run("usage")] == [24] * 3          # 12 chunks, usage says 24


def test_mutant_without_reasoning_counting_is_caught(monkeypatch):
    """the old counter (content only) yields 0 tokens on a reasoning-only stream: this test proves the assertions above can fail"""
    src = open(su.__file__).read()
    assert 'dl.get("content") or dl.get("reasoning_content")' in src
    mutant = src.replace('dl.get("content") or dl.get("reasoning_content")', 'dl.get("content")')
    ns = {"__name__": "stress_mutant"}
    exec(compile(mutant, "stress_mutant", "exec"), ns)
    srv, url = ns["mock_server"]("reasoning")
    try:
        import threading
        a = argparse.Namespace(mix=[5], prefix_share=0.5, prefix_words=5, n_new=12, timeout=30)
        res, _ = ns["wave"](a, url, "mock", 2, threading.Event())
    finally:
        srv.shutdown()
    assert sum(r["tokens"] for r in res) == 0
