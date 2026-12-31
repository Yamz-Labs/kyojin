"""Tests verifying sparse-indexer policy wiring across non-mlx_mla_dsa backends."""

from __future__ import annotations

from pathlib import Path

import pytest

from kyojin_core.engine.indexer_policy import VERIFY_MAX_ROWS, choose_indexer_path

_BACKENDS = Path(__file__).resolve().parents[2] / "kyojin_core" / "backends"


def test_one_selection_body_reads_the_policy():
    src = (_BACKENDS.parent / "graph" / "tokidx.py").read_text(encoding="utf-8")
    assert src.count("choose_indexer_path(T, N, K)") == 1
    for name in ("mlx_dsa_indexer", "torch_tokidx", "tokidx_static"):
        assert "choose_indexer_path" not in (_BACKENDS / f"{name}.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("rows,keys,fixed", [(1, 4, False), (1, 5, False), (1, 4, True), (2, 9, False), (64, 4, False)])
def test_every_key_store_goes_through_the_policy(rows, keys, fixed):
    """graph/tokidx.select: the store appends first, then the policy decides; a fixed-shape row is always selected"""
    from types import SimpleNamespace as NS

    from kyojin_core.graph.tokidx import KeyStore, select

    calls = []

    class Stop(Exception):
        pass

    class Store(KeyStore):
        def append(self, o, state, k, pos):
            calls.append("append")
            return keys

        def fixed_shape(self, T):
            return fixed

        def compact(self, q, N, K, streamed):
            raise Stop

    q = NS(shape=(rows, 8))
    short = choose_indexer_path(rows, keys, 4) == "short_ctx" and not fixed
    if short:
        assert select(None, Store(), {}, q, None, None, None, 4) is None
    else:
        with pytest.raises(Stop):
            select(None, Store(), {}, q, None, None, None, 4)
    assert calls == ["append"]


@pytest.mark.parametrize(
    ("rows", "n_keys", "topk", "expected"),
    [
        (1, 0, 2048, "short_ctx"),
        (1, 2048, 2048, "short_ctx"),
        (8, 1024, 2048, "short_ctx"),
        (16, 2048, 2048, "short_ctx"),
        (1, 2049, 2048, "decode_row"),
        (2, 2049, 2048, "verify_rows"),
        (VERIFY_MAX_ROWS, 131072, 2048, "verify_rows"),
        (VERIFY_MAX_ROWS + 1, 2049, 2048, "prefill_flat"),
        (64, 131072, 2048, "prefill_flat"),
    ],
)
def test_mlx_dsa_indexer_dispatch_invariants(rows, n_keys, topk, expected):
    path = choose_indexer_path(rows, n_keys, topk)
    assert path == expected
    assert (path == "short_ctx") == (n_keys <= topk)
    if n_keys > topk:
        assert (path == "prefill_flat") == (rows > VERIFY_MAX_ROWS)


def test_kpool_triton_short_ctx_matches_policy():
    src = (_BACKENDS / "kpool_triton.py").read_text(encoding="utf-8")
    assert "n == sc.shape[1]" in src
    for rows in (1, 2, VERIFY_MAX_ROWS, VERIFY_MAX_ROWS + 1, 64):
        for n in (1, 16, 64):
            assert choose_indexer_path(rows, n_keys=n, topk=n) == "short_ctx"


def test_tokidx_stream_cap_covers_short_ctx():
    src = (_BACKENDS.parent / "graph" / "tokidx_plan.py").read_text(encoding="utf-8")
    assert "CAP_MULT = 2" in src
    assert "if N <= cap or N < 8 * S:" in src
    for rows in (1, 2, VERIFY_MAX_ROWS, 16):
        assert choose_indexer_path(rows, n_keys=2048, topk=2048) == "short_ctx"


@pytest.mark.parametrize("T", [0, 1, 2, 8, 9, 64])
@pytest.mark.parametrize("N", [0, 1, 2047, 2048, 2049, 100000])
def test_torch_indexer_old_conditions_equal_policy(T, N):
    K = 2048
    path = choose_indexer_path(T, N, K)
    assert (N <= K) == (path == "short_ctx")                      # old: `if N <= top_k: return None`
    if N > K:
        assert (T > 8) == (path == "prefill_flat")                # old: `T > 8 and ...` chunk gate
