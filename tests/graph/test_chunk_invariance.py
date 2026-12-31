# SPDX-License-Identifier: MIT
"""R15 invariants on the CPU toy pack of every pack family in tests/pack_families.REGISTRY (parametrised from the registry, no list by hand):

  (b) prefill is chunk-invariant: the same prompt prefilled in different chunk sizes gives the same last-row logits;
  (c) T=1 steps == prefill: prefill(ids[:-1]) then one T=1 decode step for the last token == prefill(ids) at the last row.
"""
import pytest

torch = pytest.importorskip("torch")
from tests import pack_families  # noqa: E402

FAMILIES = pack_families.families()


def _last(lg):
    return lg.detach().float().reshape(-1)[-lg.shape[-1]:].clone()


def _prefill(family, monkeypatch, ids, chunk, max_ctx=None):
    make, _ = pack_families.build(family, monkeypatch)
    pool = make(chunk=chunk, max_ctx=max_ctx or max(256, len(ids) + 8))
    sid = pool.open()
    try:
        return _last(pool.prefill(sid, ids))
    finally:
        pool.close(sid)


@pytest.mark.parametrize("family", FAMILIES)
def test_prefill_is_chunk_invariant(family, monkeypatch):
    make, ids = pack_families.build(family, monkeypatch)
    base = 16 if len(ids) >= 32 else 8
    chunks = (base, max(1, base // 2 - 1), len(ids))                # uneven chunks at the end + one whole-prompt pass
    outs = [_prefill(family, monkeypatch, ids, c) for c in chunks]
    for c, o in zip(chunks[1:], outs[1:]):
        assert torch.allclose(o, outs[0], atol=1e-5, rtol=1e-4), (family, chunks[0], c, (o - outs[0]).abs().max().item())


@pytest.mark.parametrize("family", FAMILIES)
def test_t1_steps_equal_prefill(family, monkeypatch):
    make, ids = pack_families.build(family, monkeypatch)
    full = _prefill(family, monkeypatch, ids, len(ids))
    make, _ = pack_families.build(family, monkeypatch)
    pool = make(chunk=16, max_ctx=max(256, len(ids) + 8))
    sid = pool.open()
    try:
        pool.prefill(sid, ids[:-1])
        step = _last(pool.decode_round({sid: ids[-1]})[sid])
    finally:
        pool.close(sid)
    assert torch.allclose(step, full, atol=1e-5, rtol=1e-4), (family, (step - full).abs().max().item())


@pytest.mark.parametrize("family", FAMILIES)
def test_two_runs_same_config_identical(family, monkeypatch):
    """R15(c): two runs of the same config give the same result (bit-identical on the deterministic CPU reference)."""
    make, ids = pack_families.build(family, monkeypatch)
    a = _prefill(family, monkeypatch, ids, 16)
    b = _prefill(family, monkeypatch, ids, 16)
    assert torch.equal(a, b), (family, (a - b).abs().max().item())
