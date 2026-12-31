# SPDX-License-Identifier: MIT
"""BatchGraphEngine.warmup sizes the engine's single (speculative) session for the served ctx: the first long request no longer
grows the KV and recaptures every graph width inside its decode (RTX Q27 first 8K request 39.9 tok/s vs 53-56 for the next ones)."""

from kyojin_core.engine.state_iface import DecoderDiskState
import pytest

pytest.importorskip("torch")
from kyojin_core.server.batch_engine import BatchGraphEngine


class _Gs(DecoderDiskState):                                       # a drafting decoder (GraphSpec surface the warm-up reads)
    drafts = True

    def freeze_cost(self, ids, n_new=64):
        return None

    def _prefill_chunk(self, n=0):
        return 2048


class Dec(_Gs):
    def __init__(self, floor=0):
        self.reserve_floor = floor
        self.seen = None

    def warmup(self, ids, extra=64):
        self.seen = self.reserve_floor                               # the floor the warm-up reserves (and captures) at
        return {}


class Pool:
    max_ctx = 32768

    def __init__(self, dec):
        self.dec, self.n = dec, 0

    def open(self):
        self.n += 1
        return self.n

    def decoder(self, sid):
        return self.dec

    def stream(self, sid, ids, n):
        return []


def test_warmup_sizes_the_spec_session_for_the_served_ctx():
    want = 8192
    d = Dec()
    eng = BatchGraphEngine(Pool(d), slots=1, ctx=8192, log=lambda *a: None, warm_ids=[1, 2, 3])
    eng.warmup()
    assert d.seen == want and d.reserve_floor == want


def test_warmup_keeps_a_larger_floor_and_skips_decoders_without_one():
    d = Dec(floor=32768)                                             # a single-session pool already floors at max_ctx
    BatchGraphEngine(Pool(d), slots=1, ctx=8192, log=lambda *a: None, warm_ids=[1]).warmup()
    assert d.seen == 32768

    class Plain(_Gs):
        def warmup(self, ids, extra=64):
            return {}
    p = Plain()
    BatchGraphEngine(Pool(p), slots=1, ctx=8192, log=lambda *a: None, warm_ids=[1]).warmup()
    assert p.reserve_floor is None
