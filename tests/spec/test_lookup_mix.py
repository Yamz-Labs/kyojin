"""LookupMixDrafter (head + prompt lookup): copy matches draft long (padded to the verify bucket), else the head drafts; the greedy text never changes."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec.lookup_mix import LookupMixDrafter, make_drafter
from kyojin_core.spec.copy_index import CopyIndex  # noqa: E402
from tests.spec.test_graph_spec_driver import ToyEx  # noqa: E402


class FakeHead:
    """a head that always drafts the same 3 tokens (mostly wrong) and records its calls"""
    depth = 3
    name = "fake"

    def __init__(self):
        self.state = SimpleNamespace(n_ctx=0)
        self.proposed = self.fed = 0
        self.seq = []

    def reset(self, ids):
        self.seq = list(ids)

    def push(self, toks):
        self.seq += list(toks)

    def feed(self, taps):
        self.fed += 1

    def propose(self, k):
        self.proposed += 1
        return [3, 3, 3][:k]


def test_index_match_extends_to_true_length():
    ix = CopyIndex((4, 3))
    ix.reset([1, 2, 3, 4, 5, 6, 7, 9, 1, 2, 3, 4])
    d, m = ix.match(5)
    assert d == [5, 6, 7, 9, 1] and m == 4
    ix.reset([8, 1, 2, 3, 4, 5, 0, 8, 1, 2, 3, 4])
    d, m = ix.match(3)
    assert d == [5, 0, 8] and m == 5
    assert CopyIndex((3,), min_match=1).match(3) == ([], 0)


def test_copy_round_pads_to_the_long_bucket_and_skips_the_head():
    h = FakeHead()
    dr = LookupMixDrafter(h, max_depth=7, min_match=4, min_draft=4)
    dr.reset([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4])
    d = dr.propose(7)
    assert len(d) == 7 and d[:3] == [5, 6, 7] and h.proposed == 0 and dr.n_lookup == 1     # 4 real tokens, padded
    dr.reset([1, 2, 3])
    assert dr.propose(7) == [3, 3, 3] and h.proposed == 1 and dr.n_head == 1                 # no match: the head, capped at its depth
    dr.reset([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4])
    assert dr.propose(3) == [3, 3, 3]                                                         # near the end (k < long bucket): head only
    assert dr.verify_rows == (1, 4, 8) and dr.depth == 7


def test_text_equals_plain_and_lookup_only():
    for head in (FakeHead(), None):
        dr = LookupMixDrafter(head, max_depth=7)
        gs = gsm.GraphSpec(ToyEx(), dr, [], depth=dr.depth, graph=False)
        for ids in ([1, 2, 3, 4], [5, 9, 2]):
            assert gs.generate(ids, 60) == gsm.PlainDecode(ToyEx(), graph=False).generate(ids, 60)
        assert dr.n_lookup > 0 and gs.acc > 0


def test_kill_flag(monkeypatch):
    h = FakeHead()
    monkeypatch.setenv("KYOJIN_SPEC_LOOKUP", "0")
    assert make_drafter(h) is h
    monkeypatch.setenv("KYOJIN_SPEC_LOOKUP", "1")
    assert isinstance(make_drafter(h), LookupMixDrafter)


def test_unset_flag_keeps_the_head_and_the_copies_of_the_controller(monkeypatch):
    """one default, the settings table's: unset = the controller copies, no every-round mix; 0 = nothing copies"""
    from kyojin_core import settings
    from kyojin_core.spec import binder, policy as P
    monkeypatch.delenv("KYOJIN_SPEC_LOOKUP", raising=False)
    h = FakeHead()
    assert make_drafter(h) is h and make_drafter(None) is None
    assert settings.get("KYOJIN_SPEC_LOOKUP") is True and P.policy_config()["ng_match"] == P.DEFAULTS["ng_match"] > 0
    assert P.SpecController(P.policy_config(), head_depth=1, cost=P.CostModel(), conf=True).ng is not None
    assert binder.copy_drafter_cls() is not None
    monkeypatch.setenv("KYOJIN_SPEC_LOOKUP", "0")
    assert make_drafter(h) is h and P.policy_config()["ng_match"] == 0
    assert P.SpecController(P.policy_config(), head_depth=1, cost=P.CostModel(), conf=True).ng is None
    assert binder.copy_drafter_cls() is None                                # no head and no copies: plain decode
    assert P.policy_config(ng_match=16)["ng_match"] == 16                   # a caller's own value wins


def test_greedy_decoder_calls_the_lookup_drafter_only_with_the_flag(monkeypatch):
    """the SHARED spec path (greedy_decoder, used by every session on every backend) wires the lookup: flag ON -> a LookupMixDrafter that really proposes copies"""
    monkeypatch.delenv("KYOJIN_SPEC_LOOKUP", raising=False)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    h = FakeHead()
    gs = gsm.greedy_decoder(ToyEx(), drafter=h)
    assert gs.dr is h                                                       # default OFF: the head alone
    monkeypatch.setenv("KYOJIN_SPEC_LOOKUP", "1")
    h = FakeHead()
    gs = gsm.greedy_decoder(ToyEx(), drafter=h)
    assert isinstance(gs.dr, LookupMixDrafter) and gs.dr.head is h and gs.depth >= 7
    gs.graph = False
    ids = [1, 2, 3, 4]
    assert gs.generate(ids, 60) == gsm.PlainDecode(ToyEx(), graph=False).generate(ids, 60)    # greedy text unchanged
    assert gs.dr.n_lookup > 0                                               # the lookup drafter was really called and copied
    gs2 = gsm.greedy_decoder(ToyEx())                                       # no head at all: lookup only
    assert isinstance(gs2.dr, LookupMixDrafter) and gs2.dr.head is None
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    assert isinstance(gsm.greedy_decoder(ToyEx(), drafter=FakeHead()), gsm.PlainDecode)    # the spec kill flag still wins


def test_make_drafter_keeps_controller_head_when_policy_on(monkeypatch):
    class ConfHead(FakeHead):
        def propose_conf(self, k):
            return [3] * k, [0.9] * k

    monkeypatch.setenv("KYOJIN_SPEC_LOOKUP", "1")
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "1")
    h = ConfHead()
    assert make_drafter(h) is h                                       # the controller owns the copy mode: no mix (it would disarm the controller)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")
    assert isinstance(make_drafter(h), LookupMixDrafter)             # policy off: the mix as before
    f = FakeHead()
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "1")
    assert isinstance(make_drafter(f), LookupMixDrafter)             # a head without propose_conf keeps the mix
    assert make_drafter(None).head is None
