# SPDX-License-Identifier: MIT
"""PackMTPDrafter continues from a prefix hit that is not one of its marks (the live end of the previous request: prompt + generated tokens,
the cut of another user's prompt): RTX Q27 matrix_bench hits 8154 / 8153 / 8155 after an 8123-token prompt, so the 4 users and the 32K
request decoded plain (~42 tok/s vs ~60). The drafter keeps references to its last verified taps; h_{cached-1} comes from them (or from
the queue) when its tokens match ids[:cached], so the pairs it binds are the ones a fresh read would bind."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.heads import mtp_gqa as MG  # noqa: E402


class DummyMTP:
    def __init__(self):
        self.D = 4
        self.be = type("B", (), {"dev": "cpu"})()
        self.state = {"kv": {"kk": torch.zeros(1, 512, 4), "vv": torch.zeros(1, 512, 4), "n": 0}}
        self.committed = []

    def reset(self):
        self.state["kv"]["n"] = 0

    def set_n(self, n):
        self.state["kv"]["n"] = int(n)

    def ensure(self, need, dev):
        pass

    def forward(self, tok, hidden, pos, head="last", group=None):
        self.committed.append((tok.tolist(), pos.tolist(), hidden.clone()))
        self.state["kv"]["n"] = int(pos[-1]) + 1
        return None, hidden


def tap(j):
    """the trunk tap of row j (a function of the row: what a fresh read computes again)"""
    return torch.full((1, 4), float(j))


def serve(dr, prompt, gen, start=0):
    """one request: prompt rows start .. len - 1 fed, then `gen` decode rounds of one verified token each (taps of the new row fed, token pushed)"""
    dr.state.n_ctx = start
    dr.feed(torch.cat([tap(j) for j in range(start, len(prompt))]))
    for t in gen:
        dr.push([t])
        p = dr.pending()
        assert p is not None
        dr.state.n_ctx = len(dr.ids) - 1
        dr.feed(tap(len(dr.ids) - 1))
    dr.push([7])                                                       # the last emitted token: its row is never read in this request


@pytest.fixture
def dr():
    d = MG.PackMTPDrafter(DummyMTP(), depth=3, graph=False)
    d.reset(list(range(100, 140)))
    d.mark_prefix(40, tap(39))
    serve(d, d.ids, [1, 2, 3, 4, 5, 6])
    return d


@pytest.mark.parametrize("cached", [46, 45, 44, 41, 40, 30])
def test_hit_without_mark_continues_from_the_kept_tap(dr, cached):
    ids = dr.ids[:cached] + [55, 56, 57]
    assert dr.can_reuse_prefix(ids, cached)
    assert dr.reuse_prefix(ids, cached)
    assert dr.mv == cached - 1 and dr.m.state["kv"]["n"] == cached - 1
    assert len(dr.pend) == 1 and torch.equal(dr.pend[0], tap(cached - 1))   # pair (cached - 1) binds ids[cached] as in a fresh read
    dr.feed(torch.cat([tap(j) for j in range(cached, len(ids))]))       # the prefill of the new part
    dr.push([9])
    toks, H, P0 = dr.pending()
    assert P0 == cached - 1 and toks == ids[cached:] + [9]
    assert torch.equal(H, torch.cat([tap(j) for j in range(cached - 1, len(ids))]))


def test_other_tokens_refuse(dr):
    ids = dr.ids[:44] + [55]
    bad = list(ids)
    bad[10] = 0
    assert not dr.can_reuse_prefix(bad, 44)
    assert dr.can_reuse_prefix(dr.ids[:40] + [55], 40)                  # the mark still answers


def test_taps_past_a_rewind_are_dropped(dr):
    """after a rewind to 42 with other tokens, rows >= 42 of the old continuation are not the new tokens' taps"""
    old = list(dr.ids)
    ids = old[:42] + [77, 78, 79]
    assert dr.reuse_prefix(ids, 42)
    assert all(q0 + int(G.shape[0]) <= 42 for q0, G in dr._taps)
    assert not dr.can_reuse_prefix(old[:45] + [1], 45)


def test_clone_from_takes_the_tap(dr):
    dst = MG.PackMTPDrafter(DummyMTP(), depth=3, graph=False)
    dst.reset([])
    ids = dr.ids[:45] + [55]
    assert dst.clone_from(dr, ids, 45)
    assert torch.equal(dst.pend[0], tap(44)) and dst.mv == 44


@pytest.mark.parametrize("n", [11, 8, 3])
def test_real_head_drafts_after_a_tap_resume_equal_a_fresh_read(n):
    """PackMTPHead on CPU: request 1 (no mark), then a hit at n with other tokens after it: the drafts equal those of a drafter that read the
    second prompt from 0 with the same taps"""
    from tests.spec.test_m18_edges import CFG, CatRef, D, run_request, weights
    W = weights()
    mk = lambda: MG.PackMTPDrafter(MG.PackMTPHead(CatRef("cpu"), W, CFG), depth=3, graph=False)  # noqa: E731
    g = torch.Generator().manual_seed(3)
    ids1, h1 = torch.randint(0, 40, (12,), generator=g).tolist(), torch.randn(12, D, generator=g)
    ids2 = ids1[:n] + torch.randint(0, 40, (6,), generator=g).tolist()
    h2 = torch.cat([h1[:n], torch.randn(6, D, generator=g)])
    hit = mk()
    run_request(hit, ids1, h1)
    assert hit.reuse_prefix(ids2, n)
    hit.feed(h2[n:])
    hit.push([5])
    fresh = mk()
    fresh.reset(ids2)
    fresh.state.n_ctx = 0
    fresh.feed(h2)
    fresh.push([5])
    assert hit.propose(3) == fresh.propose(3)


def _kpool_dr(monkeypatch, gen=4300):
    """a head with a k-pool ring (block 4) whose kept-tap window (TAP_TAIL) moved far past the mark at 40"""
    d = MG.PackMTPDrafter(DummyMTP(), depth=3, graph=False)
    d.m.state["kpool"] = {"gt_buf": torch.zeros(4, 4), "ik_buf": torch.zeros(4, 4), "pk": torch.zeros(2048, 4), "n": 0}
    d.reset(list(range(100, 140)))
    serve(d, d.ids, [], start=0)
    d.mark_prefix(40, tap(39))
    for t in range(gen):
        d.push([t % 50])
        assert d.pending() is not None
        d.state.n_ctx = len(d.ids) - 1
        d.feed(tap(len(d.ids) - 1))
    d.push([7])
    return d


def test_block_taps_kept_with_the_mark_survive_the_tap_window(monkeypatch):
    """glm-max 128K reps: the prefix hit at the 64K mark found the head KV moved on and its taps evicted -> 'head KV not rewindable' -> full re-prefill + plain decode"""
    d = _kpool_dr(monkeypatch)
    assert d._row_at(39) is None                                          # the live tap window no longer holds the mark's block
    ids = d.ids[:40] + [55, 56]
    assert d._exact_refusal(ids, 40) is not None                          # the exact path cannot (k-pool ring moved on)
    assert d.can_reuse_prefix(ids, 40)                                    # the block taps kept with the mark let the soft resume recommit rows 36..39
    assert d.reuse_prefix(ids, 40)
    assert d.mv == 39 and d.m.state["kv"]["n"] == 39 and torch.equal(d.pend[0], tap(39))
    assert [c[1] for c in d.m.committed[-1:]] == [[36, 37, 38]] or d.m.committed[-1][1] == [36, 37, 38]


def test_without_block_taps_the_hit_is_refused(monkeypatch):
    d = _kpool_dr(monkeypatch)
    d._mtaps.clear()
    assert not d.can_reuse_prefix(d.ids[:40] + [55, 56], 40)
