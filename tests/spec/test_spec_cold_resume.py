"""Cold head resume (GraphSpec._cold_resume): a prefix hit whose drafter refuses the reuse (kept taps / marks do not cover `cached`, pooled-block
rows it cannot rewind) used to be either a full re-read (GraphSpec.generate) or a PLAIN decode (SessionPool.can_spec_prefix False -> the batch
path): the long-context decode cell after a short-prompt turn ran at the plain rate on every machine whose drafter refused (Hy4 dec32K 0.50x V1).
Now the trunk keeps its hit and the head restarts on the rows read from `cached` in its own frame (head row 0 = prompt row cached).
Checked on CPU: greedy output with drafting on a refused hit == plain output, the trunk reads only rows >= cached, the head drafts, the cold head
is bit-identical to a fresh drafter that read the suffix, the frame stays shifted (no stale reuse) until a request without a hit, and
SessionPool.can_spec_prefix says yes for a GraphSpec whose drafter refuses."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from tests.spec.test_graph_mtp_resume import Toy  # noqa: E402
from tests.spec.test_spec_controller import Clock, Cost, Ex, f, plain  # noqa: E402


class TapEx(Ex):
    """the toy trunk (next token f(t)) with a tap that depends on the row: (3 t + p) % 13; records the first position of every pass"""
    def __init__(self, *a):
        super().__init__(*a)
        self.p0 = []

    def run(self, tokens, pos, head_rows="last"):
        o = super().run(tokens, pos, head_rows)
        self.p0.append(int(pos[0]))
        o["h"] = ((tokens * 3 + pos) % 13).float().reshape(-1, 1)
        return o


class Refuser(Toy):
    """a graph MTP drafter that refuses every prefix reuse (any reason: the GraphSpec path must not care which); a KV big enough for 512 new tokens"""
    def __init__(self, depth=3):
        super().__init__(depth)
        self.ex.state["kv"].update(kk=torch.zeros(1, 1024, 1), vv=torch.zeros(1, 1024, 1))

    def reuse_refusal(self, ids, cached):
        return "soft resume: kept taps miss rows"

    def can_reuse_prefix(self, ids, cached):
        return False

    def reuse_prefix(self, ids, cached):
        return False


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")
    monkeypatch.setitem(__import__("kyojin_core.spec.policy", fromlist=["DEFAULTS"]).DEFAULTS, "ng_match", 0)
    clock, cost = Clock(), Cost()
    ex = TapEx(clock, cost)
    return ex, (lambda dr: gsm.GraphSpec(ex, dr, ["h"], depth=3, graph=False))


def _turns(gs, ex, n1=40, n2=96):
    """turn 1: a 30-token prompt; turn 2: turn 1's prompt + reply + 20 new tokens, hit at the end of turn 1's prompt + reply"""
    p1 = [(5 * i + 1) % 61 for i in range(30)]
    o1 = gs.generate(p1, n1)
    assert o1 == plain(p1, n1)
    p2 = p1 + o1 + [(11 * i + 2) % 61 for i in range(20)]
    cached = len(p1) + len(o1) - 1
    ex.p0.clear()
    d0 = gs.drafted
    o2 = gs.generate(p2, n2, cached=cached)
    return p2, cached, o2, gs.drafted - d0


@pytest.mark.parametrize("n2", [96, 512])
def test_refused_hit_keeps_the_trunk_hit_drafts_and_stays_exact(world, n2):
    ex, mk = world
    gs = mk(Refuser())
    p2, cached, o2, drafted = _turns(gs, ex, n2=n2)
    assert o2 == plain(p2, n2)                                         # token-identical to plain decode
    assert min(ex.p0) == cached                                        # the trunk never read the prefix again
    assert drafted > 0 and gs.cold_n == 1                              # the head drafted on the hit
    assert gs._hb == cached and gs.dr.ids[:len(p2) - cached] == p2[cached:]


def test_cold_head_equals_a_fresh_drafter_on_the_suffix(world):
    ex, mk = world
    gs = mk(Refuser())
    p2, cached, _, _ = _turns(gs, ex, n2=1)                           # one token: the head holds exactly the prompt rows read from cached
    ref = Toy()                                                    # a fresh drafter that reads the suffix as its prompt (GraphSpec's one-chunk prefill)
    ref.reset(p2[cached:])
    ref.state.n_ctx = 0
    ref.feed(((torch.tensor(p2[cached:]) * 3 + torch.arange(cached, len(p2))) % 13).float().reshape(-1, 1))
    ref.push([f(p2[-1])])
    assert gs.dr.ids == ref.ids
    assert gs.dr.propose(3) == ref.propose(3)                          # commits the rows, then drafts
    a, b = gs.dr.ex.state["kv"], ref.ex.state["kv"]
    n = a["n"]
    assert n == b["n"] == len(p2) - cached + 1                         # rows past n: stale buffer of turn 1 (never read)
    assert torch.equal(a["kk"][:, :n], b["kk"][:, :n]) and torch.equal(a["vv"][:, :n], b["vv"][:, :n])


def test_shifted_frame_reuses_matching_prefix_and_resets_on_miss(world):
    ex, mk = world
    dr = Toy()
    gs = mk(dr)
    p1 = [(5 * i + 1) % 61 for i in range(60)]
    o1 = gs.generate(p1, 8)
    assert o1 == plain(p1, 8)
    # Force a cold resume at cached=20 on a diverging suffix
    p2 = p1[:20] + [(7 * i + 3) % 61 for i in range(30)]
    gs._cold_resume(p2, 20)
    assert gs._hb == 20 and dr.hb == 20 and dr.ids == p2[20:]
    # Prefill + decode on p2 in shifted frame (hb=20)
    ex.p0.clear()
    o2 = gs.generate(p2, 8, cached=20)
    assert o2 == plain(p2, 8)
    assert gs._hb == 20 and dr.hb == 20 and gs.cold_n == 2           # cached==hb (20<=20) cold-resumes once more, now head holds rows 20..57
    # Turn 3 continues p2 + o2 with cached=55 (> hb=20): MUST reuse in shifted frame without wiping head KV or incrementing cold_n!
    p3 = p2 + o2 + [(11 * i + 5) % 61 for i in range(10)]
    o3 = gs.generate(p3, 8, cached=55)
    assert o3 == plain(p3, 8)
    assert gs._hb == 20 and dr.hb == 20 and gs.cold_n == 2           # zero sticky wipe!
    # Turn 4 diverges before hb (cached=10 < hb=20): must cold-resume to hb=10
    p4 = p2[:10] + [(13 * i + 1) % 61 for i in range(25)]
    o4 = gs.generate(p4, 4, cached=10)
    assert o4 == plain(p4, 4)
    assert gs._hb == 10 and dr.hb == 10 and gs.cold_n == 3
    # Turn 5 with cached=0: back to unshifted frame (hb=0)
    gs.generate([1, 2, 3, 4], 4)
    assert gs._hb == 0 and dr.hb == 0 and dr.ids[:4] == [1, 2, 3, 4]


def test_session_pool_says_a_graphspec_continues_a_refused_hit():
    from kyojin_core.graph.sessions import SessionPool
    pool = SessionPool.__new__(SessionPool)
    dr = Refuser()
    pool.sess = {0: {"gspec": SimpleNamespace(dr=dr, cold_resume=True, drafts=True)}, 1: {"gspec": SimpleNamespace(dr=dr, drafts=True)}}
    ids = list(range(40))
    assert pool.can_spec_prefix(0, ids, 20)                            # GraphSpec: cold head resume
    assert not pool.can_spec_prefix(1, ids, 20)                        # a decoder without it: the drafter's answer (plain or re-read)
    assert not pool.can_spec_prefix(0, ids, 0) and not pool.can_spec_prefix(0, ids, 40)
    assert gsm.GraphSpec.cold_resume is True
