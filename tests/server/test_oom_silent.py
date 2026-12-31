"""Out of device memory must never leave a reply going on wrong: no token read twice by the step launched ahead, no pick played twice (grammar,
penalties) in a plain or a drafted round, no state half put back. After every tick: the rows a session holds are the tokens it read, and the text
is the text of the run without a failure."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.lane_store_torch import TorchLaneStore  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.server.graph_engine import make_pick  # noqa: E402
from kyojin_core.server.structured import constrained_pick  # noqa: E402
from tests.server.test_structured import build  # noqa: E402

OOM = "CUDA out of memory. Tried to allocate 34.00 MiB"
GRAMMAR, TOK = build(None)                                            # any JSON object, over a toy vocabulary
V = len(TOK.toks)


class Pool:
    """a session's next logits depend on every token its rows hold; a row past `pos` is written again, as in a KV"""
    def __init__(self, n):
        self.rows, self.log, self.fail = {s: [s + 3] for s in range(n)}, [], 0
        self.sess = {s: {"ex": NS(state={"s": {"spec": {"kind": "kv"}, "k": torch.zeros(8), "n": 1}}, vision=None), "pos": 1} for s in range(n)}

    def _graph_ok(self, rows=0):
        return True

    def decode_batch(self, nxt, toks=None):
        self.log.append("fed" if toks is None else "ahead")
        out = {}
        for i, s in enumerate(nxt):
            del self.rows[s][self.sess[s]["pos"]:]
            self.rows[s].append(int(nxt[s] if toks is None else toks[i]))
            self.sess[s]["pos"] += 1
            g = torch.Generator().manual_seed(hash(tuple(self.rows[s])) % (1 << 31))
            out[s] = torch.randn(V, generator=g)
        if toks is not None and self.fail:                             # the rows are written, then no memory
            self.fail -= 1
            raise RuntimeError(OOM)
        return out

    def launch_ok(self, sids):
        return True

    def give_back(self, s):
        self.rows[s].pop()
        self.sess[s]["pos"] -= 1


class Host:
    def __init__(self, picks):
        n = len(picks)
        self.pool, self.stats, self._plain_rt, self._flying, self._bs = Pool(n), {}, {}, None, None
        self.live = [NS(sid=i, nxt=i + 1, dr=None, pick=picks[i], s=NS(max_new=99, n_gen=0, out=[])) for i in range(n)]
        self._lanes_set = self.live
        self.freed = 0

    def _lanes(self):
        return tuple(self.live)

    def _round_from(self, dec):
        return 0.0

    def _disarm(self, sid):
        pass

    def _free_for_retry(self):
        self.freed += 1


class Flaky:
    """a host pick that runs out of memory when told to"""
    armed = 0

    def __call__(self, row):
        if self.armed:
            self.armed -= 1
            raise RuntimeError(OOM)
        return int(row.argmax())


def _play(picks, ticks, arm=None):
    """`ticks` plain rounds; arm(host, k) may make round k fail -> per round (each lane's text, grammar state, penalized tokens)"""
    h = Host(picks)
    st, seen = TorchLaneStore(h), []
    for k in range(ticks):
        if arm is not None:
            arm(h, k)
        try:
            for ln, toks in st.decode(list(h.live)):
                ln.s.n_gen += 1
                ln.nxt = toks[0]
                ln.s.out.append(toks[0])
        except RuntimeError as exc:
            assert getattr(exc, "rewound", False), "an error the engine would end the replies on"
        flying = h._flying is not None
        for ln in h.live:                                             # the rows held are the tokens read, each once
            pos = h.pool.sess[ln.sid]["pos"]
            assert pos == 1 + ln.s.n_gen + flying, (k, ln.sid, pos, ln.s.n_gen)
            assert h.pool.rows[ln.sid][:pos] == [ln.sid + 3, ln.sid + 1, *ln.s.out][:pos], (k, ln.sid)
        seen.append([(list(ln.s.out), getattr(ln.pick, "box", {}).get("state"), list(getattr(getattr(ln.pick, "sp", None), "seen", ())))
                     for ln in h.live])
    return seen, h


def test_two_failures_of_the_step_launched_ahead_read_no_token_twice():
    ref, _ = _play([None, None], 8)

    def arm(h, k):
        if k == 3:
            h.pool.fail = 2
    got, h = _play([None, None], 8, arm)
    assert h.freed == 2 and not h.pool.fail and "ahead" in h.pool.log
    assert [lane[0] for lane in got[-1]] == [lane[0] for lane in ref[-1]][:2]


def _json_pick():
    return constrained_pick(GRAMMAR, Sampling(temperature=0.0), make_pick)


def _penalized_pick():
    return make_pick(Sampling(0.7, 1.0, 1, 0.0, seed=1, repetition_penalty=50.0))


@pytest.mark.parametrize("first", [_json_pick, _penalized_pick])
def test_a_second_lanes_failed_pick_plays_the_first_lanes_pick_once(first):
    ref, _ = _play([first(), Flaky()], 8)
    flaky = Flaky()

    def arm(h, k):
        if k == 0:                                                     # the first token: "{" cannot be written twice
            flaky.armed = 1
    got, h = _play([first(), flaky], 8, arm)
    assert h.freed == 1 and got == ref


@pytest.mark.parametrize("first", [_json_pick, _penalized_pick])
def test_the_pick_of_a_mixed_pass_is_played_once(first):
    rows = [torch.randn(V, generator=torch.Generator().manual_seed(i)) for i in range(2)]

    def pick(armed):
        flaky, one = Flaky(), first()
        flaky.armed = armed
        h = Host([one, flaky])
        toks = TorchLaneStore(h).picks(h.live, rows)
        return list(toks), getattr(one, "box", None), list(one.sp.seen)
    assert pick(1) == pick(0)


@pytest.mark.parametrize("first", [_json_pick, _penalized_pick])
def test_a_drafted_round_out_of_memory_puts_the_picks_back(first):
    """the round failed after a lane's grammar or penalties advanced: the plain round that follows picks as if it never ran"""
    from kyojin_core.spec.policy import AdaptGate
    gate = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        gate.ran(2, 0.05)
    gate.ad[2]["rows"] = 8
    pk = first()
    drs = [NS(depth=3, slot_head=True, pending=lambda: 5) for _ in range(2)]
    dec = [NS(sid=i, dr=d, pick=pk if i == 0 else None, nxt=1, s=NS(n_gen=0)) for i, d in enumerate(drs)]
    h = Host([None, None])
    h.pool.spec_head, h.pool.be, h.pool._batch_spec_ok = (None, ("h",)), NS(dev="cpu"), lambda: True
    for s in h.pool.sess.values():
        s["ex"].be = h.pool.be
    bs = {"sids": (0, 1), "execs": [h.pool.sess[i]["ex"] for i in (0, 1)], "drs": drs, "bp": None, "bd": NS(gf=None, SUBSET=True),
          "last": None, "hl": None, "vg": NS(graphs={}, has=lambda *a: True)}
    h._bs, h._bs_no_fit, h._bs_built, h._bs_wait, h._bs_len, h._bs_gates = bs, None, (0, 1), (None, 0), {}, {"adapt": gate}
    h._past_spec_bound, h._draft_rows_reclaimed, h._arena_bs = lambda *a: False, lambda *a: None, lambda *a: bs
    h._drafter_lost = lambda sl: None
    row = torch.randn(V, generator=torch.Generator().manual_seed(4))
    before = dict(getattr(pk, "box", {})), list(pk.sp.seen)
    plan = TorchLaneStore(h).spec_plan(dec)
    t = pk(row)                                                       # what the round played before it died
    assert (dict(getattr(pk, "box", {})), list(pk.sp.seen)) != before
    for s in h.pool.sess.values():
        s["pos"] += 4
    plan["on_error"](RuntimeError(OOM))
    assert [s["pos"] for s in h.pool.sess.values()] == [1, 1] and h.freed == 1
    assert (dict(getattr(pk, "box", {})), list(pk.sp.seen)) == before and pk(row) == t


def test_a_drafters_feed_out_of_memory_after_the_tokens_went_out_costs_the_drafter_only():
    """seen on the card: the round's rows and tokens were complete, the drafter's feed had no memory, and every reply in flight ended"""
    from kyojin_core.spec.batch_runner import DeviceVerify
    fed = []

    def no_memory(taps):
        raise RuntimeError(OOM)
    v = object.__new__(DeviceVerify)
    v.clone, v.bc = False, NS(rows=[0, 1], drafters=[NS(feed=no_memory), NS(feed=fed.append)])
    for i in range(2):
        v.feed(i, torch.zeros(1), [])
    assert v.unfed == {0} and len(fed) == 1


def test_a_state_that_cannot_be_written_back_raises():
    from kyojin_core.spec.state_iface import put_back
    with pytest.raises(RuntimeError, match="not put back"):
        put_back({"s": {"k": torch.zeros(2)}}, {"s": ("hook", "no such kind", None)})


# ---- the copy of the in-place states before a mixed pass: only where the pass may run out


def _engine(monkeypatch, free_mib, cached_mib=0):
    """a real engine over the test pool, on a card with `free_mib` free (and `cached_mib` in the allocator cache, which must not count)"""
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=4096, slots=4, log=lambda *a: None)
    card = {"free": free_mib << 20}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (card["free"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 1 << 30)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: (1 << 30) + (cached_mib << 20))
    monkeypatch.setattr(eng, "_host_mem_info", lambda: None)
    eng._row_bytes, eng._step_base = float(1 << 20), 100 << 20           # measured: 1 MiB a row beside 100 MiB a pass
    return eng, card


def test_a_mixed_pass_copies_states_only_where_it_may_run_out(monkeypatch):
    eng, card = _engine(monkeypatch, 768 + 100 + 512, cached_mib=4096)
    assert not eng._copy_ahead(512)                                      # it fits
    assert eng._copy_ahead(513)                                          # one row more than the free memory holds: the cache does not count
    eng._row_bytes = 0.0
    assert eng._copy_ahead(1)                                            # a row never measured


def test_unified_memory_copies_when_the_host_has_less_than_the_card_says(monkeypatch):
    eng, card = _engine(monkeypatch, 8000)
    monkeypatch.setattr(eng, "_unified", lambda: True)
    monkeypatch.setattr(eng, "_host_mem_info", lambda: (512 << 20, 24 << 30))
    assert eng._copy_ahead(64)


def test_after_a_failure_states_are_copied_until_the_requests_in_flight_are_done(monkeypatch):
    eng, card = _engine(monkeypatch, 8000)
    old, new = NS(s=NS()), NS(s=NS())
    eng.act = {0: old}
    eng._free_for_retry()
    eng.act = {0: old, 1: new}
    assert eng._copy_ahead(64)
    eng.act = {1: new}                                                   # the one that was there is done: newer ones do not hold the rule
    assert not eng._copy_ahead(64)


def test_a_lane_that_arrives_in_place_after_a_failure_does_not_hold_the_copy_rule(monkeypatch):
    """the engine keeps ONE set of lanes and changes it: what is noted at the failure must not follow it"""
    eng, card = _engine(monkeypatch, 8000)
    eng.act[0] = NS(s=NS(), sid=0, keep=False)
    eng._free_for_retry()
    del eng.act[0]                                                       # it left, another arrived, the same set
    eng.act[1] = NS(s=NS(), sid=1, keep=False)
    assert not eng._copy_ahead(64)


@pytest.mark.parametrize("copy", [True, False])
def test_a_pass_without_a_copy_names_what_is_lost(copy):
    from kyojin_core.server import batch_vram
    ex = NS(state={"s": {"conv": torch.zeros(4), "rec": torch.ones(4)}}, vision=None)
    ran = []

    def run():
        ran.append(1)
        ex.state["s"]["rec"] += 1                                        # written in place
        if len(ran) == 1:
            raise RuntimeError(OOM)
    if copy:
        batch_vram.retry_on_oom(run, [(ex, 8, 4)], lambda: None, copy=True)
        assert len(ran) == 2 and ex.state["s"]["rec"].tolist() == [2.0] * 4        # put back, then run once
    else:
        with pytest.raises(RuntimeError) as e:
            batch_vram.retry_on_oom(run, [(ex, 8, 4)], lambda: None, copy=False)
        assert len(ran) == 1 and e.value.rewound and e.value.lost == [ex]          # never run again on a half-written state
