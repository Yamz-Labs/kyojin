"""The measured spec controller (spec/policy.py SpecController) on CPU, with a synthetic head and a virtual clock.

Synthetic world: the target's greedy next token is f(tok); the head drafts the true chain, draft j survives with probability a(j) (conditional on
the drafts before it), so the acceptance process is known exactly; every executor pass / head call advances a virtual clock by a cost model
(verify ms by rows, head fill, per deep step) that the controller only sees through the backend clock hook. The test computes the best fixed depth
analytically from the same numbers and checks the controller lands there, turns spec off when acceptance ~0, comes back when it rises, keeps no
acceptance state between requests, and stays exact (greedy ids) whatever it drafts."""
import random

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec.policy import CostModel, expected, tier_keep  # noqa: E402

V = 64


def f(t):
    return (7 * int(t) + 3) % 61


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Cost:
    """virtual ms: verify(rows) = v1 for 1 row, jump + slope * (rows - 1) above; head fill, deep step"""
    def __init__(self, v1=20.0, jump=25.0, slope=0.7, fill=4.0, step=1.5):
        self.v1, self.jump, self.slope, self.fill, self.step = v1, jump, slope, fill, step

    def verify(self, rows):
        return self.v1 if rows == 1 else self.jump + self.slope * (rows - 1)


class Ex:
    def __init__(self, clock, cost):
        self.clock, self.cost = clock, cost
        self.be = type("Be", (), {"dev": "cpu"})()
        self.be.spec_clock = clock
        self.state = {"s": {"spec": {"kind": "kv"}}}

    def run(self, tokens, pos, head_rows="last"):
        st = self.state["s"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(1 << 14, dtype=torch.long), 0
        st["k"][pos] = tokens; st["n"] = int(pos[-1]) + 1
        if tokens.numel() <= 16:
            self.clock.t += self.cost.verify(int(tokens.numel())) * 1e-3
        nxt = torch.tensor([f(t) for t in tokens.tolist()])
        return {"logits": torch.nn.functional.one_hot(nxt, V).float()}


class Head:
    """a(j, n) = conditional acceptance of draft j when n tokens are in the text; conf: report p = a (calibrated) / 'flat' (0.5, says nothing) / None (no conf method)"""
    def __init__(self, clock, cost, acc, depth=3, seed=0, conf="cal"):
        self.clock, self.cost, self.acc, self.depth, self.r = clock, cost, acc, depth, random.Random(seed)
        self.ext, self.confmode = 0, conf
        self.state = type("S", (), {"n_ctx": 0})()
        self.seq, self._chain = [], None

    def reset(self, ids):
        self.seq = list(ids)

    def push(self, toks):
        self.seq += [int(t) for t in toks]

    def feed(self, taps):
        pass

    def _drafts(self, start, prev, n, alive):
        out, ps = [], []
        for j in range(start, start + n):
            a = self.acc(j, len(self.seq))
            alive = alive and self.r.random() < a
            t = f(prev) if alive else (f(prev) + 1) % V
            out.append(t); ps.append({"cal": a, "under": 0.3 * a}.get(self.confmode, 0.5))
            prev = t
        return out, ps, alive

    def propose(self, k):
        self.clock.t += self.cost.fill * 1e-3
        d, _, _ = self._drafts(0, self.seq[-1], self.depth, True)
        return d[:k]

    def propose_conf(self, k):
        self.clock.t += self.cost.fill * 1e-3
        d, ps, alive = self._drafts(0, self.seq[-1], self.depth, True)
        self._chain = (self.depth, d[-1], alive)
        return d[:k], ps[:k]

    def extend_conf(self, n):
        if self._chain is None or n <= 0:
            return [], []
        j, prev, alive = self._chain
        st = min(n, 1, self.depth + self.ext - j)
        if st <= 0:
            return [], []
        self.clock.t += self.cost.step * st * 1e-3
        d, ps, alive = self._drafts(j, prev, st, alive)
        self._chain = (j + st, d[-1], alive)
        return d, ps


class NoConf(Head):
    propose_conf = None
    extend_conf = None


def best_fixed(acc_fn, cost, maxd, s1, n=1000, conf=None):
    """analytic best fixed depth: tokens per ms of d drafts every round (d = 0 = plain).
    When conf is set, depths beyond trunk's raw-probability V1 keep cap (`tier_keep(ps, maxd)`) are not reachable."""
    rates = {0: 1.0 / cost.verify(1)}
    cap = maxd
    if conf is not None:
        ps = [{"cal": acc_fn(j, n), "under": 0.3 * acc_fn(j, n)}.get(conf, 0.5) for j in range(maxd)]
        cap = min(maxd, tier_keep(ps, maxd)[0])
    for d in range(1, cap + 1):
        e = expected([acc_fn(j, n) for j in range(d)])[-1]
        rates[d] = e / (cost.fill + cost.step * max(0, d - s1) + cost.verify(d + 1))
    return max(rates, key=rates.get), rates


def run(gs, clock, ids, n_new):
    t = {}

    def emit(_):
        t.setdefault("t0", clock.t)
    out = gs.generate(ids, n_new, emit=emit)
    return out, len(out) - 1, clock.t - t["t0"]


def build(monkeypatch, acc, cost=None, conf="cal", depth=3, maxd=7, pol="1", seed=0):
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", pol)
    monkeypatch.setitem(__import__("kyojin_core.spec.policy", fromlist=["DEFAULTS"]).DEFAULTS, "maxd", maxd)
    monkeypatch.setitem(__import__("kyojin_core.spec.policy", fromlist=["DEFAULTS"]).DEFAULTS, "ng_match", 0)
    clock, cost = Clock(), cost or Cost()
    H = NoConf if conf is None else Head
    dr = H(clock, cost, acc, depth=depth, seed=seed, conf=conf or "cal")
    gs = gsm.GraphSpec(Ex(clock, cost), dr, [], depth=depth, graph=False)
    return gs, clock, cost


def plain(ids, n):
    out = [f(ids[-1])]
    while len(out) < n:
        out.append(f(out[-1]))
    return out


SCEN = {
    "steep": lambda j, n: 0.95 if j < 3 else 0.25,        # best d = 3
    "deep": lambda j, n: 0.95,                            # best d = 7 (the cap)
    "short": lambda j, n: 0.9 if j < 1 else 0.3,          # best d = 1
    "lowish": lambda j, n: 0.6,                          # natural prose at 5K: drafting pays a little (fixed 3 > plain)
}


@pytest.mark.parametrize("name", list(SCEN))
@pytest.mark.parametrize("conf", ["cal", "flat", "under"])
def test_converges_to_the_best_depth(monkeypatch, name, conf):
    acc = SCEN[name]
    gs, clock, cost = build(monkeypatch, acc, conf=conf)
    ids = [5, 9, 1]
    out, n, ms = run(gs, clock, ids, 1500)
    assert out == plain(ids, 1500)                          # exact whatever it drafts
    bd, rates = best_fixed(acc, cost, 7, 3, conf=conf)
    got = n / ms
    hd = gs.pol_last.hist_d[len(gs.pol_last.hist_d) // 2:]
    mode = max(set(hd), key=hd.count)
    assert got >= 0.95 * rates[bd], (name, conf, got, rates)
    if name != "lowish":                                    # lowish: the rates of d = 2 .. 4 are within 2 %, only the rate is checked
        assert abs(mode - bd) <= (0 if conf == "cal" else 1), (name, conf, mode, bd, rates)


def test_position_acceptance_only_head(monkeypatch):
    """a head without a confidence method: the depth comes from the position table alone (capped at its own depth)"""
    acc = lambda j, n: 0.95 if j < 2 else 0.0
    gs, clock, cost = build(monkeypatch, acc, conf=None, depth=5, maxd=5)
    ids = [3, 4]
    out, n, ms = run(gs, clock, ids, 1500)
    assert out == plain(ids, 1500)
    bd, rates = best_fixed(acc, Cost(step=0.0), 5, 5)       # the whole chain costs one fill for this head
    hd = gs.pol_last.hist_d[len(gs.pol_last.hist_d) // 2:]
    assert bd == 2 and max(set(hd), key=hd.count) == 2
    assert n / ms >= 0.95 * rates[bd]


@pytest.mark.parametrize("conf", ["cal", "flat", None])
def test_turns_spec_off_when_acceptance_is_zero(monkeypatch, conf):
    acc = lambda j, n: 0.02
    gs, clock, cost = build(monkeypatch, acc, conf=conf)
    ids = [1, 2]
    out, n, ms = run(gs, clock, ids, 1500)
    assert out == plain(ids, 1500)
    st = gs.stats()
    assert st["plain_rounds"] > 5 * st["head_rounds"]
    assert n / ms >= 0.93 / cost.verify(1)                 # within the probe overhead of plain decode


@pytest.mark.parametrize("conf", ["cal", "flat", None])
def test_comes_back_when_acceptance_rises(monkeypatch, conf):
    acc = lambda j, n: 0.02 if n < 600 else (0.95 if j < 3 else 0.25)
    gs, clock, cost = build(monkeypatch, acc, conf=conf)
    ids = [7, 7]
    t = {}

    def emit(em):
        t.setdefault("t0", clock.t)
        if len(gs_out) < 1200 <= len(gs_out) + len(em):
            t["t1"] = clock.t
        gs_out.extend(em)
    gs_out = []
    out = gs.generate(ids, 3000, emit=emit)
    assert out == plain(ids, 3000)
    late = (len(out) - 1200) / (clock.t - t["t1"])
    bd, rates = best_fixed(lambda j, n: acc(j, 10 ** 6), cost, 7 if conf else 3, 3)
    if conf is None:                                         # a confless head stops at its own depth
        rates = {d: r for d, r in rates.items() if d <= 3}
        bd = max(rates, key=rates.get)
    assert late >= 0.93 * rates[bd], (late, rates)
    assert gs.stats()["probes"] >= 1


def test_no_acceptance_state_leaks_between_requests(monkeypatch):
    """request 1 ends with spec off (acceptance 0); request 2 on the same decoder (good acceptance) starts drafting at once with fresh tables;
    only the decoder's cost model (the hardware's) carries over"""
    st = {"a": 0.0}
    acc = lambda j, n: st["a"]
    gs, clock, cost = build(monkeypatch, acc)
    run(gs, clock, [1, 2], 600)
    p1 = gs.pol_last
    assert gs.stats()["plain_rounds"] > 0.9 * gs.stats()["rounds"]        # nothing accepted -> plain rounds
    st["a"] = 0.95
    out, n, ms = run(gs, clock, [4, 4, 4], 200)
    p2 = gs.pol_last
    assert p2 is not p1 and not p2.off and p2.hist_d[0] >= 1
    assert p2.n["probes"] == 1 and p2.n["off_rounds"] == 0 and not p2.gtok == 0      # its first round probes, wins, and drafting stays on
    assert gs.cost.gate_hint is None
    assert gs.cost is p1.cost is p2.cost and 1 in gs.cost.v
    assert out == plain([4, 4, 4], 200)


def test_controller_beats_or_matches_fixed_depth(monkeypatch):
    """fixed depth 3 (KYOJIN_SPEC_POLICY=0) vs the controller on the same synthetic processes: no scenario more than 2 % behind"""
    procs = dict(SCEN, low=lambda j, n: 0.3, mid=lambda j, n: 0.7, zero=lambda j, n: 0.02)
    for name, acc in procs.items():
        r = {}
        for pol in ("0", "1"):
            gs, clock, _ = build(monkeypatch, acc, pol=pol, seed=1)
            _, n, ms = run(gs, clock, [2, 3], 1500)
            r[pol] = n / ms
        # steep drops right after head_depth=3 (p_3=0.25): trunk probes 1 deep step (1.5 ms) before tier_keep trims back to 3 (~31.1/32.6 = 0.954)
        floor = 0.95 if name == "steep" else 0.98
        assert r["1"] >= floor * r["0"], (name, r)


def test_cost_model_interpolates_and_tracks_drift():
    c = CostModel()
    for _ in range(20):
        c.obs_verify(1, 20.0); c.obs_verify(5, 28.0)
    assert abs(c.verify(3) - 24.0) < 0.5 and abs(c.verify(7) - 32.0) < 0.5
    for _ in range(30):
        c.obs_verify(5, 38.0)                                 # the context grew: row 1 (unobserved here) drifts up with it
    assert c.verify(1) > 24.0
    c2 = CostModel(); c2.obs_verify(2, 30.0); c2.obs_verify(2, 30.0); c2.obs_verify(2, 1000.0)
    assert c2.verify(2) < 60.0                                # a capture / pause spike is clipped (the first pass is provisional, the second confirms it)


def test_cost_model_second_pass_spike_is_bounded():
    c = CostModel(); c.obs_verify(2, 30.0); c.obs_verify(2, 1000.0)    # the second pass replaces the provisional first one: still at most 3 x it
    assert c.verify(2) <= 90.0 + 1e-9
    c.obs_verify(2, 30.0)
    assert c.verify(2) < 90.0


# ---- the two measured profiles (the controller sees them only through the clock): reach = P(drafts 1..j all accepted)
ERNIE_REACH = (0.83, 0.52, 0.35, 0.21)                        # ERNIE Strix 32K head: E[tokens] = 1 + sum = 2.91 per 4-draft round
ERNIE_COND = [ERNIE_REACH[0]] + [ERNIE_REACH[j] / ERNIE_REACH[j - 1] for j in range(1, 4)]
PROFILES = {
    # name: (cost, conditional acceptance, expected decision)
    "ernie_as_given": (Cost(v1=60.0, jump=60.0, slope=7.5, fill=22.0, step=0.0), ERNIE_COND, "on"),     # verify(5) 90: 2.91 / 112 ms > 1 / 60
    "ernie_32k_slow": (Cost(v1=60.0, jump=60.0, slope=30.0, fill=22.0, step=0.0), ERNIE_COND, "off"),   # verify(5) 180: every d below 1 / 60
    "qwen27_rtx": (Cost(v1=21.5, jump=25.5, slope=0.7, fill=4.4, step=1.45), [0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5], "on"),
}


@pytest.mark.parametrize("conf", ["cal", None])
@pytest.mark.parametrize("name", list(PROFILES))
def test_measured_profiles_decision(monkeypatch, name, conf):
    """spec ON only where the measured round (draft + verify(d + 1)) beats E[tokens](d) plain steps; else d = 0 (plain) with probes"""
    cost, cond, want = PROFILES[name]
    depth = 4 if name.startswith("ernie") else 3
    acc = lambda j, n: cond[j] if j < len(cond) else 0.0
    gs, clock, _ = build(monkeypatch, acc, cost=cost, conf=conf, depth=depth, maxd=len(cond))
    out, n, ms = run(gs, clock, [1, 2], 1500)
    assert out == plain([1, 2], 1500)
    st = gs.stats()
    bd, rates = best_fixed(acc, cost, len(cond) if conf else depth, depth)
    if want == "off":                                      # no draft length beats the plain step: plain rounds (measured len 0) / off probes, never wide drafts
        assert bd == 0 and (st["off_rounds"] > st["head_rounds"] or st.get("plain_len_rounds", 0) > st["head_rounds"]), (st, rates)
        assert n / ms >= 0.97 / cost.verify(1)
    else:
        assert bd > 0 and st["off_rounds"] <= 0.05 * st["head_rounds"], (st, rates)
        assert n / ms >= 0.95 * rates[bd], (n / ms, rates)


def test_draft_graph_capture_and_eager_do_not_poison_cost_or_gate():
    """Draft GraphFn eager warmup (`seen`) or capture (`n_capture`) must not poison CostModel.fill or SpecController's rate gate."""
    from types import SimpleNamespace
    from kyojin_core.spec.policy import SpecController, _ncap

    class FakeClock:
        def __init__(self):
            self.t = 0.0
        def __call__(self):
            return self.t

    clk = FakeClock()
    gf = SimpleNamespace(n_capture=0, seen=0)

    class FakeDrafter:
        def __init__(self):
            self._g = {("c", 1): (gf, None)}
        def propose_conf(self, k):
            if gf.seen < 2:
                gf.seen += 1
                clk.t += 2.0        # 2000 ms JIT / warmup spike
            else:
                clk.t += 0.004      # 4 ms steady replay
            return [1, 2, 3][:k], [0.95, 0.9, 0.85][:k]
        def extend_conf(self, n):
            return [], []

    ctrl = SpecController(head_depth=3, conf=True, clock=clk)
    dr = FakeDrafter()
    assert _ncap(dr) == 0

    # Two eager warm-up rounds: must not record fill_ms or poison gms/ms
    for _ in range(2):
        assert ctrl.decide(10) == "head"
        d = ctrl.draft(dr, 10)
        assert len(d) == 3 and ctrl._dcap is True
        ctrl.observe(accepted=3, emitted=4, round_ms=25.0, drafted=3, captured=False)
    assert ctrl.cost.fill is None
    assert ctrl.ms == 0.0 and ctrl.gms == 0.0 and not ctrl.off

    # Steady replay round: records clean 4 ms fill and updates rates
    assert ctrl.decide(10) == "head"
    d = ctrl.draft(dr, 10)
    assert len(d) == 3 and ctrl._dcap is False
    ctrl.observe(accepted=3, emitted=4, round_ms=25.0, drafted=3, captured=False)
    assert ctrl.cost.fill is not None and abs(ctrl.cost.fill - 4.0) < 0.2
    assert abs(ctrl.ms - 29.0) < 0.2 and not ctrl.off


def test_mtp_gqa_drafter_prefix_reuse_exact_pairs():
    """PackMTPDrafter.mark_prefix + reuse_prefix rewinds KV to cached-1, queues saved h_{cached-1}, and binds pair (cached-1) to new suffix token ids[cached]."""
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter

    class DummyMTP:
        def __init__(self):
            self.D = 4
            self.be = type("B", (), {"dev": "cpu"})()
            self.state = {"kv": {"kk": torch.zeros(1, 64, 4), "vv": torch.zeros(1, 64, 4), "n": 0}}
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

    m = DummyMTP()
    dr = PackMTPDrafter(m, depth=3, graph=False)
    ids1 = [10, 11, 12, 13, 14, 15]
    dr.reset(ids1)
    h1 = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    dr.mark_prefix(4, h1[3:4])
    dr.state.n_ctx = 0
    dr.feed(h1)
    dr.push([99])
    # Simulate first draft round committing all 6 pairs (first 5 eagerly, last returned with P0=5, mn -> 6)
    toks, H, P0 = dr.pending()
    assert P0 == 5 and toks == [99] and dr.mv == 6
    assert m.committed[-1][0] == [11, 12, 13, 14, 15] and m.committed[-1][1] == [0, 1, 2, 3, 4]

    # Turn 2: prefix hit cached=4, diverges at index 4 (ids2[4] = 42 != 14)
    ids2 = [10, 11, 12, 13, 42, 43]
    assert dr.can_reuse_prefix(ids2, 4) is True
    assert dr.can_reuse_prefix([10, 11, 12, 99, 42, 43], 4) is False
    assert dr.reuse_prefix(ids2, 4) is True
    assert m.state["kv"]["n"] == 3 and dr.mv == 3

    # Feed new suffix taps h2[4:6] and first generated token 77
    h2_suffix = torch.arange(100, 108, dtype=torch.float32).reshape(2, 4)
    dr.state.n_ctx = 4
    dr.feed(h2_suffix)
    dr.push([77])
    toks2, H2, P0_2 = dr.pending()
    assert P0_2 == 3
    assert toks2 == [42, 43, 77]
    assert torch.equal(H2[0], h1[3])       # saved h_{cached-1} bound to new ids2[4]=42!
    assert torch.equal(H2[1:], h2_suffix)  # new suffix taps bound to 43, 77!


def _dummy_mtp():
    class DummyMTP:
        def __init__(self):
            self.D = 4
            self.be = type("B", (), {"dev": "cpu"})()
            self.state = {"kv": {"kk": torch.zeros(1, 64, 4), "vv": torch.zeros(1, 64, 4), "n": 0}}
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
    return DummyMTP()


def test_mtp_gqa_prefix_miss_and_hit_feed_the_head_the_same_batches():
    """A prompt read with a prefix mark at a chunk end (graph_spec.prefill splits at mark_at) must leave the drafter exactly as a later hit on that
    mark does: row cached-1 is NOT committed with the chunk but queued, so the first draft round fills rows cached-1 .. in one batch on both paths
    (same head KV rows, same batch shapes -> bitwise-equal head p; the 2026-11-30 decider showed p 0.23974 vs 0.23738 on round 0 before this)."""
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
    ids = [10, 11, 12, 13, 14, 15, 16, 17]
    cached = 6
    h = torch.arange(32, dtype=torch.float32).reshape(8, 4)

    def read_miss(dr):                                        # graph_spec.prefill with mark_at=cached: chunk [0, 6) then the last chunk [6, 8)
        dr.reset(ids)
        dr.mark_prefix(cached, h[cached - 1:cached])          # mp(done, chunk_taps[-1:]) runs before pc(chunk_taps, a)
        dr.prefill_chunk(h[:cached], 0)
        dr.state.n_ctx = cached
        dr.feed(h[cached:])                                    # the last chunk's taps
        dr.push([77])

    m1 = _dummy_mtp(); miss = PackMTPDrafter(m1, depth=3, graph=False)
    read_miss(miss)
    assert miss.mv == cached - 1          # row cached-1 queued, not committed
    assert m1.committed[-1][1] == list(range(cached - 1))               # eager rows 0 .. cached-2 only
    p_miss = miss.pending()

    m2 = _dummy_mtp(); hit = PackMTPDrafter(m2, depth=3, graph=False)
    read_miss(hit)                                             # turn 1 (a miss) leaves the mark ...
    hit.pending()
    assert hit.reuse_prefix(ids, cached) is True                # ... turn 2 hits it with the same prompt
    n0 = len(m2.committed)
    hit.state.n_ctx = cached
    hit.feed(h[cached:])
    hit.push([77])
    p_hit = hit.pending()
    assert len(m2.committed) == n0                             # nothing recomputed eagerly on the hit either

    assert p_miss is not None and p_hit is not None
    toks_m, H_m, P0_m = p_miss
    toks_h, H_h, P0_h = p_hit
    assert P0_m == P0_h == cached - 1
    assert toks_m == toks_h == [16, 17, 77]
    assert torch.equal(H_m, H_h) and torch.equal(H_m, h[cached - 1:])
    assert m2.state["kv"]["n"] == m1.state["kv"]["n"] == cached - 1    # head KV holds rows 0 .. cached-2 on both paths


def test_mtp_gqa_prefill_chunk_without_mark_commits_the_whole_chunk():
    """No mark at the chunk end (or a mark elsewhere): unchanged behaviour, every row of the chunk is committed."""
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
    ids = list(range(10, 20)); h = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    m = _dummy_mtp(); dr = PackMTPDrafter(m, depth=3, graph=False)
    dr.reset(ids)
    dr.prefill_chunk(h[:4], 0)
    assert dr.mv == 4 and not dr.pend and m.committed[-1][1] == [0, 1, 2, 3]
    dr.mark_prefix(9, h[8:9])                                   # a mark that does not end this chunk
    dr.prefill_chunk(h[4:8], 4)
    assert dr.mv == 8 and not dr.pend and m.committed[-1][1] == [4, 5, 6, 7]
    assert dr._hold_at is None                                  # a non-matching hint is dropped, never applied later


def test_no_spec_gate_never_turns_spec_off(monkeypatch):
    """--no-spec-gate (KYOJIN_SPEC_GATE=0): acceptance ~0 still drafts every round (no measured-rate off switch, no probes); the default turns spec off (test above)"""
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    gs, clock, cost = build(monkeypatch, lambda j, n: 0.0)
    run(gs, clock, [1, 2], 600)
    st = gs.stats()
    assert not gs.pol_last.off and st["plain_rounds"] <= 1 and st["off_rounds"] == 0 and st["head_rounds"] > 50, st   # <=1: the one plain step measured for the cost table


def test_loser_request_does_not_pay_the_burn_in_again(monkeypatch):
    """a request that ends with drafting off hands its gate state to the next one on the decoder (cost.gate_hint): the next request on the same
    kind of text starts off and only probes, instead of >= 8 unconditioned head rounds. Same exact output, never slower than plain by > 1.5 %"""
    gs, clock, cost = build(monkeypatch, lambda j, n: 0.15, cost=Cost(v1=20.0, jump=26.0, slope=0.7, fill=3.0, step=1.5), seed=1)
    run(gs, clock, [2, 3], 128)
    assert gs.cost.gate_hint
    ids = [5, 3]
    out, n, ms = run(gs, clock, ids, 128)
    assert out == plain(ids, 128)
    assert gs.pol_last.n["head_rounds"] < 8
    assert n / ms * cost.verify(1) / 1000 >= 0.985


@pytest.mark.parametrize("emits,off", [((2, 1) * 4, False), ((1,) * 8, True)])
def test_off_gate_needs_a_clear_loss(emits, off):
    """a rate just under the plain one with a wide spread keeps drafting; a steady loss stops it and carries gate_hint"""
    from kyojin_core.spec.policy import SpecController
    cm = CostModel()
    cm.v[1] = 40.0
    ctl = SpecController(cost=cm)
    for emitted in emits:
        ctl.mode = "head"
        ctl.observe(accepted=emitted - 1, emitted=emitted, round_ms=62.0, drafted=1)
    assert ctl.gtok / ctl.gms < 1.0 / 40.0
    assert ctl.off is off and bool(cm.gate_hint) is off


def test_off_gate_unspiked_ignores_lone_stall_and_catches_slowdown():
    """a single >3x stall is dropped by unspiked; sustained slowdowns are folded in and trip the gate"""
    from kyojin_core.spec.policy import SpecController
    cm = CostModel()
    cm.v[1] = 40.0
    ctl = SpecController(cost=cm)
    for _ in range(7):
        ctl.mode = "head"
        ctl.observe(accepted=1, emitted=2, round_ms=60.0, drafted=1)
    ctl.mode = "head"
    ctl.observe(accepted=1, emitted=2, round_ms=300.0, drafted=1)   # isolated 5x spike: dropped
    assert ctl.judged == 7 and not ctl.off
    for _ in range(15):
        ctl.mode = "head"
        ctl.observe(accepted=0, emitted=1, round_ms=65.0, drafted=1)
    assert ctl.off is True and cm.gate_hint is not None


def test_probe_reopen_restarts_window_and_unclear_probe_clears_hint():
    """a winning probe restarts gain/judged; an unclear losing probe stays off without poisoning the next request's gate_hint"""
    from kyojin_core.spec.policy import SpecController
    cm = CostModel()
    cm.v[1] = 40.0
    ctl = SpecController(cost=cm)
    for _ in range(8):
        ctl.mode = "head"
        ctl.observe(accepted=0, emitted=1, round_ms=62.0, drafted=1)
    assert ctl.off and cm.gate_hint
    # Unclear probe (wide spread around plain rate, point gain < 1): stays off, clears gate_hint
    ctl.wait = ctl.probe
    ctl.decide(10)
    ctl.observe(accepted=1, emitted=2, round_ms=60.0, drafted=1)
    ctl.decide(10)
    ctl.observe(accepted=0, emitted=1, round_ms=65.0, drafted=1)
    assert ctl.off is True and cm.gate_hint is None
    # Winning probe: reopens and restarts gain/judged from the probe burst
    ctl.wait = ctl.probe
    ctl.decide(10)
    ctl.observe(accepted=2, emitted=3, round_ms=60.0, drafted=2)
    ctl.decide(10)
    ctl.observe(accepted=2, emitted=3, round_ms=60.0, drafted=2)
    assert ctl.off is False and cm.gate_hint is None and ctl.judged == 2
