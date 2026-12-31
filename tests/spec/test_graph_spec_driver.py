"""GraphSpec driver logic on CPU (eager mode, toy executor with an AppendKV slot): spec output == plain greedy, executor reuse across prompts (reset_states),
a stop token inside an accepted run ends the output there, and greedy_decoder's flag policy (n-gram opt-in with KYOJIN_SPEC=1, head drafter default on)."""
import types

import itertools

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec.drafters import CopyDrafter  # noqa: E402

V = 17


class _Be:
    """spec_clock: every timed piece costs the same. On the wall clock a loaded host prices the wide verify out and nothing is drafted or copied"""
    dev = "cpu"

    def __init__(self):
        self.spec_clock = itertools.count().__next__


class ToyEx:
    """next token of row t = (tok[t-1] + tok[t]) % 4 over a token buffer written at the row positions (state {k, n}: the built-in AppendKV kind)"""

    def __init__(self):
        self.be = _Be()
        self.state = {"s": {"spec": {"kind": "kv"}}}
        self.calls = 0

    def run(self, tokens, pos, head_rows="last"):
        self.calls += 1
        st = self.state["s"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(4096, dtype=torch.long), 0
        assert int(pos[0]) == st["n"], "rows must follow the live length (rewind bug)"
        st["k"][pos] = tokens
        st["n"] = int(pos[-1]) + 1
        k = st["k"]
        prev = torch.where(pos > 0, k[(pos - 1).clamp(min=0)], torch.zeros_like(pos))
        nxt = (prev + tokens) % 4            # Fibonacci mod 4: period 6, so the n-gram lookup drafts
        return {"logits": torch.nn.functional.one_hot(nxt, V).float()}


def plain(ids, n, stop=()):
    return gsm.PlainDecode(ToyEx(), graph=False).generate(ids, n, stop)


def test_eager_spec_equals_plain_and_reuses_the_executor():
    gs = gsm.GraphSpec(ToyEx(), CopyDrafter(), [], depth=4, graph=False)
    for ids in ([1, 2, 3, 4], [5, 9, 2]):
        assert gs.generate(ids, 40) == plain(ids, 40)
    assert gs.acc > 0 and gs.drafted >= gs.acc and gs.replays == 0


def test_a_lost_gate_verdict_stays_with_its_own_text(monkeypatch):
    """BreakEven's cooldown measured on one prompt keeps a follow-up on that prompt plain, never an unrelated one (the engine prior's workload signature)"""
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")              # no controller (as a sampled request): the gate drives the rounds
    from kyojin_core.spec.policy import BreakEvenPrior, workload_sig
    a, b = [1, 2, 3, 4, 5, 6, 7, 8], [5, 9, 2, 4, 1, 3, 2, 2]
    drafted = {}
    for name, ids in (("same", a), ("other", b)):
        gs = gsm.GraphSpec(ToyEx(), CopyDrafter(), [], depth=4, graph=False)
        gs._be_prior = BreakEvenPrior()
        gs._be_prior.get = lambda key: dict(state="off", left=1000, cool=32, pms=1.0, pcost=None, sig=workload_sig(a))
        assert gs.generate(ids, 40) == plain(ids, 40)
        drafted[name] = gs.drafted
    assert drafted["same"] == 0 and drafted["other"] > 0


def test_stop_inside_an_accepted_run():
    ref = plain([1, 2, 3, 4], 40)
    stop = ref[25]
    want = plain([1, 2, 3, 4], 40, {stop})
    got = gsm.GraphSpec(ToyEx(), CopyDrafter(), [], depth=4, graph=False).generate([1, 2, 3, 4], 40, {stop})
    assert got == want and got[-1] == stop


def test_greedy_decoder_flags(monkeypatch):
    ex = ToyEx()
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY"):
        monkeypatch.delenv(k, raising=False)
    gs = gsm.greedy_decoder(ex)                                                 # no head: the plain decoder with the copy-only drafter, default on
    assert isinstance(gs, gsm.PlainDecode) and getattr(gs.copy, "copy_only", False)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")
    gs = gsm.greedy_decoder(ex)
    assert isinstance(gs, gsm.PlainDecode) and gs.copy is None                 # no controller, so no copy source: plain
    monkeypatch.delenv("KYOJIN_SPEC_POLICY")
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    assert isinstance(gsm.greedy_decoder(ex), gsm.GraphSpec)
    monkeypatch.delenv("KYOJIN_SPEC")
    assert isinstance(gsm.greedy_decoder(ex, drafter=CopyDrafter()), gsm.GraphSpec)   # a given (head) drafter: default on
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    assert isinstance(gsm.greedy_decoder(ex, drafter=CopyDrafter()), gsm.PlainDecode)  # kill flag
    assert isinstance(gsm.greedy_decoder(ex), gsm.PlainDecode)


def test_default_copy_first_equals_plain_greedy(monkeypatch):
    """copy-first with no env is the shipping default for a headless pack: greedy tokens identical to plain decode on a repeated-text prompt,"""
    for k in ("KYOJIN_SPEC", "KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
        monkeypatch.delenv(k, raising=False)
    ids = [1, 2, 3, 4]
    ref = plain(ids, 80)
    gs = gsm.greedy_decoder(ToyEx())
    assert isinstance(gs, gsm.PlainDecode) and getattr(gs.copy, "copy_only", False)
    assert gs.generate(ids, 80) == ref
    assert gs.pol_last is not None
    st = gs.pol_last.stats()
    assert st["ng_rounds"] > 0 and gs.acc > 0


class _NoisyEx(ToyEx):
    """next token = a hash of the last two tokens over V: no period inside 60 tokens, so no 16-gram repeats"""

    def run(self, tokens, pos, head_rows="last"):
        o = super().run(tokens, pos, head_rows)
        k = self.state["s"]["k"]
        prev = torch.where(pos > 0, k[(pos - 1).clamp(min=0)], torch.zeros_like(pos))
        nxt = (prev * 7 + tokens * 3 + pos) % V
        o["logits"] = torch.nn.functional.one_hot(nxt, V).float()
        return o


def _copy_dec(ex):
    from kyojin_core.spec.drafters import CopyDrafter
    return gsm.PlainDecode(ex, graph=False, copy=CopyDrafter(copy_only=True))


def test_copy_only_equals_plain_and_copies_repeats(monkeypatch):
    for k in ("KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
        monkeypatch.delenv(k, raising=False)
    gs = _copy_dec(ToyEx())
    gs.clock = itertools.count().__next__        # flat measured cost: on the wall clock a loaded host can price the wide verify out, and nothing is copied
    for ids in ([1, 2, 3, 4], [5, 9, 2]):
        assert gs.generate(ids, 80) == plain(ids, 80)
    assert gs.pol_last is not None
    st = gs.pol_last.stats()
    assert st["ng_rounds"] > 0 and st["head_rounds"] == 0 and gs.acc > 0 and gs.vrounds > 0
    assert st["ng_drafted"] >= st["ng_acc"] > 0
    assert gs.generate([1, 2, 3, 4], 80, pick=lambda row: int(row.argmax())) == plain([1, 2, 3, 4], 80)   # sampled: plain steps only
    assert gs.pol_last is None


class _WidthEx(_NoisyEx):
    """records the row count of every decode-side pass"""

    def __init__(self):
        super().__init__()
        self.widths = []

    def run(self, tokens, pos, head_rows="last"):
        self.widths.append(int(pos.numel()))
        return super().run(tokens, pos, head_rows)


def test_copy_only_no_repeat_is_plain_steps(monkeypatch):
    for k in ("KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
        monkeypatch.delenv(k, raising=False)
    ex = _WidthEx()
    gs = _copy_dec(ex)
    ref = gsm.PlainDecode(_NoisyEx(), graph=False).generate([1, 2, 3], 60)
    assert gs.generate([1, 2, 3], 60) == ref
    assert gs.drafted == 0 and gs.vrounds == 0
    assert ex.widths[0] == 3 and set(ex.widths[1:]) == {1}                 # prefill, then only the plain one-row step: no verify pass


class _WideToy(ToyEx):
    def __init__(self):
        super().__init__()
        self.widths = []

    def run(self, tokens, pos, head_rows="last"):
        self.widths.append(int(pos.numel()))
        return super().run(tokens, pos, head_rows)


def test_copy_rounds_use_two_verify_widths(monkeypatch):
    for k in ("KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
        monkeypatch.delenv(k, raising=False)
    ex = _WideToy()
    gs = _copy_dec(ex)
    assert gs.generate([1, 2, 3, 4], 80) == plain([1, 2, 3, 4], 80)
    wide = set(ex.widths[1:]) - {1}
    assert gs.vrounds > 0 and wide and wide <= {4, 8}, ex.widths              # every copy round is a 4- or 8-row pass (one capture each per KV growth)


def test_copy_only_respects_n_new_and_stop(monkeypatch):
    for k in ("KYOJIN_SPEC_POLICY", "KYOJIN_SPEC_MAXD"):
        monkeypatch.delenv(k, raising=False)
    want = plain([1, 2, 3, 4], 80)
    for n in (17, 41, 80):
        assert _copy_dec(ToyEx()).generate([1, 2, 3, 4], n) == want[:n]
    stop = want[50]
    got = _copy_dec(ToyEx()).generate([1, 2, 3, 4], 80, {stop})
    assert got == want[:want.index(stop) + 1]


class _RowsEx(ToyEx):
    """records the widest pass that runs a row at or past `edge` (a multi-row verify there = spec still on)"""

    def __init__(self, edge):
        super().__init__()
        self.edge, self.wide_past = edge, 0

    def run(self, tokens, pos, head_rows="last"):
        if int(pos[-1]) >= self.edge:
            self.wide_past = max(self.wide_past, int(pos.numel()))
        return super().run(tokens, pos, head_rows)


@pytest.mark.parametrize("bound,off", [("30", True), ("0", False), ("4000", False)])
def test_spec_ctx_bound_falls_back_to_one_row_steps(monkeypatch, capsys, bound, off):
    """SPEC_MAX_CTX (interim safety: the 245K Q27 spec text degenerated, plain was right): no draft round once the context would pass the
    bound; the request goes on with one-row steps, same greedy text, one log line per request; 0 = no bound."""
    monkeypatch.setattr("kyojin_core.spec.graph_spec.SPEC_MAX_CTX", int(bound))
    ids = [1, 2, 3, 4]
    ex = _RowsEx(edge=30)
    gs = gsm.GraphSpec(ex, CopyDrafter(), [], depth=4, graph=False)
    for _ in range(2):
        assert gs.generate(ids, 40) == plain(ids, 40)
    log = capsys.readouterr().out
    if off:
        assert ex.wide_past == 1                            # past the bound every pass is one row (no verify of drafts)
        assert gs.acc > 0                                   # drafting did run below the bound
        assert gs.ctx_off == 2 and log.count("spec off: ctx") == 2   # once per request
        assert gs.stats()["spec_ctx_off"] == 2
    else:
        assert ex.wide_past > 1 and gs.ctx_off == 0 and "spec off" not in log


def test_spec_ctx_bound_default():
    assert gsm.spec_ctx_bound() == gsm.SPEC_MAX_CTX == 0               # no bound by default (245K proven on 8505beca)


class _TapEx(ToyEx):
    def run(self, tokens, pos, head_rows="last"):
        o = super().run(tokens, pos, head_rows)
        o["h"] = o["logits"].clone()
        return o


class _MarkHead:
    """a tapped head that never drafts and records its prefix marks (mark_prefix = the head state a later prefix hit resumes from)"""

    def __init__(self):
        self.state, self.marks, self.fed = types.SimpleNamespace(n_ctx=0), [], 0

    def reset(self, ids):
        pass

    def feed(self, x):
        self.fed += 0 if x is None else int(x.shape[0])

    def push(self, toks):
        pass

    def propose(self, k):
        return []

    def mark_prefix(self, pos, h):
        self.marks.append(pos)


@pytest.mark.parametrize("bound,marked", [("30", False), ("0", True)])
def test_no_head_prefix_mark_past_the_bound(monkeypatch, bound, marked):
    """past SPEC_MAX_CTX the head is not fed, so its state does not cover the request's last rows: no prefix mark for it"""
    monkeypatch.setattr("kyojin_core.spec.graph_spec.SPEC_MAX_CTX", int(bound))
    head = _MarkHead()
    gs = gsm.GraphSpec(_TapEx(), head, ["h"], depth=4, graph=False)
    assert gs.generate([1, 2, 3, 4], 40) == plain([1, 2, 3, 4], 40)
    assert any(m > 4 for m in head.marks) is marked          # the prompt-end mark (pos 4, from prefill) stays valid


class _SeqHead(_MarkHead):
    """a tapped head with prefill_chunk that logs every call the prefill makes (name, position, rows)"""

    def __init__(self):
        super().__init__()
        self.log = []

    def mark_prefix(self, pos, h):
        super().mark_prefix(pos, h)
        self.log.append(("mark", int(pos), h[:, 0].tolist()))

    def prefill_chunk(self, x, a):
        self.log.append(("chunk", int(a), x[:, 0].tolist()))

    def feed(self, x):
        super().feed(x)
        self.log.append(("feed", None, [] if x is None else x[:, 0].tolist()))


def _prefill_calls(log, n):
    """the head calls of the prefill: up to the prompt-end mark and the feed of the rows past the last split (the decode rounds that follow
    depend on the spec policy's wall clock: cooling rounds batch their feeds)"""
    end = next(i for i, e in enumerate(log) if e[:2] == ("mark", n))
    return log[:end + 2]


class _GraphRows:
    """the captured verify graph of `w` rows, played eagerly on CPU (GraphSpec._rows under verify_pass); counts the rows it read"""

    def __init__(self, gs, w, seen):
        self.gs, self.w, self.seen = gs, w, seen

    def run(self, toks, p0):
        assert len(toks) == self.w
        self.seen.append((int(p0), self.w))
        return self.gs._rows(list(toks), p0, verify=True)


@pytest.mark.parametrize("tail", [1, 3, 5, 9, 18])
def test_prompt_end_mark_tail_reads_through_the_verify_graphs(monkeypatch, tail):
    """a mark a few tokens before the prompt end (chat turn cut): ids[:m] in prefill chunks, the mark (state == ids[:m]), then the tail through
    the verify graphs instead of one more eager forward; same text, and the head sees the split prefill's calls in the same order"""
    ids = ([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6, 7, 2, 3] * 2)[:7 + tail]      # 18: a reasoning chat template's generation prompt
    m = len(ids) - tail

    def run(graph_tail):
        head, ex, seen, at = _SeqHead(), _TapEx(), [], []
        gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
        if graph_tail:
            monkeypatch.setattr(gs, "_graph_tail_rows", lambda: gsm.GRAPH_TAIL_PASSES * (gs.vdepth + 1))
            monkeypatch.setattr(gs, "_gd", lambda w: _GraphRows(gs, w, seen))
        out = gs.generate(ids, 30, mark_at=m, on_mark=lambda: at.append(ex.state["s"]["n"]))
        return out, head.log, seen, at, gs.vdepth + 1

    out_g, log_g, seen, at_g, w_max = run(True)
    out_e, log_e, _, at_e, _ = run(False)
    assert out_g == out_e == plain(ids, 30)
    assert at_g == at_e == [m]                                   # on_mark sees the state at exactly ids[:m]
    assert _prefill_calls(log_g, len(ids)) == _prefill_calls(log_e, len(ids))     # mark(m), chunk(rows < m), mark(end), feed(tail rows): the split order
    assert seen[:1] == [(m, min(tail, w_max))]                   # the tail starts at m in a graph pass
    assert sum(w for _, w in seen) == tail and all(w <= w_max for _, w in seen)


def test_graph_tail_bound_is_counted_in_verify_passes(monkeypatch):
    """the bound: GRAPH_TAIL_PASSES verify widths in graph mode (vdepth 7: 32 rows, past a reasoning template's 18-row generation prompt);
    none without graph mode or on a backend whose multi-row captures are not safe"""
    gs = gsm.GraphSpec(_TapEx(), _SeqHead(), ["h"], depth=4, graph=False)
    monkeypatch.setattr(gs.ex, "be", type("Be", (), {})(), raising=False)
    assert gs._graph_tail_rows() == 0
    gs.graph, gs.vdepth = True, 7
    assert gs._graph_tail_rows() == gsm.GRAPH_TAIL_PASSES * 8 >= 18
    monkeypatch.setattr(gs.ex, "be", type("Be", (), {"capture_safe_multi": lambda self: False})(), raising=False)
    assert gs._graph_tail_rows() == 0


def test_tail_past_the_verify_passes_stays_eager(monkeypatch):
    """a long tail (not a generation prompt) keeps the eager prefill: no graph pass reads prompt rows"""
    ids = list(range(1, 4)) * 12
    head, ex, seen = _SeqHead(), _TapEx(), []
    gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
    monkeypatch.setattr(gs, "_graph_tail_rows", lambda: gsm.GRAPH_TAIL_PASSES * (gs.vdepth + 1))
    monkeypatch.setattr(gs, "_gd", lambda w: _GraphRows(gs, w, seen))
    m = len(ids) - (gsm.GRAPH_TAIL_PASSES * (gs.vdepth + 1) + 1)
    assert gs.generate(ids, 10, mark_at=m, on_mark=lambda: None) == plain(ids, 10)
    assert not seen


class _EchoEx(ToyEx):
    """the model echoes a fixed 100-token text forever: token after position p is TEXT[(p + 1) % 100]"""
    TEXT = [int(x) for x in torch.randint(0, V, (100,), generator=torch.Generator().manual_seed(7))]

    def __init__(self):
        super().__init__()
        self.widths = []

    def run(self, tokens, pos, head_rows="last"):
        self.widths.append(int(pos.numel()))
        super().run(tokens, pos, head_rows)
        nxt = torch.tensor([self.TEXT[(int(p) + 1) % 100] for p in pos])
        return {"logits": torch.nn.functional.one_hot(nxt, V).float()}


def _tick(gs):
    """1 s per clock read: every measured pass costs the same, so the wide tier's cost gate never depends on the machine's load"""
    gs.clock = itertools.count().__next__
    return gs


def test_uncaptured_chain_width_is_padded_then_captured(monkeypatch):
    """verify_width: a chain width the session has no graph of runs on a captured wider one until its pads have cost what a graph does"""
    from types import SimpleNamespace as NS

    from kyojin_core.spec import graph_spec as GS
    monkeypatch.setattr(GS, "frozen_mode", lambda: None)
    dec = NS(graph=True, ex=NS(be=NS()), vdepth=15, _g={}, _padded={}, cost=NS(verify=lambda rows: 20.0 + 4.0 * rows))
    width = lambda n: GS.GraphSpec.verify_width(dec, n)
    assert width(1) == 1                                               # the plain step is never padded
    assert width(5) == 16                                              # nothing captured: the widest, which covers every later chain
    dec._g = {12: NS(g=object()), 16: NS(g=object()), 9: NS(g=None), ("tree", 8): NS(g=object())}
    assert width(12) == 12 and width(9) == 12 and width(13) == 16      # the narrowest captured chain graph at or above (a tree graph is not one)
    pads = 2                                                            # 36 ms of pads a round, a pass of 68 ms to build
    assert [width(3) for _ in range(pads + 2)] == [12] * pads + [3, 3]
    dec._g[12] = NS(g=None)                                            # the capacity moved: a width that earned its graph gets it at once
    assert width(3) == 3
    tree = lambda n: GS.GraphSpec.verify_width(dec, n, 16)
    assert tree(8) == 8 and tree(12) == 16 and tree(16) == 16          # a tree by the same rule, on tree graphs: the widest this round may read when none is there
    assert [tree(12) for _ in range(6)] == [16] * 5 + [12]             # 16 ms of pads a round, one already paid, a pass of 84 ms to build
    dec.cost, dec._padded = NS(verify=lambda rows: None), {}           # never warmed, nothing priced: the rounds are counted
    assert [tree(12) for _ in range(GS.PADS_UNPRICED + 2)] == [16] * GS.PADS_UNPRICED + [12, 12]
    monkeypatch.setattr(GS, "frozen_mode", lambda: "1")
    assert width(7) == 7


def test_a_padded_round_prices_the_width_it_ran_at(monkeypatch):
    """a chain of 2 drafts run at 8 rows: its ms are those of an 8-row pass, and no reference for 3 rows"""
    from types import SimpleNamespace as NS

    from kyojin_core.engine import lone
    seen, priced = [], []

    class R(lone.Rounds):
        dp = NS(observe=lambda *a, captured, **k: seen.append(captured), price=lambda rows, ms: priced.append(rows))
        clock = itertools.count().__next__

        def tally(self, *a):
            pass

    def turn(_dp, _dr, _sst, verify, tok, left):
        verify([1, 2])
        return [1, 2], NS(emitted=[1], accepted=0)
    monkeypatch.setattr(lone, "turn", turn)
    for width in (8, 3):
        R().spec_round(None, None, lambda d, w=width: NS(rows=[[0] * w], t_verify=0, t_commit=0), 5, 9)
    assert seen == [True, False] and priced == [8]

    from kyojin_core.spec.tree import DraftTree
    tree, booked = DraftTree(5), []
    tree.add_chain([1, 2])
    tree = tree.pad(8)                                                  # a tree of 3 rows run at 8 (spec/tree.widen): booked at the 8 it read
    R.dp = NS(observe=lambda *a, captured, rows=None, **k: booked.append((rows, captured)), price=lambda rows, ms: priced.append(rows))
    monkeypatch.setattr(lone, "turn", lambda _dp, _dr, _sst, verify, tok, left: (verify(tree), (tree, NS(emitted=[1], accepted=0)))[1])
    R().spec_round(None, None, lambda d: NS(rows=[list(d)], t_verify=0, t_commit=0), 5, 9)
    assert booked == [(8, False)] and priced == [8]


def test_the_price_of_a_pass_goes_to_the_table_its_controller_reads():
    from types import SimpleNamespace as NS

    from kyojin_core.spec.policy import CostModel, DraftPolicy
    base = CostModel()
    base.seed({1: .02, 3: .03, 8: .05})
    own = base.sampled()
    DraftPolicy(NS(), ctl=NS(cost=own), cost=base).price(8, 60.0)
    assert own.v[8] == 60.0 and base.v[8] == 50.0
    DraftPolicy(NS(), cost=base).price(8, 55.0)
    assert base.v[8] == 55.0
