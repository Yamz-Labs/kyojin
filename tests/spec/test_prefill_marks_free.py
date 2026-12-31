"""Prefill marks on every decoder path (CPU, toy executors):
- a pool whose state rewinds in place to any length (row-counter KV: state_iface.prefix_rewinds_anywhere) is NOT split at its marks: fewer
  forwards, same tokens, the head sees the split prefill's calls in the same order, on_mark fires once per mark and the marked snapshot
  (state_iface.mark_prefix) restores exactly the marked prefix;
- a pool that needs its exact snapshot (recurrent) still stops at the mark; PlainDecode in graph mode then reads a short tail past the last
  mark through T = 1 decode graph replays once they measured cheaper than the eager tail."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

V = 17


class _Be:
    dev = "cpu"


class KvEx:
    """next token of row t = (tok[t-1] + tok[t]) % 4 read from a token buffer at the row positions; state {k, n} = the AppendKV kind
    (rewinds anywhere). recurrent=True adds a running-sum slot {S, hist} (the in-place recurrent kind: needs its marked snapshot)."""

    def __init__(self, recurrent=False):
        self.be = _Be()
        self.state = {"s": {"spec": {"kind": "kv"}}}
        if recurrent:
            self.state["r"] = {}
        self.forwards = []

    def run(self, tokens, pos, head_rows="last"):
        self.forwards.append((int(pos[0]), int(pos.numel())))
        st = self.state["s"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(4096, dtype=torch.long), 0
        assert int(pos[0]) == st["n"], "rows must follow the live length"
        st["k"][pos] = tokens
        st["n"] = int(pos[-1]) + 1
        if "r" in self.state:
            r = self.state["r"]
            if "S" not in r:
                r["S"], r["hist"] = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
            r["S"] += tokens.sum()
            r["hist"] = r["S"].clone()
        k = st["k"]
        prev = torch.where(pos > 0, k[(pos - 1).clamp(min=0)], torch.zeros_like(pos))
        nxt = (prev + tokens) % 4
        lg = torch.nn.functional.one_hot(nxt, V).float()
        return {"logits": lg, "h": lg.clone() + pos[:, None].float()}


class SeqHead:
    """a tapped head that never drafts and logs every call (name, position, first column of its rows)"""

    def __init__(self):
        self.state, self.log = types.SimpleNamespace(n_ctx=0), []

    def reset(self, ids):
        pass

    def push(self, toks):
        pass

    def propose(self, k):
        return []

    def mark_prefix(self, pos, h):
        self.log.append(("mark", int(pos), h[:, -1].tolist()))

    def prefill_chunk(self, x, a):
        self.log.append(("chunk", int(a), x[:, -1].tolist()))

    def feed(self, x):
        self.log.append(("feed", None, [] if x is None else x[:, -1].tolist()))


def _prefill_calls(log, n):
    """the head calls of the prefill (to the prompt-end mark and the feed after it): the decode rounds' feeds follow the spec policy's clock"""
    end = next(i for i, e in enumerate(log) if e[:2] == ("mark", n))
    assert log[end + 1][0] == "feed"
    return log[:end + 2]


IDS = [1, 2, 3, 1, 3, 2, 2, 1, 3, 3, 1, 2, 2, 3, 1, 1, 2, 3, 3, 2, 1]


def _spec_run(monkeypatch, split, marks, chunk=8, ids=IDS):
    ex, head, at = KvEx(), SeqHead(), []
    gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
    monkeypatch.setattr(gs, "_prefill_chunk", lambda n=0: chunk)
    if split:
        monkeypatch.setattr(gsm, "marks_split", lambda dec: True)
    out = gs.generate(list(ids), 12, mark_at=marks, on_mark=lambda: at.append(ex.state["s"]["n"]))
    pf = [f for f in ex.forwards if f[1] > 1 or f[0] < len(ids)]
    return out, head.log, at, pf


@pytest.mark.parametrize("marks,n_split,n_free", [((17,), 4, 3), ((20,), 4, 3), ((5, 18), 4, 3), ((8, 16), 3, 3)])
def test_spec_prefill_reads_past_the_marks_of_a_rewind_anywhere_pool(monkeypatch, marks, n_split, n_free):
    out_s, log_s, at_s, pf_s = _spec_run(monkeypatch, True, marks)
    monkeypatch.undo()
    out_n, log_n, at_n, pf_n = _spec_run(monkeypatch, False, marks)
    assert out_n == out_s == gsm.PlainDecode(KvEx(), graph=False).generate(list(IDS), 12)
    assert _prefill_calls(log_n, len(IDS)) == _prefill_calls(log_s, len(IDS))   # same head calls, same order, same rows (marks, chunks, the tail's feed)
    assert len(at_n) == len(at_s) == len(marks)
    assert (len(pf_s), len(pf_n)) == (n_split, n_free)          # the forward stops at a mark only while the state is empty (first chunk)
    assert sum(n for _, n in pf_n) == len(IDS)


def test_spec_prefill_still_splits_a_recurrent_pool(monkeypatch):
    m = len(IDS) - 4
    ex, head, at = KvEx(recurrent=True), SeqHead(), []
    gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
    monkeypatch.setattr(gs, "_prefill_chunk", lambda n=0: 8)
    gs.generate(list(IDS), 4, mark_at=(m,), on_mark=lambda: at.append(ex.state["s"]["n"]))
    assert at == [m] and (m, 4) in ex.forwards and gs._rw_any is False


def test_marks_split_memo_covers_an_empty_state():
    ex = KvEx()
    d = types.SimpleNamespace(ex=ex)
    assert gsm.marks_split(d) is True                           # nothing read yet, nothing known: split
    ex.run(torch.tensor([1, 2]), torch.tensor([0, 1]))
    assert gsm.marks_split(d) is False and d._rw_any is True
    SI.reset_states(ex.state)
    assert gsm.marks_split(d) is False                         # a new prompt on the same executor: the kept answer


def _sess(ex):
    return {"ex": ex}


def test_mark_prefix_from_a_longer_rewind_anywhere_state():
    ex = KvEx()
    ex.run(torch.arange(1, 11), torch.arange(0, 10))
    ids = list(range(1, 11))
    s = _sess(ex)
    SI.mark_prefix(s, ids[:4], lead=True)
    SI.mark_prefix(s, ids[:7])
    assert s["psnap"][0] == ids[:7] and s["psnap"][1]["s"] == ("n", 7)
    assert [(len(e[0]), e[1]["s"]) for e in s["lead_snaps"]] == [(4, ("n", 4)), (7, ("n", 7))]
    assert SI.restore_prefix(ex.state, s["psnap"][1]) and ex.state["s"]["n"] == 7
    ex.run(torch.tensor([8]), torch.tensor([7]))                # rows follow the restored length


def test_mark_prefix_leaves_a_recurrent_state_alone():
    ex = KvEx(recurrent=True)
    ex.run(torch.arange(1, 11), torch.arange(0, 10))
    s = _sess(ex)
    SI.mark_prefix(s, list(range(1, 8)))
    assert s["psnap"][1]["s"] == ("n", 10)                      # no rewind-anywhere pool: the snapshot is the state as it stands


class _FakeGD:
    """the captured T = 1 decode graph, played eagerly on CPU; logs the positions it read"""

    def __init__(self, ex, seen):
        self.ex, self.seen, self.g = ex, seen, None

    def step(self, tok, p):
        self.seen.append(int(p))
        return self.ex.run(tokens=torch.tensor([int(tok)]), pos=torch.tensor([int(p)]))["logits"]

    def step_tokens(self, tok, p):                 # greedy pick captured in the graph: argmax of the same step
        lg = self.step(tok, p)
        return lg.reshape(-1, lg.shape[-1])[-1].argmax().reshape(1)


def _plain(monkeypatch, ex, graph, step_s=None, eager_s=None, seen=None, marks=None, n_new=12, chunk=8):
    from kyojin_core.backends.cuda import graph_decode as gdm
    seen = [] if seen is None else seen
    monkeypatch.setattr(gdm, "GraphDecode", lambda e, **kw: _FakeGD(e, seen))
    monkeypatch.setattr(gdm, "reserve", lambda e, n: None)
    pd = gsm.PlainDecode(ex, graph=graph)
    monkeypatch.setattr(gsm, "_default_prefill_chunk", lambda be, prompt_len=0: chunk)
    if step_s is not None:
        pd._step_s, pd._tail_eager_s = step_s, eager_s
    at = []
    out = pd.generate(list(IDS), n_new, mark_at=marks, on_mark=lambda: at.append(ex.state["s"]["n"]))
    return out, at, pd, seen


@pytest.mark.parametrize("tail", [1, 4, 5, 18])
def test_plain_tail_through_the_decode_graph_once_cheaper(monkeypatch, tail):
    m = len(IDS) - tail
    ref = gsm.PlainDecode(KvEx(recurrent=True), graph=False).generate(list(IDS), 12)
    ex = KvEx(recurrent=True)
    ch = 8 if tail < 8 else 32                                 # 18: one prefill chunk holds the tail (served chunks: thousands of rows)
    out, at, pd, seen = _plain(monkeypatch, ex, True, step_s=0.01, eager_s=0.4, marks=(m,), chunk=ch)
    assert out == ref and at == [m]                           # the mark sees exactly ids[:m]
    assert seen[:tail] == list(range(m, len(IDS)))             # the tail rows one by one through the graph, then the decode steps
    assert sorted(p for p, n in ex.forwards if p >= m) == sorted(seen)     # no eager forward past the mark: every row there is a graph step
    out2, at2, _, seen2 = _plain(monkeypatch, KvEx(recurrent=True), True, step_s=0.2 if tail < 18 else 0.03, eager_s=0.4, marks=(m,), chunk=ch)
    assert out2 == ref and at2 == [m] and (tail * (0.2 if tail < 18 else 0.03) >= 0.4) == (seen2[:1] != [m])     # dearer replays: eager


def test_plain_tail_costs_are_measured_on_the_decoder(monkeypatch):
    m = len(IDS) - 3
    out, at, pd, seen = _plain(monkeypatch, KvEx(recurrent=True), True, marks=(m,))
    assert at == [m] and seen[0] == len(IDS)                    # nothing measured yet: the eager tail, then the decode steps
    assert pd._tail_eager_s > 0 and pd._step_s > 0


def test_plain_reads_past_the_marks_of_a_rewind_anywhere_pool(monkeypatch):
    marks = (5, len(IDS) - 4)
    ex = KvEx()
    out, at, pd, seen = _plain(monkeypatch, ex, False, marks=marks)
    assert out == gsm.PlainDecode(KvEx(), graph=False).generate(list(IDS), 12)
    pf = [f for f in ex.forwards if f[1] > 1]
    assert pf == [(0, 5), (5, 8), (13, 8)] and len(at) == 2    # the first chunk stops at 5 (empty state: nothing known), the last mark is read past


def test_spec_next_prompt_reads_past_an_inner_lead_mark(monkeypatch):
    """the next prompt on the same decoder starts on an empty state, the kept answer (marks_split memo) reads past a system-lead mark in the
    first chunk too: one forward less; the head reads the same rows and gets the same marks (positions, tap rows)"""
    marks, n0 = (3, 17), None

    def run(split):
        ex, head = KvEx(), SeqHead()
        gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
        monkeypatch.setattr(gs, "_prefill_chunk", lambda n=0: 8)
        if split:
            monkeypatch.setattr(gsm, "marks_split", lambda dec: True)
        gs.generate(list(IDS), 4)
        k, f = len(head.log), len(ex.forwards)
        out = gs.generate(list(IDS), 12, mark_at=marks, on_mark=lambda: None)
        log, fw = _prefill_calls(head.log[k:], len(IDS)), [x for x in ex.forwards[f:] if x[0] < len(IDS)]
        monkeypatch.undo()
        return out, [e for e in log if e[0] == "mark"], [r for e in log if e[0] != "mark" for r in e[2]], len(fw)

    out_s, mk_s, rows_s, f_s = run(True)
    out_n, mk_n, rows_n, f_n = run(False)
    assert out_n == out_s and mk_n == mk_s and rows_n == rows_s
    assert (f_s, f_n) == (4, 3)


@pytest.mark.parametrize("marks", [(17,), (20,), (5, 18), None])
def test_spec_first_token_before_the_head_reads_the_last_forward(monkeypatch, marks):
    """the head calls of the last trunk forward (pieces before a mark it read past, the marks, the prompt end) run after the first token is out:
    same calls in the same order as when run inside the prefill (head_later), the trunk marks (on_mark) still at their rows"""
    def run(defer):
        ex, head, ev = KvEx(), SeqHead(), []
        gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
        monkeypatch.setattr(gs, "_prefill_chunk", lambda n=0: 8)
        if not defer:
            pf = gs.prefill
            monkeypatch.setattr(gs, "prefill", lambda *a, **k: pf(*a, **{**k, "defer_head": False}))
        head.log = _Seen(head.log, ev)
        out = gs.generate(list(IDS), 12, mark_at=marks, on_mark=(lambda: ev.append(("trunk_mark", ex.state["s"]["n"]))) if marks else None,
                          emit=lambda t: ev.append(("emit", list(t))) and False)
        monkeypatch.undo()
        return out, list(head.log), ev

    out_d, log_d, ev_d = run(True)
    out_i, log_i, ev_i = run(False)
    assert out_d == out_i and _prefill_calls(log_d, len(IDS)) == _prefill_calls(log_i, len(IDS))   # the head: same calls, rows and order
    first = next(i for i, e in enumerate(ev_d) if e[0] == "emit")
    last_fwd = [e for e in ev_i[:next(i for i, e in enumerate(ev_i) if e[0] == "emit")] if e[0] == "head"][-1:]
    assert [e for e in ev_d[:first] if e[0] == "trunk_mark"] == [e for e in ev_i if e[0] == "trunk_mark"]
    assert last_fwd and last_fwd[0] not in ev_d[:first]        # the last forward's head calls: after the first token now
    assert ev_d[first + 1][0] == "head"                         # and before anything else


class _Seen(list):
    """a head log that also records its calls in a shared event list"""
    def __init__(self, base, ev):
        super().__init__(base)
        self.ev = ev

    def append(self, x):
        super().append(x)
        self.ev.append(("head", x[0], x[1]))


class WholeHead(SeqHead):
    inner_marks = False


@pytest.mark.parametrize("marks", [(17,), (20,), (12,), (10, 13, 18)])        # past the first chunk: the forwards are the unmarked ones
def test_head_without_inner_marks_reads_each_forward_once(monkeypatch, marks):
    """a head that takes no mark inside a forward (inner_marks False): the marked prefill gives it the very calls of the unmarked one (one call
    per forward, the prompt-end mark, the last forward's rows fed after the first token); the trunk marks (on_mark) keep their rows"""
    def run(mk):
        ex, head, at = KvEx(), WholeHead(), []
        gs = gsm.GraphSpec(ex, head, ["h"], depth=4, graph=False)
        monkeypatch.setattr(gs, "_prefill_chunk", lambda n=0: 8)
        out = gs.generate(list(IDS), 12, mark_at=mk, on_mark=(lambda: at.append(ex.state["s"]["n"])) if mk else None)
        pf = [f for f in ex.forwards if f[1] > 1 or f[0] < len(IDS)]
        monkeypatch.undo()
        return out, head.log, at, pf

    out_m, log_m, at_m, pf_m = run(marks)
    out_n, log_n, _, pf_n = run(None)
    assert out_m == out_n and pf_m == pf_n
    assert _prefill_calls(log_m, len(IDS)) == _prefill_calls(log_n, len(IDS))
    assert len([e for e in _prefill_calls(log_m, len(IDS)) if e[0] == "chunk"]) == len(pf_n) - 1
    assert len(at_m) == len(marks)                             # every trunk mark still taken
