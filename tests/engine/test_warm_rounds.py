"""The warm-up runs what a request runs: whole rounds of every width, the catch-up pieces, the opening programs of the longer live buckets."""
from types import SimpleNamespace

import numpy as np

from kyojin_core.engine import warm as W


class Tok:
    def __init__(self, v=1): self.v = v
    def item(self): return self.v


class St:
    compile, aux, aux_rows = True, (), []

    def __init__(self, fail_at=None):
        self.n, self.log, self._eager_progs, self.fail_at = 0, [], {"old"}, fail_at

    def prefill(self, ids):
        self.n += len(ids); self.aux_rows = [np.zeros((len(ids), 2))]
        return "lg"

    def _run(self, kind, T):
        if self.fail_at is not None and self.n >= self.fail_at:
            self._eager_progs.add(("new", self.n))
            raise RuntimeError("no jump")
        self.log.append((kind, T, self.n)); self.n += T

    def plain_run_ok(self): return True
    def pipeline_ok(self): return False
    def pipeline_rows_ok(self): return True
    def launch_rows1(self, t): self._run("rows1", 1); return Tok(), None
    def launch_plain(self, t): self._run("plain", 1); return Tok()
    def step_argmax(self, ids, taps=True): self._run("argmax", 1); return 1


class Dr:
    needs_taps, catch_up_rows = True, (8, 16)

    def __init__(self): self.log, self.fed, self.pushed = [], 0, 0
    def reset(self, ids): self.log.append(("reset", len(ids)))
    def push(self, toks): self.pushed += len(toks)
    def feed(self, rows, pos0=None): self.fed += len(rows)
    def propose(self, k): self.log.append(("draft", k, self.fed)); self.fed = 0; return [0] * k


class Eng(W.StepperWarmMixin):
    runtime_key, warm_ids, spec_depth, ctx = "cpu", list(range(20)), 3, 9000
    plan_ctx = ctx

    def __init__(self, drafter=None, **kw):
        self.st, self.drafter, self.seeds, self.resets = St(**kw), drafter, {}, 0
        self.spec_cost = SimpleNamespace(seed=self.seeds.update)

    def _reset(self): self.st.n = 0; self.fed = []; self.resets += 1
    def _join_rows(self, rows): return np.concatenate(rows)
    def _append_taps(self, rows, pos0): pass
    def _draft_ingest(self, dr, ids): dr.reset(ids)
    def _spec_policy(self, pick): return None
    def _step_rows(self, toks, **kw): self.st._run("verify", len(toks))
    def pick(self, lg): return 1

    def _verifier(self, on_taps=None, count=None):
        def verify(_, rows): self.last = len(rows[0]); self._step_rows(rows[0])
        return SimpleNamespace(spec_verify_bc=verify, commit=lambda keep: on_taps(0, np.zeros((self.last, 2)), 0))


def warm(monkeypatch, **kw):
    monkeypatch.setattr(W, "get_runtime", lambda k: SimpleNamespace(synchronize=lambda: None))
    e = Eng(**kw)
    return e


def test_a_pack_without_a_draft_head_builds_its_copy_rounds(monkeypatch):
    """the copy drafter under the measured controller: no head to draft with, every verify width built and priced all the same"""
    from kyojin_core.spec.drafters import CopyDrafter
    e = warm(monkeypatch, drafter=CopyDrafter(copy_only=True))
    e._spec_policy = lambda pick: SimpleNamespace(s1=1)
    e._verifier = lambda on_taps=None, count=None: SimpleNamespace(spec_verify_bc=lambda _, rows: e._step_rows(rows[0]), commit=lambda keep: None)
    e._read_long(list(range(2560)))
    assert sorted(e.seeds) == [1, 2, 3, 4]
    assert {T for kind, T, n in e.st.log if kind == "verify"} >= {1, 2, 3, 4}


def test_rounds_of_every_width_price_the_controller_and_build_the_head_fills(monkeypatch):
    e = warm(monkeypatch, drafter=Dr())
    e._read_long(list(range(2560)))
    assert sorted(e.seeds) == [1, 2, 3, 4] and all(v >= 0 for v in e.seeds.values())
    fills = {f for kind, *a in e.drafter.log if kind == "draft" for f in a[1:]}
    assert {1, 2, 3, 4, 9, 17} <= fills                                     # what a round of each width leaves, then a piece + the last pair
    assert e.drafter.log[-1] == ("reset", 0) and e.st.n == 0
    near = [(k, T) for k, T, n in e.st.log if n < 4096]
    assert {("verify", T) for T in (1, 2, 3, 4)} | {("rows1", 1), ("plain", 1)} <= set(near)


def test_the_opening_programs_of_the_longer_buckets_end_inside_them(monkeypatch):
    e = warm(monkeypatch, drafter=Dr())
    e._read_long(list(range(2560)))
    far = [(k, T, n) for k, T, n in e.st.log if n >= 4096]
    assert [(k, T) for k, T, _ in far[:4]] == [("verify", 2), ("verify", 3), ("rows1", 1), ("plain", 1)]
    ends = [n + T for k, T, n in far if k == "plain"]
    assert ends == [b - 1 for b in (5120, 6144, 7168, 8192, 9000)]
    p = warm(monkeypatch)                                                    # no drafter: the plain step only
    p._warm_buckets(2566)
    assert {k for k, _, _ in p.st.log} == {"argmax"} and len(p.st.log) == 5


def test_a_bucket_that_cannot_be_built_ahead_stays_compiled_for_the_request(monkeypatch):
    e = warm(monkeypatch, drafter=Dr(), fail_at=6000)
    try:
        e._warm_buckets(2566)
    except RuntimeError:
        pass
    assert e.st._eager_progs == {"old"} and e.st.n == 0


def test_a_slow_host_still_builds_what_a_request_opens_with(monkeypatch):
    monkeypatch.setattr(W, "BUCKETS_S", -1.0)
    monkeypatch.setattr(W, "ROUNDS_S", -1.0)
    e = warm(monkeypatch, drafter=Dr())
    e._read_long(list(range(2560)))
    assert sorted(e.seeds) == [1, 2, 3]
    fills = {f for kind, *a in e.drafter.log if kind == "draft" for f in a[1:]}
    assert {1, 2, 3, 9, 17} <= fills
    assert len({n for k, T, n in e.st.log if n >= 4096 and k == "plain"}) == W.BUCKETS_MIN


def test_a_block_head_names_the_backlog_of_the_first_plain_stretch():
    from kyojin_core.spec.breakeven import BE_COOL
    from kyojin_core.spec.heads.context_drafter import FixedDepthDrafter
    rows = lambda ops: FixedDepthDrafter.catch_up_rows.fget(SimpleNamespace(head=SimpleNamespace(OPS=ops)))
    assert rows("mlx") == (BE_COOL - 1,) and rows("torch") == ()


def _exec(log, fail=None):
    """an Executor over `a a+ b a a b | out`: a holds a state, b too, the last step only feeds the output"""
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Node
    ex = Executor.__new__(Executor)
    ex.w = {"w8": np.zeros((8, 8)), "w4": np.zeros((4, 8))}.__getitem__
    kinds = [("a", "w8"), ("a", "w4"), ("b", "w8"), ("a", "w8"), ("a", "w4"), ("b", "w8"), ("out", "w8")]
    steps = [Node(f"n{i}", b, (f"v{i}",), (f"v{i + 1}",), {}, {"w": w}, state="" if b == "out" else f"s{i}") for i, (b, w) in enumerate(kinds)]
    ex._seg_ok = lambda vals: False

    def run_item(n, vals):
        log.append(n.id)
        vals[n.outs[0]] = vals[n.ins[0]] + 1
    return ex, steps, run_item


def test_the_opening_of_a_piece_holds_one_step_of_every_kind_and_stops_on_demand():
    log = []
    ex, steps, run_item = _exec(log)
    assert ex._opening(steps) == 3                                 # block x weight shape; the closing step feeds the output only
    seen = []
    ex._run_opening(steps, {"v0": np.zeros(2)}, run_item, lambda outs: seen.append(len(outs)))
    assert log == ["n0", "n1", "n2"] and seen == [1, 1, 1]
    log.clear()
    ex._run_opening(steps, {"v0": np.zeros(2)}, run_item, lambda outs: False)
    assert log == ["n0"]


def test_a_full_piece_is_opened_before_the_port_only_when_it_is_wider_than_the_long_prompt():
    calls = []

    class Wide(Eng):
        meta, _probe_cfg, log = SimpleNamespace(probe_ids=lambda cfg, n: list(range(n))), {}, staticmethod(lambda m: calls.append(m))

        def __init__(self, chunk):
            super().__init__()
            self.st.chunk, self.st._set_live = chunk, lambda n: None
            self.st.o = SimpleNamespace(int32=np.array, span=np.arange, eval=lambda *a: None)
            self.st.ex = SimpleNamespace(be=None, run=lambda **kw: calls.append((len(kw["tokens"]), kw["_opening"]([]))))
    Wide(W.LONG_ROWS)._warm_wide()
    assert calls == []
    e = Wide(8192)
    e._warm_wide()
    assert calls[0] == (8192, True) and e.resets == 2 and e.st.n == 0
    e.st.ex.run = None                                             # a stepper that cannot run it: logged, the start goes on
    e._warm_wide()
    assert "skipped" in calls[-1]


def test_every_width_is_built_at_every_capacity_step_of_a_growing_kv(monkeypatch):
    """a KV buffer that grows below the first live bucket is a new program per step and per row count: all of them at warm-up, none past its step"""
    from kyojin_core.graph.mla_state import cap_bucket
    e = warm(monkeypatch, drafter=Dr())
    e.spec_depth, e.st.compile, e.st._eager_progs = 7, True, set()
    e.st.o = SimpleNamespace(cap_bucket=cap_bucket)
    e.st._set_live, e.st._capsig = lambda n: None, lambda: (1024,)
    e._warm_caps()
    built = {(cap_bucket(n + T), T) for kind, T, n in e.st.log if kind == "verify"}
    assert built == {(c, T) for c in (1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096) for T in range(1, 9)}
    e.st._capsig, e.st.log[:] = lambda: (), []
    e._warm_caps()                                                           # no growing buffer: nothing to add
    assert e.st.log == []


def test_no_capacity_step_runs_past_the_context(monkeypatch):
    """a context under the first capacity step (1024): warm-up ran at row 1017 of a 160-row state and crashed now and then"""
    from kyojin_core.graph.mla_state import cap_bucket
    e = warm(monkeypatch, drafter=Dr())
    e.ctx, e.spec_depth, e.st.compile, e.st._eager_progs = 152, 7, True, set()
    e.st.o = SimpleNamespace(cap_bucket=cap_bucket)
    e.st._set_live, e.st._capsig = lambda n: None, lambda: (160,)
    e._warm_caps()
    rows = [n + T for kind, T, n in e.st.log if kind == "verify"]
    assert rows and max(rows) <= 152
