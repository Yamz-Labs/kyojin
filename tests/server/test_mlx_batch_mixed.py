"""MLX wave mixed step (Wave._forward_mixed through the shared engine.tick.Tick): decode rows + prompt slices in ONE batch_prefill forward.
Fake stepper on the real MlxEngine, no model, no GPU."""
from kyojin_core.engine.stepper import StepperDefaults
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402

V = 97


def model(hist):
    h = 0
    for t in hist:
        h = (h * 131 + t + 7) % 1000003
    return 3 + h % (V - 3)


def ref(ids, n):
    h, out = list(ids), []
    for _ in range(n):
        t = model(h)
        out.append(t)
        h.append(t)
    return out


class Lane(StepperDefaults):
    def __init__(self, gate=None):
        self.gate = gate
        self.ex = SimpleNamespace(g=SimpleNamespace(states={"h": {}}), new_state=lambda k, spec: [], state={"h": []}, capture=set(), captured={})
        self.n = 0

    hist = property(lambda s: s.ex.state["h"])

    def rebuild(self):
        return Lane()

    def snapshot(self):
        return (list(self.hist), self.n)

    def restore(self, snap):
        self.ex.state["h"] = list(snap[0])
        self.n = snap[1]

    def prefill(self, ids):
        if self.gate is not None:
            self.gate.wait(10)
            self.gate = None
        self.hist.extend(ids)
        self.n += len(ids)
        return model(self.hist)

    def step(self, ids):
        self.hist.extend(ids)
        self.n += len(ids)
        return model(self.hist)


class Arr(list):
    def tolist(self):
        return list(self)


HOLD = Gate()                                        # the first decode step waits until the long prompt is submitted


def fake_batch_step(lanes, toks, prof=None):
    HOLD.wait()
    out = []
    for ln, t in zip(lanes, toks):
        ln.hist.append(t)
        ln.n += 1
        out.append(model(ln.hist))
    return Arr(out), out


def make_fake_batch_prefill(log):
    def fake(lanes, parts, head="none", return_logits=False):
        log.append([len(p) for p in parts])
        toks = []
        for ln, p in zip(lanes, parts):
            ln.hist.extend(p)
            ln.n += len(p)
            toks.append(model(ln.hist))
        return [toks[int(i)] for i in head], None
    return fake


def drain(h):
    toks = []
    while True:
        ev = h.events.get(timeout=20)
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            return toks, ev[1], ev[2]


@pytest.fixture
def run(monkeypatch):
    made = []

    def go(rows):
        log = []
        monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", str(rows))
        monkeypatch.setattr(BD, "batch_step", fake_batch_step)
        monkeypatch.setattr(BD, "batch_prefill", make_fake_batch_prefill(log), raising=False)
        monkeypatch.setattr(MB, "BATCH_PREFILL", "0")
        monkeypatch.setattr(MB, "PF_CHUNK", 16)
        HOLD.rearm()
        st = Lane()
        eng = ME.MlxEngine(lambda: st, ctx=4096, log=lambda *a: None, pick=lambda lg: lg, chunk=64, slots=4)
        eng.start()
        assert eng.ready.wait(5) and eng.load_error is None
        eng.batch_slots = 4
        made.append(eng)
        short = [[5 + k, 9, 11 + k, 13] for k in range(3)]
        long = [5 + (i * 37) % 80 for i in range(300)]
        hs = [eng.submit(p, max_new=40) for p in short]
        HOLD.reached()                                              # the first decode step holds
        hs.append(eng.submit(long, max_new=8))
        HOLD.set()
        res = [drain(h) for h in hs]
        return eng, log, res, short + [long]

    yield go
    for e in made:
        e.stop()


def test_mixed_decoders_emit_every_tick_and_tokens_match_off(run):
    eng, log, res, prompts = run(64)
    for (toks, reason, _), p, n in zip(res, prompts, (40, 40, 40, 8)):
        assert toks == ref(p, n) and reason == "length"
    assert eng.stats["mixed_steps"] > 0
    reading = [r for r in log if len(r) == 4 and r[3] > 1]              # forwards with a prompt slice of the 4th lane
    assert len(reading) >= 3 and all(r[:3] == [1, 1, 1] for r in reading), log    # the 3 decoders ride along on EVERY slice
    assert sum(r[3] for r in log if len(r) == 4) == 300           # the whole prompt was read inside mixed forwards
    eng0, log0, res0, _ = run(0)
    assert [r[0] for r in res0] == [r[0] for r in res]


def test_flag_zero_has_no_mixed_step(run):
    eng, log, res, prompts = run(0)
    assert eng.stats.get("mixed_steps", 0) == 0
    assert not any(len(r) > 1 and 1 in r and max(r) > 1 for r in log)
    for (toks, _, _), p, n in zip(res, prompts, (40, 40, 40, 8)):
        assert toks == ref(p, n)


def test_mixed_step_waits_for_the_decode_step_in_flight(run, monkeypatch):
    """a launched step already holds the decoders' next rows: the mixed step may not feed them again (every row is read once, tokens == flag off)"""
    launched = []

    def launch(lanes, toks):
        HOLD.wait()
        launched.append(len(lanes))
        return fake_batch_step(lanes, toks)[0]
    monkeypatch.setattr(BD, "batch_launch", launch, raising=False)
    eng, log, res, prompts = run(64)
    assert launched and eng.stats["mixed_steps"] > 0
    assert sum(r[3] for r in log if len(r) == 4) == 300, log   # a prompt that arrives behind a launched step waits one tick: no lone read
    for (toks, reason, _), p, n in zip(res, prompts, (40, 40, 40, 8)):
        assert toks == ref(p, n) and reason == "length"


def test_the_last_prompt_row_after_a_mark_is_a_row_of_the_decode_round(run, monkeypatch):
    """a mark cuts a prompt one row before its end: that row joins the decoders' next round (no forward of its own), replies as without the cut"""
    cuts = lambda self, ln: tuple(n for n in (len(ln.s.ids) - 1,) if n > 0)      # noqa: E731
    monkeypatch.setattr(MB.Wave, "_cut_points", cuts)
    eng, log, res, prompts = run(0)
    for (toks, reason, _), p, n in zip(res, prompts, (40, 40, 40, 8)):
        assert toks == ref(p, n) and reason == "length"
    assert eng.stats["prompt_rows_decoded"] >= 1
