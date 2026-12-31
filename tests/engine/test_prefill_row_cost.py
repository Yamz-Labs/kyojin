"""The lone read is not split by a guess: the pace of a pass is learned from long passes (a short one is nearly all fixed cost), and the memory a prompt row
takes is what this server measured on its long warm prompt, with the whole margin kept."""
import types
from types import SimpleNamespace

import pytest

from kyojin_core.engine import scheduler as S
from kyojin_core.engine.prompt_read import PromptRead, RowCost, metered
from kyojin_core.spec import graph_spec as GS

GIB, MIB = 2 ** 30, 2 ** 20


# ---- the pace --------------------------------------------------------------------------------------------------------------------------------------
def test_a_short_pass_does_not_slow_the_pace_a_long_one_set():
    g = S.LongReadGate()
    g.learn_alone(8256, 4.6)                                           # the long warm prompt
    long = g.alone
    g.learn_alone(664, 0.564)                                          # nearly all fixed cost
    assert g.alone == long
    g.learn_alone(664, 0.2)                                            # read faster than the long one: that was the slow measure
    assert g.alone == pytest.approx(664 * S.PASS_ALONE_S / 0.2)
    g.learn_alone(8256, 6.0)                                           # as long as the longest seen: the pace now, down too
    assert g.alone == pytest.approx(8256 * S.PASS_ALONE_S / 6.0)
    g.learn_alone(4096, 2 * S.PASS_ALONE_S)                            # shorter, but past the aim: the card got slower
    assert g.alone == pytest.approx(2048) and g.alone_rows == 8256


def _lane_at_the_start(n, cuts):
    s = SimpleNamespace(ids=list(range(n)), cuts=cuts, cached=0, rope=None)
    return SimpleNamespace(s=s, off=0, nxt=None, coal=0, coal_marked=False, marked=False, leads=[4096])


@pytest.mark.parametrize("warm, stop", [(False, 4096), (True, 0)])
def test_a_short_request_just_before_a_long_one_does_not_end_its_pass_at_a_mark(monkeypatch, warm, stop):
    monkeypatch.setattr(S.sched, "pc_keep", lambda: 4)
    lane, gate = _lane_at_the_start(8252, (4096, 8192)), S.LongReadGate()
    host = S.PrefillCuts()
    host.__dict__.update(_marks_free=lambda: True, _tap_grain=lambda: 64, _tap_reach=lambda: None, _long_gate=gate, _feed=lambda s: s.ids, _lanes=lambda: [lane])
    if warm:
        gate.learn_alone(8256, 4.6)
    gate.learn_alone(664, 0.564)
    assert host._next_cut(lane) == stop


def test_the_long_warm_prompt_teaches_the_pace(monkeypatch):
    clock = iter([100.0, 104.6, 104.6])
    monkeypatch.setattr(S.time, "time", lambda: next(clock))
    monkeypatch.setattr(S, "long_prompt", lambda ids, ctx, rows: list(range(8256)))
    read = []
    host = SimpleNamespace(warm_ids=[1], _long_gate=S.LongReadGate(), _long_plan=lambda: (12288, 8256), _read_long=read.append, log=lambda s: None, thread_name="t")
    S.EngineLifecycleMixin._warm_long(host)
    assert len(read) == 1 and host._long_gate.alone == pytest.approx(8256 * S.PASS_ALONE_S / 4.6) and host._long_gate.alone_rows == 8256


# ---- the memory of a row ------------------------------------------------------------------------------------------------------------------------------
class _Device:
    """active / peak bytes as the torch runtime reports them"""

    def __init__(self):
        self.active = self.peak = 3 * GIB

    def reset_peak(self):
        self.peak = self.active

    def active_bytes(self):
        return self.active

    def peak_bytes(self):
        return self.peak

    def forward(self, rows):                                           # 0.2 MiB of scratch a row + 0.04 MiB a row it keeps
        self.peak = max(self.peak, self.active + rows * MIB // 5 + rows * MIB // 25)
        self.active += rows * MIB // 25


class _Read(PromptRead):
    def __init__(self, dev, n, chunk):
        super().__init__(SimpleNamespace(state={}), list(range(n)), chunk=chunk)
        self.dev = dev

    def run(self, part, a):
        self.dev.forward(len(part))


def test_the_meter_takes_the_widest_forward(monkeypatch):
    monkeypatch.setattr("kyojin_core.engine.prompt_read.host_rows", lambda ex: SimpleNamespace(read_ahead=lambda *a: None))
    dev = _Device()
    with metered(RowCost(dev)) as cost:
        _Read(dev, 8256, 4096).read()                                  # 4096 + 4096 + 64: the tail is nearly all fixed cost and is not the figure
    assert (cost.rows, cost.reach) == (4096, 8256) and cost.row_bytes == pytest.approx(0.24 * MIB, rel=1e-3)
    before = (cost.rows, cost.bytes)
    _Read(dev, 16000, 16000).read()                                    # outside the block: not measured
    assert (cost.rows, cost.bytes) == before


def test_the_batch_engine_keeps_what_its_long_warm_read_took(monkeypatch):
    B = pytest.importorskip("kyojin_core.server.batch_engine")
    monkeypatch.setattr("kyojin_core.engine.prompt_read.host_rows", lambda ex: SimpleNamespace(read_ahead=lambda *a: None))
    dev = _Device()
    dev.accel = lambda: True
    monkeypatch.setattr(B, "_rt", lambda: dev)
    pool = SimpleNamespace(be=SimpleNamespace(), stream=lambda sid, ids, n: _Read(dev, len(ids), 4096).read())
    B.BatchGraphEngine._read_long(SimpleNamespace(pool=pool, sid=0, log=lambda s: None), list(range(8256)))
    row, reach = pool.be.prefill_row_cost
    assert reach == 8256 and row == pytest.approx(0.24 * MIB, rel=1e-3)
    B.BatchGraphEngine._read_long(SimpleNamespace(pool=pool, sid=0, log=lambda s: None), list(range(2112)))     # a re-warm on a shorter prompt
    assert pool.be.prefill_row_cost == (row, reach)


@pytest.fixture
def plan(monkeypatch):
    caps = SimpleNamespace(vram_prefill=True, accel=True, prefill_rows=0)
    monkeypatch.setattr("kyojin_core.backends.caps.of", lambda *a, **k: caps)
    monkeypatch.setattr("kyojin_core.backends.caps.current", lambda *a, **k: caps)
    monkeypatch.delenv("KYOJIN_PREFILL_CHUNK", raising=False)

    def rows(free, be, ch=1024, n=8252, end=8252, ex=None):
        monkeypatch.setattr(GS, "alloc_free_bytes", lambda: int(free))
        return GS.prefill_big_chunk(ch, n, be=be, ex=ex, end=end)
    return rows


def test_a_measured_row_reads_in_one_pass_what_the_constant_split(plan):
    row, margin = 0.2 * MIB, GS.PF_BIG_MARGIN_GIB * GIB
    constant, measured = types.SimpleNamespace(device_kind="cuda"), types.SimpleNamespace(device_kind="cuda", prefill_row_cost=(row, 8256))
    free = 3.36 * GIB
    assert plan(free, constant) == 4096 and plan(free, measured) == 8252


def test_the_margin_stays_whole_beside_the_measured_pass(plan):
    row, margin = 0.2 * MIB, GS.PF_BIG_MARGIN_GIB * GIB
    be = types.SimpleNamespace(device_kind="cuda", prefill_row_cost=(row, 8256))
    need = 8252 * row + margin                                         # the whole pass, not the rows over a base chunk, beside the margin
    assert plan(need + MIB, be) == 8252
    assert plan(need - MIB, be) == 8192                                # it does not fit with the margin: split
    assert plan(8192 * row + margin - MIB, be) == 4096
    assert plan(4096 * row + margin - MIB, be) == 2048


def test_beyond_the_measured_context_the_constants_stand(plan):
    be = types.SimpleNamespace(device_kind="cuda", prefill_row_cost=(0.01 * MIB, 8256))
    ex = SimpleNamespace(g=SimpleNamespace(required_blocks=lambda: ["moe"]))
    free = 3.36 * GIB
    assert plan(free, be, n=8252, end=8252, ex=ex) == 8252             # measured: what the MoE takes is in the figure
    assert plan(free, be, n=8252, end=40000) == 4096                   # a read that ends past the measured context: scratch may grow with it
    assert plan(free, be, n=30000, end=30000) == 4096
