"""PlainVerify: the plain batched round runs through spec.round.run_batch (no draft, same walk / keep / commit / push as the spec round)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.batch_spec import DeviceRows, PlainVerify
from kyojin_core.spec.round import SpecState, pushed_keep, run_batch


class _Bp:
    def __init__(self):
        self.calls = []

    def run(self, last, p0s):
        self.calls.append((list(last), list(p0s)))
        lg = torch.zeros(len(last), 1, 8)
        for i, t in enumerate(last):
            lg[i, 0, (t + 1) % 8] = 1.0
        return lg

    def outputs(self):
        return {"hn": torch.arange(len(self.calls[-1][0]) * 2, dtype=torch.float32).reshape(-1, 2)}


class _Dr:
    def __init__(self):
        self.fed, self.pushed = [], []
        self.name = "fake"

    def feed(self, x):
        self.fed.append(x.clone())

    def push(self, t):
        self.pushed.append(list(t))


def test_plain_round_through_run_batch():
    bp, drs = _Bp(), [_Dr(), _Dr(), _Dr()]
    pv = PlainVerify([None] * 3, bp, ["hn"])
    bc = DeviceRows([0, 2], None, [4, 9, 6], [1, 5, 3], drafters=drs)
    sts = [SpecState(drafter=d) for d in drs]
    items = [(None, sts[0], 1, 0, 0), (None, sts[2], 3, 0, 0)]
    res = run_batch(pv, bc, items, drafts=[[], []])
    assert bp.calls == [([1, 5, 3], [4, 9, 6])]                       # frozen row 1 rides along
    assert [r.emitted for r in res] == [[2], [4]] and all(r.drafted == 0 for r in res)
    assert drs[0].pushed == [[2]] and drs[2].pushed == [[4]] and drs[1].pushed == []
    assert drs[0].fed[0].shape == (1, 2) and not drs[1].fed
    assert sts[0].plain_rows == 1 and bc.ks == [0] * 3


def test_plain_round_stop_and_choose():
    bp, dr = _Bp(), _Dr()
    pv = PlainVerify([None], bp, ["hn"], choose=lambda rows: [7])
    bc = DeviceRows([0], None, [0], [1], drafters=[dr])
    st = SpecState(drafter=dr)
    seen, reasons = [], [None]

    def left(i):                                                       # as the engine: a leaving slot's head is neither fed nor pushed
        bc.drafters[i] = None
        st.drafter = _Dr()
    keep = pushed_keep(lambda i, t: (seen.append(t), "stop")[1], reasons, left)
    res = run_batch(pv, bc, [(None, st, 1, 0, 0)], drafts=[[]], keep=keep)
    assert seen == [7] and reasons == ["stop"] and res[0].emitted == [7] and not dr.fed and not dr.pushed


@pytest.mark.parametrize("ks", [[0, 0], [2, 1]])
def test_stream_taps_keep_their_rows(ks):
    """a trunk with parallel streams taps [rows, hc, D]: a session is fed its own rows with every stream, never streams taken as rows"""
    hc, D, M = 4, 3, max(ks) + 1
    hn = torch.arange(len(ks) * M * hc * D, dtype=torch.float32).reshape(len(ks) * M, hc, D)

    class _Graph:
        def outputs(self):
            return {"l1.out": hn}

    pv = PlainVerify([None] * len(ks), None, ["l1.out"])
    pv.bc = DeviceRows(range(len(ks)), None, [0] * len(ks), [1] * len(ks))
    pv.bc.ks = ks
    got = pv._outputs(_Graph(), [r * M for r in range(len(ks))], ks)
    for r, t in enumerate(got):
        assert torch.equal(t, hn[r * M:r * M + ks[r] + 1])
