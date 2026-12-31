"""batch_verify with another number of drafts per lane (graph/flat_rows on the lazy pass): each lane's tokens and taps are those of its rows verified
alone, the states rewind to the accepted rows, and one trace serves every way to share the rows."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

import kyojin_core.backends.mlx_batch_decode as BD  # noqa: E402
from kyojin_core.spec.round import walk  # noqa: E402
from kyojin_core.spec.stepper_spec import EngineSpecMixin  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from tests.graph.test_prefix_snapshot import QCFG, V, _qweights, _toks  # noqa: E402

CAP, CHUNK = 128, 16
N_NEW = 10


def _lane(tw, on, prompt):
    wget, cfg = tw
    mx.set_default_device(mx.cpu)
    st = Stepper(Executor(build(dict(cfg), None), MLXBackend(), wget, new_state_fixed(CAP)), chunk=CHUNK, compile=on, aux=("l3.out",))
    lg = st.prefill(prompt)
    return st, int(mx.argmax((lg[0] if isinstance(lg, tuple) else lg)[-1]).item())


def _plain(tw, prompt, n):
    st, t = _lane(tw, False, prompt)
    out = [t]
    for _ in range(n):
        o = st.step([out[-1]])
        out.append(int(mx.argmax((o[0] if isinstance(o, tuple) else o)[-1]).item()))
    return out


@pytest.fixture(scope="module")
def tw():
    """a hybrid of recurrent + convolution blocks and one attention block"""
    mx.set_default_device(mx.cpu)
    get, W = _qweights(), {}

    def wget(n):
        if n not in W:
            t = get(n)
            W[n] = None if t is None else mx.array(t.numpy())
        return W[n]
    return wget, QCFG


def _prompts():
    return [_toks(21, 1), _toks(33, 2)]


@pytest.mark.parametrize("on", [False, True])
def test_every_mix_gives_the_plain_tokens(tw, monkeypatch, on):
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", on)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
    P = [*_prompts()[:2], _prompts()[0][:-1], _prompts()[1][:-2]]
    want = [_plain(tw, p, N_NEW + 6) for p in P]
    lanes, got = [], []
    for p in P:
        st, t = _lane(tw, on, p)
        lanes.append(st)
        got.append([t])
    replays = []
    ver = EngineSpecMixin.lane_verifier(lambda ls, rows, greedy: BD.batch_verify([ln.st for ln in ls], rows), lambda ln, toks: replays.append(toks))
    ver.ragged = True
    mixes = [(3, 0, 1), (0, 3, 0), (1, 1, 0), (0, 0, 3), (3, 3, 3), (3, 0, 0), (0, 1, 3)]
    for r in range(30):
        live = [i for i in ((0, 1, 2) if r < 3 else (1, 2, 3)) if len(got[i]) < N_NEW]
        if not live:
            break
        rows = []
        for i, k in zip(live, mixes[r % len(mixes)]):
            d = want[i][len(got[i]):len(got[i]) + k]
            if k > 1 and r % 2:
                d[1] = (d[1] + 1) % V
            rows.append([got[i][-1]] + d)
        ver.lanes = [SimpleNamespace(st=lanes[i], fed=None) for i in live]
        v = ver.spec_verify_bc(None, rows)
        assert [len(a) for a in v.argmax] == [len(t) for t in v.taps] == [len(row) for row in rows]
        acc = [walk(row[1:], a)[0] for row, a in zip(rows, v.argmax)]
        n0 = [lanes[i].n - max(map(len, rows)) for i in live]
        v.commit(acc)
        for i, row, a, k, n in zip(live, rows, v.argmax, acc, n0):
            assert lanes[i].n == n + k + 1
            got[i] += row[1:k + 1] + [a[k]]
    assert replays == []
    assert not BD.ROUNDS._VNO and bool(BD.ROUNDS._VPROGS) == on
    for i in (1, 2, 3):
        assert got[i][:N_NEW] == want[i][:N_NEW], i


def test_one_trace_for_every_way_to_share_the_rows(tw, monkeypatch):
    out = {}
    P = [*_prompts()[:2], _prompts()[0][:-1]]
    for on in (False, True):
        monkeypatch.setattr(BD.ROUNDS, "COMPILE", on)
        monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
        BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
        L = [_lane(tw, on, p)[0] for p in P]
        got = [BD.batch_verify(L, rows) for rows in ([[5, 9, 13, 2], [6], [7]], [[3], [8, 4, 1, 1], [2]])]
        out[on] = [(am, [np.asarray(t) for t in taps]) for am, taps in got]
        assert len(BD.ROUNDS._VPROGS) == int(on) and not BD.ROUNDS._VNO
    for (a, ta), (b, tb) in zip(out[True], out[False]):
        assert a == b
        for x, y in zip(ta, tb):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_an_eager_pass_runs_no_filler_row(tw, monkeypatch):
    """the row totals spare traces: without one, 3 lanes of 4, 1 and 2 rows are 7 rows, not the 9 of the next total"""
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", False)
    seen, run = [], BD.ROUNDS._rows_pass
    monkeypatch.setattr(BD.ROUNDS, "_rows_pass", lambda lanes, flat, *a, **k: (seen.append(len(flat)), run(lanes, flat, *a, **k))[1])
    L = [_lane(tw, False, p)[0] for p in (*_prompts()[:2], _prompts()[0][:-1])]
    BD.batch_verify(L, [[5, 9, 13, 2], [6], [7, 1]])
    assert seen == [7]


def test_a_wider_grid_computes_no_more_rows_and_gives_the_same_tokens(tw, monkeypatch):
    """3 lanes of 10, 9 and 8 rows: the grid takes 16 rows a lane (one program for every longest row of 9 .. 16), the row-wise blocks run the 27 rows that
    10 rows a lane ask for, not the 45 of the next total under 16; a lane that is not compiled keeps its own width"""
    rows = [[5, 9, 13, 2, 7, 1, 3, 8, 4, 6], [6, 2, 9, 1, 1, 4, 3, 2, 5], [7, 3, 3, 9, 2, 8, 1, 4]]
    P, out, asked = [*_prompts()[:2], _prompts()[0][:-1]], {}, []
    plan = type(BD.ROUNDS)._plan
    monkeypatch.setattr(type(BD.ROUNDS), "_plan", lambda self, lanes, lbs, R=None, S=None, greedy=True: (asked.append((R, S)), plan(self, lanes, lbs, R, S, greedy=greedy))[1])
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    for on in (False, True):
        BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
        L = [_lane(tw, on, p)[0] for p in P]
        for ln in L:
            ln.max_rows = 32
        n0 = [ln.n for ln in L]
        am, taps = BD.batch_verify(L, rows)
        out[on] = am, [np.asarray(t) for t in taps]
        assert [ln.n - n for ln, n in zip(L, n0)] == [16 if on else 10] * 3 and len(BD.ROUNDS._VPROGS) == int(on) and not BD.ROUNDS._VNO
    assert asked == [(10, 27), (16, 27)]
    assert out[True][0] == out[False][0] and [len(a) for a in out[True][0]] == [10, 9, 8]
    for x, y in zip(out[True][1], out[False][1]):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)
