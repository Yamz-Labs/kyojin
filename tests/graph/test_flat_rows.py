# SPDX-License-Identifier: MIT
"""A verify pass in which every session brings its own number of drafts (graph/flat_rows): the same tokens as plain decode for each of them, whatever the
mix, with sessions that join and leave between rounds, and nothing written by a row that nobody drafted."""
import pytest

from kyojin_core.graph.flat_rows import grid_width, lane_positions, layout, row_names, total_for, verify_totals


def test_layout_ties_the_two_forms():
    gi, fi, offs = layout([2, 0, 1], M=3, S=8)
    assert offs == [0, 3, 4, 6]
    assert gi == [0, 1, 2, 3, 3, 3, 4, 5, 5]                         # a row past a session's drafts repeats its last one
    assert fi == [0, 1, 2, 3, 6, 7, 0, 0]                            # the spare rows of the total are in no session's block
    assert [gi[g] for g in fi[:6]] == list(range(6))
    assert layout([1], M=2, S=2, lanes=2)[0] == [0, 1, 0, 0]
    assert lane_positions([7, 3], 2, lanes=3) == [7, 8, 3, 4, 0, 1]
    assert total_for(9, (8, 12, 40)) == 12
    with pytest.raises(ValueError):
        layout([2, 2], M=3, S=5)
    with pytest.raises(ValueError):
        layout([3], M=3, S=5)


def test_only_what_follows_from_the_tokens_is_a_row():
    from types import SimpleNamespace as N
    nodes = [N(ins=("tokens",), outs=("x",), state=""), N(ins=(), outs=("sinks",), state=""), N(ins=("x", "pos"), outs=("sel",), state="i"),
             N(ins=("x", "sel", "sinks"), outs=("y",), state="kv")]
    rows, inner = row_names(nodes)
    assert "sinks" not in rows and {"x", "sel", "y"} <= rows
    assert "sel" in inner and "x" not in inner


torch = pytest.importorskip("torch")
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.flat_rows import FlatRows  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from kyojin_core.spec.batch_runner import rewind_rows  # noqa: E402
from tests import pack_families  # noqa: E402


REPLAYS = {"ernie5_5_moe"}                                          # its ring and pool rewind in place on a card only: here the kept rows are read again


def _flat_round(execs, p0s, rows, M, S):
    """rows[i] = [last, drafts ..] of session i -> the argmax after each of its rows"""
    ks = [len(r) - 1 for r in rows]
    gi, fi, offs = layout(ks, M, S)
    gp = lane_positions(p0s, M)
    grid = [t for r in rows for t in r + [r[-1]] * (M - len(r))]
    L = lambda v: torch.tensor(v)
    with SI.verify_pass():
        out = run_batch(execs, rows=M, tokens=L([grid[g] for g in fi]), pos=L([gp[g] for g in fi]), flat=FlatRows(M, L(gi), L(fi), L(gp)))
    lg = out["logits"]
    assert lg.shape[0] == S
    return [lg[a:a + k + 1].argmax(-1).tolist() for a, k in zip(offs, ks)]


@pytest.mark.parametrize("spare", [0, 3])
@pytest.mark.parametrize("family", pack_families.families())
def test_every_mix_gives_the_plain_tokens(family, spare, monkeypatch):
    """every state kind of the toy families; a full, a wrong and no draft side by side; the mix moves over the sessions, one leaves, one joins"""
    make, ids = pack_families.build(family, monkeypatch)
    prompts, n, M = [ids[i:i + 20 + 5 * i] for i in range(4)], 12, 4
    ref = make(max_ctx=128, max_sessions=4)
    want = []
    for p in prompts:
        s = ref.open()
        lg, out = ref.prefill(s, p), []
        for _ in range(n + M + 1):
            out.append(int(lg.argmax()))
            lg = ref.decode_round({s: out[-1]})[s]
        want.append(out)
    pool = make(max_ctx=128, max_sessions=4)
    sids = [pool.open() for _ in prompts]
    got = [[int(pool.prefill(s, p).argmax())] for s, p in zip(sids, prompts)]
    for s in sids:
        SI.arm_states(pool.sess[s]["ex"].state, M)
    pos = [len(p) for p in prompts]
    mixes = [(3, 0, 1), (0, 3, 2), (1, 1, 0), (0, 0, 3), (3, 3, 3), (0, 0, 0)]
    for r in range(40):
        live = [i for i in ((0, 1, 2) if r < 3 else (1, 2, 3)) if len(got[i]) < n]
        if not live:
            break
        ks = mixes[r % len(mixes)][:len(live)]
        rows = []
        for i, k in zip(live, ks):
            d = want[i][len(got[i]):len(got[i]) + k]
            if k > 1 and r % 2:
                d[1] = (d[1] + 1) % 16 or 1                         # a wrong draft: its row and the next leave no trace
            rows.append([got[i][-1]] + d)
        execs = [pool.sess[sids[i]]["ex"] for i in live]
        light = family not in REPLAYS
        snaps = [SI.snapshot_states(e.state, light=light) for e in execs]
        am = _flat_round(execs, [pos[i] for i in live], rows, M, sum(ks) + len(live) + spare)
        for i, row, a, e, sn in zip(live, rows, am, execs, snaps):
            acc = 0
            while acc < len(row) - 1 and row[acc + 1] == a[acc]:
                acc += 1
            keep, p0 = row[:acc + 1], pos[i]
            again = None if light else (lambda e=e, keep=keep, p0=p0: e.run(tokens=torch.tensor(keep), pos=torch.arange(p0, p0 + len(keep))))
            rewind_rows(e.state, sn, acc + 1, M, again)
            pos[i] += acc + 1
            got[i] += row[1:acc + 1] + [a[acc]]
    for i in (1, 2, 3):
        assert len(got[i]) >= n and got[i][:n] == want[i][:n], i


def test_a_value_without_the_row_axis_is_refused():
    from kyojin_core.graph.flat_rows import FlatRows
    from kyojin_core.graph.ops import get_ops
    fl, o = FlatRows(2, torch.tensor([0, 0, 1, 2]), torch.tensor([0, 2, 3]), None), get_ops("torch")
    fl.rows = {"x"}
    assert fl.grid(o, "x", 0, torch.arange(3)[:, None]).reshape(-1).tolist() == [0, 0, 1, 2]
    assert fl.flat(o, "x", 1, torch.arange(4)[:, None]).reshape(-1).tolist() == [0, 2, 3]
    for call, bad in ((fl.grid, torch.zeros(4, 1)), (fl.grid, (1, 2)), (fl.flat, torch.zeros(2, 2, 1))):
        with pytest.raises(TypeError, match="x: "):
            call(o, "x", 2, bad)


def test_verify_totals_have_a_tier_one_draft_a_lane_under_the_longest():
    assert verify_totals(4, 5) == [8, 12, 16, 20, 24]
    assert [total_for(rows, verify_totals(4, 5)) for rows in (17, 20, 21)] == [20, 20, 24]
    assert verify_totals(4, 2) == [8, 12] and verify_totals(4, 1) == [8] and verify_totals(2, 5) == [4, 6, 8, 10, 12]


def test_grid_width_is_exact_up_to_8_rows_then_a_multiple_of_8():
    assert [grid_width(R) for R in (1, 3, 5, 8, 9, 15, 16, 17)] == [1, 3, 5, 8, 16, 16, 16, 24]
    for lanes, kmax in ((4, 7), (4, 15), (8, 15)):                  # a gate's equal budgets keep their totals under the wider grid
        assert all(lanes * (k + 1) in verify_totals(lanes, 15) for k in (1, kmax))
