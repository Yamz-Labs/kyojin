"""MoeGather routing per call (T6): which launch path a decode call takes for each row count under the combo flags
(KYOJIN_ROUTED_FX + KYOJIN_MOEFUSE=2). No Metal kernel runs: the stage methods are replaced by recorders and the
dispatch logic of MoeGather.__call__ / chain_ok / fx_ok / the union election is exercised on mx.cpu."""
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
M = pytest.importorskip("kyojin_core.ext.mlx.moe")

TOPK = 6


def gather(union=False, grouped=True, calls=None, expert_bytes=M.UNION_MIN_BYTES):
    """a MoeGather without weights: the attributes __call__ reads, stage methods recording their name"""
    g = M.MoeGather.__new__(M.MoeGather)
    g.union, g.grouped, g.hotk, g.topk, g.cb, g.nproj = union, grouped, 0, TOPK, "mul1", 2
    g.g = SimpleNamespace(kt=64)
    g.expert_bytes = expert_bytes
    g.calls = [] if calls is None else calls

    def rec(name, ret):
        def f(*a, **k):
            fused = bool(M.MOEFUSE and g._rows >= M.MOEFUSE)          # what __call__ elects for this call
            if name in ("gemv_gu", "gemv_dn"):
                assert a[-1] == (union or fused)
            g.calls.append(("union" if union or fused else "outer", name + ("_fx" if "fx_fq8" in k else "")))
            return ret
        return f
    pair = (None, "xh2")
    g.chain_gu = rec("chain_gu", pair)
    g.chain_dn, g.rot_gu = rec("chain_dn", "y"), rec("rot_gu", "xh")
    g.gemv_gu, g.mid, g.gemv_dn, g.final = rec("gemv_gu", "p"), rec("mid", "xh2"), rec("gemv_dn", "p2"), rec("final", "y")
    g._call_grouped = lambda *a, **k: g.calls.append(("outer", "grouped")) or "y"
    g._params = lambda rows: {"tgu": 4}
    return g


@pytest.fixture
def combo(monkeypatch):
    monkeypatch.setattr(M, "CHAIN", True)
    monkeypatch.setattr(M, "ROUTED_FX", True)
    monkeypatch.setattr(M, "UGROUPED", 0)
    monkeypatch.setattr(M.S, "fx_ok", lambda kt, tgk: True)
    monkeypatch.setattr(M, "MOEFUSE", 2)


def call(g, rows):
    x = mx.zeros((rows, 8), dtype=mx.float16)
    ids = mx.array([[(r + j) % 64 for j in range(TOPK)] for r in range(rows)], dtype=mx.int32)
    wts = mx.ones((rows, TOPK), dtype=mx.float32)
    g.calls.clear()
    g._rows = rows
    g(x, ids, wts)
    return list(g.calls)


def test_rows1_takes_the_fx_chain_under_the_combo(combo):
    """rows 1 with MOEFUSE=2: never the union election, the rot rides the gate/up gather GEMV"""
    assert call(gather(), 1) == [("outer", "chain_gu_fx"), ("outer", "chain_dn")]


def test_rows2_to_8_chain_the_union(combo):
    """mid and the combine ride the union launches (3 per layer); the rot stays its own launch: a leader reads the rows of up to 8 members"""
    for rows in (2, 4, 8):
        assert call(gather(), rows) == [("union", n) for n in ("rot_gu", "chain_gu", "chain_dn")]


def test_small_experts_keep_the_gather_chain_up_to_8_rows(combo):
    """under UNION_MIN_BYTES the union kernel costs more than the shared decodes return: 2 to 8 rows take the one-row launches (nor the grouped GEMV)"""
    for rows in (2, 4, 8):
        g = gather(expert_bytes=M.UNION_MIN_BYTES - 1)
        g.chain_gu = lambda *a, **k: g.calls.append("gu_fx" if "fx_fq8" in k else "gu") or (None, "xh2")
        g.chain_dn = lambda *a, **k: g.calls.append("dn") or "y"
        assert call(g, rows) == ["gu_fx", "dn"]


@pytest.mark.parametrize("rows", [2, 8, 9, 16, 32])
def test_large_experts_share_their_decode_up_to_the_union_cap(combo, monkeypatch, rows):
    """with the split-by-8 off (test_split8_* cover it on): one union chain whatever the rows"""
    monkeypatch.setattr(M, "SPLIT8", False)
    assert call(gather(), rows) == [("union", n) for n in ("rot_gu", "chain_gu", "chain_dn")]


def test_over_the_union_cap_without_slices_the_plain_gather_stays_unchained(combo, monkeypatch):
    monkeypatch.setattr(M, "SPLIT8", False)
    monkeypatch.setattr(M, "UNION_SLICES", False)
    assert call(gather(), M.S.UNION_ROWS + 1) == [("union", n) for n in ("rot_gu", "gemv_gu", "mid", "gemv_dn", "final")]


def split_gather(expert_bytes=M.UNION_MIN_BYTES, seen=None):
    """gather() whose stages compute a real value from their rows: row r -> sum of wts * ids of the row, plus x; `seen` gets the rows of every launch chain"""
    g = gather(expert_bytes=expert_bytes)
    seen = [] if seen is None else seen

    def value(x, ids, wts):
        return x.astype(mx.float32) + (ids.reshape(x.shape[0], TOPK).astype(mx.float32) * wts.reshape(x.shape[0], TOPK)).sum(1, keepdims=True)

    def chain_gu(x, ids, wts, rows, **k):
        seen.append(rows)
        return None, value(x, ids, wts)

    g.rot_gu = lambda x, ids, fq8, perm=False: x
    g.fx_ok = lambda *a: False
    g.chain_gu = chain_gu
    g.chain_dn = lambda xh2, *a: xh2
    g.gemv_gu = lambda x, ids, rows, union: (seen.append(rows), x)[1]
    g.mid = lambda part, ids, wts, rows, perm=False: value(part, ids, wts)
    g.gemv_dn = lambda xh2, ids, rows, union: xh2
    g.final = lambda part2, ids, wts, rows: part2
    return g, seen


def run_split(g, rows):
    x = mx.arange(rows * 8, dtype=mx.float16).reshape(rows, 8)
    ids = mx.array([[(r * 5 + j) % 64 for j in range(TOPK)] for r in range(rows)], dtype=mx.int32)
    wts = mx.array([[0.5 + 0.25 * j + r for j in range(TOPK)] for r in range(rows)], dtype=mx.float32)
    y = g(x, ids, wts)
    mx.eval(y)
    return y


@pytest.mark.parametrize("rows,slices", [(33, [32, 1]), (40, [32, 8]), (42, [32, 10])])
def test_over_the_union_cap_the_call_runs_as_union_slices(combo, monkeypatch, rows, slices):
    monkeypatch.setattr(M, "SPLIT8", False)
    g, seen = split_gather()
    y = run_split(g, rows)
    assert seen == slices
    monkeypatch.setattr(M, "UNION_SLICES", False)
    seen.clear()
    ref = run_split(g, rows)
    assert seen == [rows] and y.shape == ref.shape and mx.array_equal(y, ref)


def test_experts_without_the_union_are_never_sliced(combo, monkeypatch):
    monkeypatch.setattr(M, "SPLIT8", False)
    g, seen = split_gather(expert_bytes=M.UNION_MIN_BYTES - 1)
    run_split(g, M.S.UNION_ROWS + 8)
    assert seen == [M.S.UNION_ROWS + 8]


@pytest.fixture
def split8(monkeypatch):
    monkeypatch.setattr(M, "SPLIT8", None)
    monkeypatch.setenv("KYOJIN_MOE_SPLIT8", "1")


@pytest.mark.parametrize("rows,slices", [(9, [8, 1]), (12, [8, 4]), (16, [8, 8]), (24, [8, 8, 8])])
def test_split8_slices_over_8_rows_and_matches_unsplit(combo, split8, rows, slices):
    g, seen = split_gather()
    before = M.SPLIT8_CALLS
    y = run_split(g, rows)
    assert seen == slices and M.SPLIT8_CALLS == before + 1
    M.set_split8(False)
    seen.clear()
    ref = run_split(g, rows)
    assert seen == [rows] and M.SPLIT8_CALLS == before + 1
    assert y.shape == ref.shape and mx.array_equal(y, ref)


def test_split8_never_splits_small_experts(combo, split8):
    g, seen = split_gather(expert_bytes=M.UNION_MIN_BYTES - 1)
    M.set_split8(True)
    run_split(g, 16)
    assert seen == [16]


@pytest.mark.parametrize("rows", [2, 8])
def test_split8_leaves_up_to_8_rows(combo, split8, rows):
    g, seen = split_gather()
    before = M.SPLIT8_CALLS
    run_split(g, rows)
    assert seen == [rows] and M.SPLIT8_CALLS == before


def test_split8_leaves_unfused_calls(combo, split8, monkeypatch):
    monkeypatch.setattr(M, "MOEFUSE", 0)
    g, seen = split_gather()
    g.grouped = False
    run_split(g, 16)
    assert seen == [16]


def test_split8_toggle_reads_env_and_drops_programs(combo, split8, monkeypatch):
    monkeypatch.delenv("KYOJIN_MOE_SPLIT8", raising=False)
    assert not M.split8_on()                                         # default off until KL PASS
    monkeypatch.setenv("KYOJIN_MOE_SPLIT8", "1")
    assert M.split8_on()
    monkeypatch.setenv("KYOJIN_MOE_SPLIT8", "0")
    assert not M.split8_on()
    dropped = []
    owner = SimpleNamespace(drop_programs=lambda: dropped.append(M.split8_on()))
    M.set_split8(True, owner, owner)
    assert dropped == [True, True]                                   # dropped under the new value
    M.set_split8(None)
    assert not M.split8_on()


def test_drop_programs_forgets_compiled_rounds_and_steps():
    from kyojin_core.backends import mlx_batch_decode as BD
    from kyojin_core.engine import stepper_ops
    R = BD.R_.CompiledRounds(BD.XP)
    dicts = (R._PROGS, R._SEEN, R._VPROGS, R._VSEEN, R._SPEED, R._steps.oom, R._verifies.oom)
    for d in dicts:
        d["k"] = 1
    R._NO_COMPILE.add(1), R._VNO.add(1)
    R.drop_programs()
    assert not any(dicts) and not R._NO_COMPILE and not R._VNO
    st = stepper_ops.Stepper.__new__(stepper_ops.Stepper)
    st.o, st.progs, st._eager_progs, st.ahead = SimpleNamespace(flush_lane=lambda s: None), {"k": 1}, {"k"}, (1,)
    st.ex = SimpleNamespace(_segplan_step=1, _last_step=2)
    st.drop_programs()
    assert st.progs == {} and st._eager_progs == set() and st.ahead == () and vars(st.ex) == {"_last_step": 2}


def test_union_election_keeps_the_chain_at_rows1(combo, monkeypatch):
    """MOEFUSE=1 (every call through the union election): the union never engages at rows 1, the chain is kept there (it was off for the
    whole module before T6)"""
    monkeypatch.setattr(M, "MOEFUSE", 1)
    assert call(gather(), 1) == [("union", "chain_gu_fx"), ("union", "chain_dn")]
    u = gather(union=True, grouped=False)
    assert u.chain_ok(1) and u.chain_ok(2) and u.chain_ok(M.S.UNION_ROWS) and not u.chain_ok(M.S.UNION_ROWS + 1) and gather().chain_ok(4)


def test_routed_fx_at_2_rows_without_union(combo, monkeypatch):
    monkeypatch.setattr(M, "MOEFUSE", 0)
    g = gather(grouped=False)
    assert call(g, 2) == [("outer", "chain_gu_fx"), ("outer", "chain_dn")]     # ungrouped 2 rows, no union: fx still applies


def test_default_flags_unchanged(monkeypatch):
    """stock flags (chain on, no fx / fuse): rows 1 = rot + 3-launch chain, rows 4 = grouped"""
    monkeypatch.setattr(M, "CHAIN", True)
    monkeypatch.setattr(M, "ROUTED_FX", False)
    monkeypatch.setattr(M, "UGROUPED", 0)
    monkeypatch.setattr(M, "MOEFUSE", 0)
    assert call(gather(), 1) == [("outer", "rot_gu"), ("outer", "chain_gu"), ("outer", "chain_dn")]
    assert call(gather(), 4) == [("outer", "grouped")]

