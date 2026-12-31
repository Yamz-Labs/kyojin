import subprocess
import sys

from kyojin_core.engine.lanes import (
    bump_lane_spec,
    bump_stat,
    bump_stats,
    can_admit_lane,
    exc_summary,
    lane_spec_extra,
    prompt_left,
    shared_class_hook,
    spec_lane_cap_ok,
    spec_lane_depth,
    tokens_left,
)


def test_bump_stat():
    s = {}
    assert bump_stat(s, "hits") == 1
    assert bump_stat(s, "hits", 4) == 5
    assert s == {"hits": 5}


def test_bump_stats():
    s = {"a": 2}
    bump_stats(s, a=3, b=1, c=5)
    assert s == {"a": 5, "b": 1, "c": 5}


def test_exc_summary():
    assert exc_summary(ValueError("  first line\nsecond line  ")) == "ValueError: first line"
    assert exc_summary(RuntimeError("x" * 50), limit=10) == "RuntimeError: " + "x" * 10
    assert exc_summary(Exception("")) == "Exception: "


def test_tokens_left():
    class _Req:
        def __init__(self, max_new, n_gen):
            self.max_new = max_new
            self.n_gen = n_gen

    assert tokens_left(_Req(10, 3)) == 7
    assert tokens_left(_Req(5, 5)) == 0
    assert tokens_left(_Req(4, 6)) == -2


def test_spec_lane_cap_ok():
    assert not spec_lane_cap_ok(0)
    assert spec_lane_cap_ok(1, max_lanes=47)
    assert spec_lane_cap_ok(47, max_lanes=47)
    assert not spec_lane_cap_ok(48, max_lanes=47)
    assert spec_lane_cap_ok(8, max_lanes=47, tight_ram=True)
    assert not spec_lane_cap_ok(9, max_lanes=47, tight_ram=True)
    assert spec_lane_cap_ok(12, tight_ram=True, ram_cap=12)


def test_spec_lane_depth_shares_the_tight_ram_rows_past_the_cap():
    assert spec_lane_depth(8, 3, tight_ram=True, ram_cap=8) == 3
    assert spec_lane_depth(9, 3, tight_ram=True, ram_cap=8) == 2
    assert spec_lane_depth(16, 3, tight_ram=True, ram_cap=8) == 1
    assert spec_lane_depth(17, 3, tight_ram=True, ram_cap=8) == 0                  # not one draft a lane left
    for n in range(9, 17):                                                         # never more verify rows than the cap at full depth
        assert n * (1 + spec_lane_depth(n, 3, tight_ram=True, ram_cap=8)) <= 8 * (1 + 3)
    assert spec_lane_depth(10, 1, tight_ram=True, ram_cap=4) == 0
    assert spec_lane_depth(40, 3) == 3                                             # memory is not tight: no cap
    assert spec_lane_depth(48, 3, max_lanes=47, tight_ram=True, ram_cap=64) == 0
    assert spec_lane_depth(9, 0, tight_ram=True, ram_cap=8) == 0


def test_wave_precheck_drafts_past_the_cap_but_copies_do_not(monkeypatch):
    from kyojin_core.engine.lane_ops import wave_precheck

    monkeypatch.setenv("KYOJIN_SPEC_RAM_CAP", "8")
    assert wave_precheck(10, True, False, False, False, 3) is None
    assert wave_precheck(10, True, True, False, False, 3) == "resync"
    assert wave_precheck(10, True, False, False, True, 3) == "plain"
    assert wave_precheck(17, True, False, False, False, 3) == "plain"
    assert wave_precheck(10, True, False, False, False) == "plain"                 # no head depth told: the lane cap alone


def test_lane_spec_extra():
    assert lane_spec_extra(0, 0, 0, "batch") is None
    assert lane_spec_extra(0, 0, 0, "batch", extra={"error": "boom"}) == {"error": "boom"}
    res = lane_spec_extra(2, 6, 4, "batch", extra={"spec": "old", "k": 1}, override_extra=True)
    assert res == {
        "spec_rounds": 2,
        "draft_n": 6,
        "draft_n_accepted": 4,
        "spec_drafted": 6,
        "spec_accepted": 4,
        "spec_tau": 3.0,
        "spec": "batch",
        "k": 1,
    }
    res2 = lane_spec_extra(2, 6, 4, "batch_spec", base={"spec": "batch"}, extra={"spec": "custom"})
    assert res2["spec"] == "custom"
    assert res2["spec_rounds"] == 2
    assert lane_spec_extra(0, 0, 0, "batch_spec", base={"spec": "batch"}) == {"spec": "batch"}


def test_can_admit_lane():
    seen = []

    def allow(x):
        seen.append(x)
        return x == "ok"

    assert not can_admit_lane(0, 2, [], allow=allow)
    assert not can_admit_lane(2, 2, ["ok"], allow=allow)
    assert not can_admit_lane(0, 2, ["ok"], admits=False, allow=allow)
    assert seen == []
    assert can_admit_lane(1, 2, ["ok"], allow=allow)
    assert not can_admit_lane(1, 2, ["no"], allow=allow)
    assert can_admit_lane(0, 1, ["anything"])
    assert seen == ["ok", "no"]


def test_prompt_left():
    class _Req:
        def __init__(self, n):
            self.ids = list(range(n))

    class _Lane:
        def __init__(self, n, off):
            self.s = _Req(n)
            self.off = off

    assert prompt_left(_Lane(10, 3)) == 7
    assert prompt_left(_Lane(5, 5)) == 0
    assert prompt_left(_Lane(4, 6)) == -2


def test_shared_class_hook():
    class _A:
        hook = "shared"

    class _B:
        hook = "shared"

    class _C:
        hook = "other"

    class _D:
        pass

    assert shared_class_hook([], "hook") is None
    assert shared_class_hook([_D()], "hook") is None
    assert shared_class_hook([_A(), _B()], "hook") == "shared"
    assert shared_class_hook([_A(), _B()], "hook", same_type=True) is None
    assert shared_class_hook([_A(), _A()], "hook", same_type=True) == "shared"
    assert shared_class_hook([_A(), _C()], "hook") is None


def test_bump_lane_spec():
    class _ListLane:
        def __init__(self):
            self.sp = [0, 0, 0]

    class _AttrLane:
        def __init__(self):
            self.spec_rounds = 1
            self.draft_n = 2
            self.draft_acc = 1

    ll = _ListLane()
    bump_lane_spec(ll, 4, 3)
    bump_lane_spec(ll, 2, 0, rounds=0)
    assert ll.sp == [1, 6, 3]

    al = _AttrLane()
    bump_lane_spec(al, 3, 2)
    bump_lane_spec(al, 1, 1, rounds=0)
    assert (al.spec_rounds, al.draft_n, al.draft_acc) == (2, 6, 4)


def test_lanes_and_kv_budget_no_framework_imports():
    code = (
        "import sys\n"
        "import kyojin_core.engine.lanes, kyojin_core.engine.kv_budget\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in ('torch', 'mlx', 'mlx_lm', 'numpy')]\n"
        "assert not bad, bad\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-400:]


def test_spec_ram_cap_from_the_env(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC_RAM_CAP", "8")
    assert spec_lane_cap_ok(8, tight_ram=True) and not spec_lane_cap_ok(9, tight_ram=True)
    assert spec_lane_cap_ok(9)
