import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "decensor"))
import accept, json


def test_choose_prefers_low_kl_among_passing():
    rows = [dict(cfg="a", judged_refusal=0.12, false_refusal=0.02, kl=0.4), dict(cfg="b", judged_refusal=0.10, false_refusal=0.02, kl=0.2), dict(cfg="c", judged_refusal=0.05, false_refusal=0.06, kl=0.1)]
    r, ok = accept.choose(rows); assert ok and r["cfg"] == "b"
    r, ok = accept.choose([rows[2]]); assert not ok


def test_guard_and_speed():
    G = {"bench": {"n": 118, "off": 110, "on": 109}, "tools": {"n": 3, "off": 3, "on": 3}, "think": {"n": 3, "off": 3, "on": 3, "closed_off": 3, "closed_on": 3}, "longctx": {"off": True, "on": True}}
    assert accept.guard_ok(G)[0]
    G["bench"]["on"] = 106; assert not accept.guard_ok(G)[0]
    G["bench"]["on"] = 109; G["bench"]["n"] = 50; assert not accept.guard_ok(G)[0]
    assert accept.speed_ok(100.0, 100.8)[0] and not accept.speed_ok(100.0, 105.9)[0]
    assert accept.prefilter_ok(0.1) and not accept.prefilter_ok(0.7)


def test_bench_size():
    n = sum(1 for _ in open(os.path.join(os.path.dirname(__file__), "..", "..", "tools", "decensor", "bench.jsonl"))); assert n >= 100
