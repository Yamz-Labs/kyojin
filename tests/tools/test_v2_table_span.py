"""tools/v2_table.py 4u@8K span rule: when either arm has a bursty user stream or no 4u decode aggregate,
BOTH arms are read on agg_span_tok_s (marked span), never one arm on agg_decode and the other on agg_span. Pure python, no backend."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location("v2_table", os.path.join(ROOT, "tools", "v2_table.py"))
assert _spec is not None and _spec.loader is not None
v2_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2_table)

BURSTS = "decode not measurable: a user's stream arrived in bursts"
SERIAL = "the user streams did not overlap (the server serialised them: slots?)"


def _leg(**uw):
    return {"bands": {"8K": {"users_warm": {"users": 4, "users_ok": 4, **uw}}}}


def _rows(v1_legs, v2_legs):
    v2_table.INVALID_CELLS.clear()
    r1 = v2_table.summarize([(f"v1/{i}/matrix_bench.json", d) for i, d in enumerate(v1_legs)])
    r2 = v2_table.summarize([(f"v2/{i}/matrix_bench.json", d) for i, d in enumerate(v2_legs)])
    v2_table.span_align([r1, r2])
    return r1, r2


def test_bursty_arm_puts_both_arms_on_the_span():
    # mac q27 4u 12-11: V1 user streams bursty (no agg_decode), V2 measurable (agg_decode 117, span 106)
    r1, r2 = _rows([_leg(agg_span_tok_s=v, bursty_users=4, error=BURSTS) for v in (147.5, 113.8, 111.9)],
                   [_leg(agg_span_tok_s=v, agg_decode_tok_s=117.0, bursty_users=0) for v in (106.6, 106.2, 105.1)])
    c = v2_table.U4_COL
    assert r1[c] == 113.8 and r2[c] == 106.2                      # V2 on its span too, not its 117 agg_decode
    assert r1[c + "S"] and r2[c + "S"]
    assert r1[c + "x"] == 0 and r2[c + "x"] == 0
    assert not [x for x in v2_table.INVALID_CELLS if x[0] == c]  # the bursty legs are measured on the span, not listed as unused


def test_serialised_arm_is_read_on_its_span():
    # mac hy4 4u 12-11: V2 streams did not overlap (no agg_decode) -> both arms on the span
    r1, r2 = _rows([_leg(agg_span_tok_s=57.1, bursty_users=4, error=BURSTS)] * 3,
                   [_leg(agg_span_tok_s=49.8, bursty_users=4, error=SERIAL, overlap_s=0.0)] * 3)
    c = v2_table.U4_COL
    assert (r1[c], r2[c]) == (57.1, 49.8) and r2[c + "S"]


def test_both_arms_measurable_keep_agg_decode():
    r1, r2 = _rows([_leg(agg_span_tok_s=80.0, agg_decode_tok_s=85.3, bursty_users=0)] * 3,
                   [_leg(agg_span_tok_s=90.0, agg_decode_tok_s=96.5, bursty_users=0)] * 3)
    c = v2_table.U4_COL
    assert (r1[c], r2[c]) == (85.3, 96.5) and not r1.get(c + "S") and not r2.get(c + "S")


def test_arm_without_span_is_never_mixed_with_the_other_arms_decode():
    # an old-harness arm (no agg_span) next to a bursty arm: no value, not its agg_decode
    r1, r2 = _rows([_leg(agg_span_tok_s=114.0, bursty_users=4, error=BURSTS)] * 3,
                   [_leg(agg_decode_tok_s=117.0)] * 3)
    c = v2_table.U4_COL
    assert r1[c] == 114.0 and r2[c] is None


def test_other_errors_are_not_rescued_by_the_span():
    r1, r2 = _rows([_leg(agg_span_tok_s=114.0, error="no usable user stream")] * 3,
                   [_leg(agg_span_tok_s=106.0, bursty_users=4, error=BURSTS)] * 3)
    c = v2_table.U4_COL
    assert r1[c] is None and r1[c + "x"] == 3 and r2[c] == 106.0
