import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import v2_scoreboard as sb  # noqa: E402


def rep(sha, tok_dec, tok_pf, machine="Mac", label="DS4.1", engine="core", date="2026-12-05T10:00"):
    return {"machine": machine, "model_label": label, "model": "ds41", "engine": engine, "date": date,
            "identity": {"engine": "kyojin_core", "engine_sha": sha, "engine_backend": "mlx"},
            "bands": {"8K": {"decode": {"tok_s": tok_dec}, "prefill": {"tok_s": tok_pf}, "passkey": {"correct": True}}}}


T = [{"machine": "mac", "model": "ds41", "metric": "decode", "ctx": "8K", "v1": 60, "target": 60, "ceiling": 100},
     {"machine": "mac", "model": "ds41", "metric": "prefill", "ctx": "8K", "v1": 3000, "target": 3000, "ceiling": None},
     {"machine": "mac", "model": "ds41", "metric": "decode", "ctx": "1u", "v1": None, "target": 40, "ceiling": None},
     {"machine": "strix", "model": "glm", "metric": "decode", "ctx": "8K", "v1": 32, "target": 32, "ceiling": None}]
for t in T:
    t["v1_same_harness"] = False


def test_gate_and_counts():
    rows = sb.build(T, [rep("abc12345", 66.0, 2900.0)], [], "abc1")
    st = [r["status"] for r in rows]
    assert st == ["PASS", "FAIL", "PASS*", "NOT MEASURED"]
    assert abs(rows[0]["ratio"] - 1.1) < 1e-9 and round(rows[0]["pct_ceiling"]) == 66
    assert "NOT MEASURED 1" in sb.render(rows)


def test_pass_bar_is_lower_bound_above_v1_and_same_harness_v1_raises_the_ref():
    assert sb.build(T[:1], [rep("abc12345", 61.0, 1)], [], "abc1")[0]["status"] == "PASS"      # 61 > 60 with no spread; stretch bar (1.05x) not met
    r0 = sb.build(T[:1], [rep("abc12345", 61.0, 1)], [], "abc1")[0]
    assert r0["stretch_ok"] is False and abs(r0["v2_lo"] - 61.0) < 1e-9
    assert sb.build(T[:1], [rep("abc12345", 60.0, 1)], [], "abc1")[0]["status"] == "FAIL"      # 60 is not > 60
    v1 = rep("old", 70.0, 1, engine="old")
    r = sb.build(T[:1], [rep("abc12345", 72.0, 1)], [v1], "abc1")[0]
    assert r["v1"] == 70.0 and r["v1_src"] == "same-harness" and r["status"] == "PASS"           # 72 > 70
    r = sb.build(T[:1], [rep("abc12345", 71.0, 1)], [v1], "abc1")[0]
    assert r["status"] == "PASS"
    rs = rep("abc12345", 72.0, 1)
    rs["bands"]["8K"]["decode"]["spread"] = 0.05                                                  # lower bound 68.4 <= V1 70
    r = sb.build(T[:1], [rs], [v1], "abc1")[0]
    assert r["status"] == "FAIL" and abs(r["v2_lo"] - 68.4) < 1e-9 and abs(r["spread"] - 0.05) < 1e-12
    assert "5.0%" in sb.render([r])


def test_carry_forward_accepts_an_older_sha_for_that_machine_only():
    old = rep("0ld00000", 70.0, 1)
    old["_path"] = "mac_old.json"
    other = dict(rep("0ld00000", 70.0, 1, machine="Strix"), _path="x.json")
    rows = sb.build(T[:1], [old], [], "abc1")
    assert rows[0]["status"] == "NOT MEASURED"
    rows = sb.build(T[:1], [old], [], "abc1", carry={"mac": {"mac_old.json"}})
    assert rows[0]["status"] == "PASS" and rows[0]["carried"] and rows[0]["measured_sha"] == "0ld00000" and rows[0]["release_sha"] == "abc1"
    assert "carried, release abc1" in sb.render(rows)
    assert sb.build(T[:1], [other], [], "abc1", carry={"mac": {"x.json"}})[0]["status"] == "NOT MEASURED"      # wrong machine


def test_other_sha_and_dirty_are_not_counted():
    assert sb.build(T[:1], [rep("zzz99999", 99.0, 1)], [], "abc1")[0]["status"] == "NOT MEASURED"
    assert sb.build(T[:1], [rep("abc12345+dirty", 99.0, 1)], [], "abc1")[0]["status"] == "NOT MEASURED"
    assert sb.build(T[:1], [rep("abc12345+dirty", 99.0, 1)], [], "abc1", allow_dirty=True)[0]["status"] == "PASS"


def test_prefill_rand_cell():
    t = [{"machine": "mac", "model": "ds41", "metric": "prefill_rand", "ctx": "8K", "v1": 1000, "target": 1000, "ceiling": None}]
    r = rep("abc12345", 1, 1)
    assert sb.build(t, [r], [], "abc1")[0]["status"] == "NOT MEASURED"
    r["prefill_rand_8K"] = {"tok_s": 1100.0}
    assert sb.build(t, [r], [], "abc1")[0]["status"] == "PASS"
    r["prefill_rand_8K"] = {"tok_s": None, "error": "cache answered"}
    assert sb.build(t, [r], [], "abc1")[0]["status"] == "NOT MEASURED"


def test_no_v1_target_missed_is_measured_not_fail():
    rows = sb.build(T, [rep("abc12345", 66.0, 2900.0)], [], "abc1")
    assert rows[2]["status"] == "PASS*"                                                      # 40 target met
    low = [dict(T[2], target=90)]
    r = sb.build(low, [rep("abc12345", 66.0, 1)], [], "abc1")[0]
    assert r["v1"] is None and r["status"] == "MEASURED" and r["tgt_ok"] is False
    assert "MEASURED (no V1" in sb.render([r]) and "FAIL 0" in sb.render([r])


def test_multi_sha_release_list_marks_older_sha_rows_carried(tmp_path, capsys):
    mac = rep("aaa11111", 66.0, 3100.0)
    strix = rep("bbb22222", 33.0, 700.0, machine="Strix", label="GLM")
    strix["model"] = "glm"
    T2 = [T[0], T[3]]
    rows = sb.build(T2, [mac, strix], [], "bbb2", also=("aaa1",))
    assert [r["status"] for r in rows] == ["PASS", "PASS"]
    assert [r["carried"] for r in rows] == [True, False] and rows[0]["measured_sha"].startswith("aaa1") and rows[0]["release_sha"] == "bbb2"
    assert sb.build(T2, [mac, strix], [], "bbb2")[0]["status"] == "NOT MEASURED"          # without the list, the older SHA is ignored
    import json
    f = tmp_path / "t.json"
    f.write_text(json.dumps(T2))
    for n, r in (("m", mac), ("s", strix)):
        (tmp_path / f"{n}.json").write_text(json.dumps(r))
    assert sb.main(["--sha", "aaa1,bbb2", "--targets", str(f), "--strict", str(tmp_path / "m.json"), str(tmp_path / "s.json")]) == 0
    assert "carried, release bbb2" in capsys.readouterr().out


def test_two_reports_same_sha_full_ladder_wins_and_collision_is_flagged():
    full = rep("abc12345", 50.0, 1900.0, date="2026-12-06T03:52")
    full["bands"]["128K"] = {"decode": {"tok_s": 50.0}}
    full["bands"]["8K"]["users_warm"] = {"users": 4, "agg_decode_tok_s": 84.0}
    short = rep("abc12345", 16.0, 1500.0, date="2026-12-06T03:53")                  # later, one band, degraded server state
    short["bands"]["8K"]["users_warm"] = {"users": 4, "agg_decode_tok_s": 14.6}
    full["_path"], short["_path"] = "full.json", "short.json"
    T3 = [T[0], T[1], {"machine": "mac", "model": "ds41", "metric": "users_decode_4u", "ctx": "8K", "v1": 112, "target": 112}]
    rows = sb.build(T3, [short, full], [], "abc1")
    assert [r["v2"] for r in rows] == [50.0, 1900.0, 84.0]
    assert all(r["collision"] and r["collision"][0][1] != r["v2"] for r in rows)
    assert "COLLISION" in sb.render(rows) and "collision: mac ds41 decode 8K" in sb.render(rows)
    assert sb.build(T3[:1], [full], [], "abc1")[0]["collision"] is None


def test_prefer_path_wins_a_collision_over_more_bands():
    big = rep("abc12345", 40.0, 1000.0)
    big["bands"]["128K"] = {"decode": {"tok_s": 30.0}}
    big["_path"] = "rtx/q27-max/b1/m.json"
    std = rep("abc12345", 70.0, 1600.0)
    std["_path"] = "rtx/q27/b1/m.json"
    assert sb.build(T[:1], [big, std], [], "abc1")[0]["v2"] == 40.0
    r = sb.build(T[:1], [big, std], [], "abc1", prefer=("rtx/q27/",))[0]
    assert r["v2"] == 70.0 and r["collision"] == [("rtx/q27-max/b1/m.json", 40.0)]


def test_single_rep_cell_has_no_spread_not_zero():
    r = sb.build(T[:1], [rep("abc12345", 66.0, 1.0)], [], "abc1")[0]
    assert r["spread"] is None and r["v2_lo"] == 66.0


def _spec_run(tmp_path, srv=None, health=None, draft_n=20, kind="prose"):
    import json
    leg = tmp_path / "mac" / "hy4"
    (leg / "b1").mkdir(parents=True)
    if srv is not None:
        (leg / "srv.log").write_text(srv)
    if health is not None:
        (leg / "health.json").write_text(json.dumps(health))
    r = rep("abc12345", 60.0, 1, label="Hy4")
    r["model"] = "hy4"
    r["bands"] = {"8K": {"decode": {"tok_s": 60.0}, "prefill": {"tok_s": 1.0}}}
    r["spec_cell"] = {kind: {"8K": {"tok_s": 55.0, "spec": {"draft_n": draft_n, "draft_acc": 10, "accept_rate": 0.5, "tau": 1.5}}}}
    p = leg / "b1" / "matrix_bench.json"
    p.write_text(json.dumps(r))
    r["_path"] = str(p)
    return r


ST = [{"machine": "mac", "model": "hy4", "metric": m, "ctx": "8K", "v1": 40, "target": 40, "ceiling": None} for m in ("spec_prose", "spec_decode", "decode")]


def test_spec_row_invalid_when_server_ran_without_drafter(tmp_path):
    ok = _spec_run(tmp_path / "a", srv="decoder GraphSpec, drafter mtp\n", health={"decoder": "mlx-stepper"})
    assert [r["status"] for r in sb.build(ST, [ok], [], "abc1")] == ["PASS", "PASS", "PASS"]
    for srv in ("decoder PlainDecode, drafter None\n", "spec auto-off: no head\n"):
        bad = _spec_run(tmp_path / srv[:6].strip(), srv=srv)
        rows = sb.build(ST, [bad], [], "abc1")
        assert [r["status"] for r in rows] == ["INVALID", "INVALID", "PASS"]            # plain decode rows are not affected
        assert rows[0]["invalid_reason"] and "INVALID:" in sb.render(rows)
        assert "INVALID (spec off / users serialised) 2" in sb.render(rows)
    h = _spec_run(tmp_path / "h", srv="", health={"decoder": "PlainDecode"})
    assert sb.build(ST, [h], [], "abc1")[0]["status"] == "INVALID"


def test_spec_row_invalid_when_nothing_proposed_and_strict_exit(tmp_path):
    import json
    z = _spec_run(tmp_path, draft_n=0)
    rows = sb.build(ST, [z], [], "abc1")
    assert rows[0]["status"] == "INVALID" and "proposed == 0" in rows[0]["invalid_reason"]
    tj = tmp_path / "t.json"
    tj.write_text(json.dumps(ST[:1]))
    assert sb.main(["--targets", str(tj), "--sha", "abc1", "--strict", z["_path"]]) == 1
    assert sb.main(["--targets", str(tj), "--sha", "abc1", z["_path"]]) == 0
    good = _spec_run(tmp_path / "g")
    assert sb.main(["--targets", str(tj), "--sha", "abc1", "--strict", good["_path"]]) == 0
    no_sibling = _spec_run(tmp_path / "n")                                           # no srv.log / health.json: counters decide
    assert sb.build(ST[:1], [no_sibling], [], "abc1")[0]["status"] == "PASS"


def test_spec_cell_without_counters_is_not_invalid(tmp_path):
    r = _spec_run(tmp_path)
    for d in r["spec_cell"]["prose"].values():
        d.pop("spec")
    import json
    open(r["_path"], "w").write(json.dumps({k: v for k, v in r.items() if k != "_path"}))
    assert sb.build(ST[:1], [r], [], "abc1")[0]["status"] == "PASS"


def test_aborted_passkey_marks_spec_and_decode_rows_invalid(tmp_path):
    import json

    def save(r):
        with open(r["_path"], "w") as f:
            json.dump({k: v for k, v in r.items() if k != "_path"}, f)

    srv = "decoder GraphSpec, drafter mtp\n"
    sp = _spec_run(tmp_path / "specpk", srv=srv, health={"decoder": "mlx-stepper"})
    sp["spec_cell"]["prose"]["8K"]["passkey"] = {"api": "chat", "correct": False, "answer": "",
                                                 "completion_tokens": None, "tok_s": None, "status": "ABORTED"}
    save(sp)
    rows = sb.build(ST, [sp], [], "abc1")
    assert [r["status"] for r in rows] == ["INVALID", "INVALID", "PASS"]
    assert rows[0]["invalid_reason"] and "passkey" in rows[0]["invalid_reason"] and "ABORTED" in rows[0]["invalid_reason"]
    assert "INVALID:" in sb.render(rows)

    pk = _spec_run(tmp_path / "bandpk", srv=srv, health={"decoder": "mlx-stepper"})
    pk["bands"]["8K"]["passkey"] = {"api": "chat", "correct": False, "answer": "",
                                    "error": "transport error: [Errno 61] Connection refused", "tok_s": None}
    save(pk)
    rows2 = sb.build(ST, [pk], [], "abc1")
    assert [r["status"] for r in rows2] == ["INVALID", "INVALID", "INVALID"]
    assert all("passkey" in r["invalid_reason"] and "ABORTED" in r["invalid_reason"] for r in rows2)


def test_users_row_invalid_when_slots_below_users(tmp_path):
    def run(sub, slots, ok=4):
        leg = tmp_path / sub / "mac" / "ds41"
        (leg / "b1").mkdir(parents=True)
        (leg / "health.json").write_text(json.dumps({"slots": slots}))
        r = rep("abc12345", 60.0, 1)
        r["bands"]["8K"]["users"] = {"users": 4, "users_ok": ok, "agg_wall_tok_s": 90.0}
        p = leg / "b1" / "matrix_bench.json"
        p.write_text(json.dumps(r))
        r["_path"] = str(p)
        return r
    T4 = [{"machine": "mac", "model": "ds41", "metric": m, "ctx": "8K", "v1": 50, "target": 50, "ceiling": None} for m in ("users_4u",)]
    assert sb.build(T4, [run("a", 4)], [], "abc1")[0]["status"] == "PASS"
    low = sb.build(T4, [run("b", 1)], [], "abc1")[0]
    assert low["status"] == "INVALID" and "slots=1 < 4" in low["invalid_reason"]
    part = sb.build(T4, [run("c", 4, ok=2)], [], "abc1")[0]
    assert part["status"] == "INVALID" and "2/4" in part["invalid_reason"]


def test_valid_report_beats_invalid_even_against_prefer_and_more_bands(tmp_path):
    def run(sub, slots, v, nb):
        leg = tmp_path / sub / "mac" / "ds41"
        (leg / "b1").mkdir(parents=True)
        (leg / "health.json").write_text(json.dumps({"slots": slots}))
        r = rep("abc12345", 60.0, 1)
        r["bands"] = {f"{i + 1}K": dict(r["bands"]["8K"]) for i in range(nb)}
        r["bands"]["8K"] = dict(r["bands"].get("8K") or r["bands"]["1K"])
        r["bands"]["8K"]["users"] = {"users": 4, "users_ok": 4, "agg_wall_tok_s": v}
        p = leg / "b1" / "matrix_bench.json"
        p.write_text(json.dumps(r))
        r["_path"] = str(p)
        return r
    T4 = [{"machine": "mac", "model": "ds41", "metric": "users_4u", "ctx": "8K", "v1": 50, "target": 50, "ceiling": None}]
    bad, good = run("slots1/q27", 1, 20.0, 5), run("slots4/q27-4u", 4, 90.0, 1)
    row = sb.build(T4, [bad, good], [], "abc1", prefer=("slots1/q27/",))[0]
    assert row["status"] == "PASS" and row["v2"] == 90.0 and "slots4" in row["src"]
    assert sb.build(T4, [bad], [], "abc1")[0]["status"] == "INVALID"          # only the invalid one exists: still INVALID, not hidden


def _leg(tmp_path, sub, slots, decode, extra=None, bands=("8K",), label="q27", machine="Mac"):
    leg = tmp_path / sub / "mac" / label
    (leg / "b1").mkdir(parents=True)
    if slots is not None:
        (leg / "health.json").write_text(json.dumps({"slots": slots}))
    r = rep("abc12345", decode["tok_s"], 1, machine=machine, label=label)
    r["bands"] = {b: {"decode": dict(decode), "prefill": {"tok_s": 1}, "passkey": {"correct": True}} for b in bands}
    r.update(extra or {})
    p = leg / "b1" / "matrix_bench.json"
    p.write_text(json.dumps(r))
    r["_path"] = str(p)
    return r


TQ = [{"machine": "mac", "model": "q27", "metric": "decode", "ctx": "8K", "v1": 43, "target": 43, "ceiling": None, "note": "V1 NVFP4 no draft 41-43"}]
SPEC_CELL = {"spec_cell": {"prose": {"8K": {"tok_s": 90, "spec": {"draft_n": 100, "draft_acc": 80}}}}}


def test_plain_v1_decode_is_never_graded_on_a_spec_on_decode(tmp_path):
    assert sb.target_mode(TQ[0]) == "plain" and sb.target_mode({**TQ[0], "model": "glm", "note": ""}) == "served"
    assert sb.target_mode({**TQ[0], "model": "glm", "note": "x (no draft)", "metric": "decode"}) == "plain"
    assert sb.target_mode({**TQ[0], "mode": "served"}) == "served"
    on = _leg(tmp_path, "a", 1, {"tok_s": 70.0, "samples_spec": [None, {"draft_n": 90, "draft_acc": 70}, {"draft_n": 100, "draft_acc": 90}]}, SPEC_CELL)
    row = sb.build(TQ, [on], [], "abc1")[0]
    assert row["status"] == "INVALID" and "ran speculation" in row["invalid_reason"]        # 70 > 43 would have PASSed: spec-on vs a plain V1
    unk = _leg(tmp_path, "b", 1, {"tok_s": 70.0})                                          # no counters anywhere (torch harness): no proof
    assert sb.build(TQ, [unk], [], "abc1")[0]["status"] == "INVALID"


def test_plain_v1_decode_graded_on_plain_arm_or_proven_draft_free(tmp_path):
    arm = _leg(tmp_path, "a", 1, {"tok_s": 70.0, "samples_spec": [{"draft_n": 9, "draft_acc": 5}]}, {"arms": {"spec_off": {"8K": {"tok_s_mean": 44.0}}}})
    row = sb.build(TQ, [arm], [], "abc1")[0]
    assert row["status"] == "PASS" and row["v2"] == 44.0                                    # the plain arm, not the 70 spec-on headline
    off = _leg(tmp_path, "b", 1, {"tok_s": 42.0, "samples_spec": [None, None]}, SPEC_CELL)    # counters exported, no rep drafted
    row = sb.build(TQ, [off], [], "abc1")[0]
    assert row["status"] == "FAIL" and row["v2"] == 42.0 and row["invalid_reason"] is None
    twin = _leg(tmp_path, "c", 1, {"tok_s": 48.0}, {"server_env": {"KYOJIN_SPEC": "0"}})    # a whole plain server (sweep twin)
    assert sb.build(TQ, [twin], [], "abc1")[0]["status"] == "PASS"
    assert sb.build(TQ, [on := _leg(tmp_path, "d", 1, {"tok_s": 70.0, "samples_spec": [{"draft_n": 9}]}), arm], [], "abc1")[0]["v2"] == 44.0   # the valid report wins


def test_multi_slot_leg_does_not_collide_with_one_slot_cells(tmp_path):
    T1 = [{"machine": "mac", "model": "q27", "metric": "decode", "ctx": "8K", "v1": 40, "target": 40, "ceiling": None, "mode": "served"}]
    one = _leg(tmp_path, "q27", 1, {"tok_s": 100.0}, bands=("8K", "32K"))
    four = _leg(tmp_path, "q27-4u", 4, {"tok_s": 61.0})                                     # 4u leg: its 8K decode band is not the 1u number
    row = sb.build(T1, [one, four], [], "abc1")[0]
    assert row["v2"] == 100.0 and not row["collision"] and "q27-4u" not in row["src"]
    row = sb.build(T1, [four, one], [], "abc1")[0]
    assert row["v2"] == 100.0 and not row["collision"]
    assert sb.build(T1, [four], [], "abc1")[0]["v2"] == 61.0                                  # only a multi-slot report exists: still used (ds41 --slots 4), never hidden
    TU = [{"machine": "mac", "model": "q27", "metric": "users_4u", "ctx": "8K", "v1": 50, "target": 50, "ceiling": None}]
    one["bands"]["8K"]["users"] = {"users": 4, "users_ok": 4, "agg_wall_tok_s": 20.0}
    four["bands"]["8K"]["users"] = {"users": 4, "users_ok": 4, "agg_wall_tok_s": 120.0}
    for r in (one, four):
        json.dump(r, open(r["_path"], "w"))
    row = sb.build(TU, [one, four], [], "abc1")[0]
    assert row["v2"] == 120.0 and row["status"] == "PASS"                                     # users_* rows come from the multi-slot leg (1-slot one is INVALID)


def test_users_4u_wall_and_warm_are_distinct_v1_cells():
    """V1 (V1_TARGETS Q27 4 users @8K, OFFICIAL = wall cell: all tokens / first send -> last token, warm prefix, per-user suffix prefill included; the V1 warm
    aggregate was INVALID = bursts): users_4u reads agg_wall_tok_s, users_decode_4u (V1 README 'N sessions aggregate decode') reads agg_decode_tok_s of the overlap window."""
    r = rep("abc12345", 50.0, 1)
    r["bands"]["8K"]["users"] = {"users": 4, "users_ok": 4, "agg_wall_tok_s": 101.0}
    r["bands"]["8K"]["users_warm"] = {"users": 4, "agg_decode_tok_s": 133.0}
    tw = {"machine": "mac", "model": "ds41", "metric": "users_4u", "ctx": "8K"}
    td = {"machine": "mac", "model": "ds41", "metric": "users_decode_4u", "ctx": "8K"}
    assert sb.cell_of(r, tw)[0] == 101.0 and sb.cell_of(r, td)[0] == 133.0
    r["bands"]["8K"]["users_warm"] = {"users": 4, "error": "the user streams did not overlap (the server serialised them: slots?)"}
    assert sb.cell_of(r, td) is None                                                            # an overlap-less warm cell is not a number


def test_plain_twin_server_grades_plain_decode_only(tmp_path):
    """a plain-twin leg (KYOJIN_SPEC=0 server, stamped server_env): its decode grades the plain V1 row; its prefill never outranks the normal leg's"""
    T = [{"machine": "mac", "model": "q27", "metric": "decode", "ctx": "8K", "v1": 40, "target": 40, "ceiling": None},
         {"machine": "mac", "model": "q27", "metric": "prefill", "ctx": "8K", "v1": 1, "target": 1, "ceiling": None}]
    spec = _leg(tmp_path, "q27", 1, {"tok_s": 70.0, "samples_spec": [{"draft_n": 9}]}, SPEC_CELL)
    spec["bands"]["8K"]["prefill"] = {"tok_s": 1900.0}
    twin = _leg(tmp_path, "q27-plain", 1, {"tok_s": 45.0}, {"server_env": {"KYOJIN_SPEC": "0"}})
    twin["bands"]["8K"]["prefill"] = {"tok_s": 1700.0}
    for r in (spec, twin):
        json.dump(r, open(r["_path"], "w"))
    dec, pf = sb.build(T, [spec, twin], [], "abc1")
    assert dec["status"] == "PASS" and dec["v2"] == 45.0 and "q27-plain" in dec["src"]
    assert pf["v2"] == 1900.0 and "q27-plain" not in pf["src"] and not pf["collision"]


def test_same_harness_median_replaces_published_public_and_spec_tau_ceiling(tmp_path):
    """Decision 1: same-harness V1 median replaces historic published ref (even if lower); fallback tagged 'public'.
    Decision 2: bw_round_x_tau ceiling scales by measured tau when present, else prints 1u floor x tau (never >100% fake)."""
    t_pub = [{"machine": "mac", "model": "ds41", "metric": "decode", "ctx": "8K", "v1": 62.0, "target": 62.0, "ceiling": 148.4,
              "ceiling_kind": "bw_1u", "ceiling_src": "Apple M5 Ultra 1200 GB/s"}]
    r_pub = sb.build(t_pub, [rep("abc12345", 60.0, 1)], [], "abc1")[0]
    assert r_pub["v1"] == 62.0 and r_pub["v1_src"] == "public" and r_pub["status"] == "FAIL"
    assert "(public)" in sb.render([r_pub]) and "Vendor ceiling sources:" in sb.render([r_pub])

    # Same-harness V1 median (55.0) replaces higher published max-of-3 (62.0)
    v1_same = rep("old", 55.0, 1, engine="old")
    r_same = sb.build(t_pub, [rep("abc12345", 60.0, 1)], [v1_same], "abc1")[0]
    assert r_same["v1"] == 55.0 and r_same["v1_src"] == "same-harness" and r_same["status"] == "PASS"

    # bw_round_x_tau with measured tau computes round-time BW efficiency; without tau stays None (not >100%)
    t_spec = [{"machine": "mac", "model": "hy4", "metric": "spec_prose", "ctx": "8K", "v1": 50.0, "target": 50.0,
               "ceiling": 100.0, "ceiling_kind": "bw_round_x_tau", "ceiling_src": "Apple M5 Ultra 1200 GB/s"}]
    sp_rep = _spec_run(tmp_path / "tau", srv="decoder GraphSpec, drafter mtp\n", health={"decoder": "mlx-stepper"})
    r_tau = sb.build(t_spec, [sp_rep], [], "abc1")[0]
    assert r_tau["ceiling_tau"] == 1.5 and round(r_tau["pct_ceiling"], 1) == round(100 * 55.0 / 150.0, 1)
    assert "100x1.50" in sb.render([r_tau])

    sp_notau = _spec_run(tmp_path / "notau", srv="decoder GraphSpec, drafter mtp\n", health={"decoder": "mlx-stepper"})
    d_raw = json.load(open(sp_notau["_path"]))
    d_raw["spec_cell"]["prose"]["8K"].pop("spec")
    json.dump(d_raw, open(sp_notau["_path"], "w"))
    sp_notau["spec_cell"]["prose"]["8K"].pop("spec", None)
    r_notau = sb.build(t_spec, [sp_notau], [], "abc1")[0]
    assert r_notau["pct_ceiling"] is None and "100xtau" in sb.render([r_notau])

    # V1 same-harness tau printed alongside V2 tau, and Axis x Machine summary rendered
    v1_sp = _spec_run(tmp_path / "v1tau", srv="decoder GraphSpec, drafter mtp\n", health={"decoder": "mlx-stepper"})
    v1_sp["identity"]["engine_sha"] = "old"
    v1_sp["identity"]["engine"] = "old"
    v1_sp["spec_cell"]["prose"]["8K"]["spec"]["tau"] = 2.10
    json.dump(v1_sp, open(v1_sp["_path"], "w"))
    r_both = sb.build(t_spec, [sp_rep], [v1_sp], "abc1")[0]
    rendered = sb.render([r_both])
    assert r_both["v1_tau"] == 2.10 and "(v1 tau=2.10)" in rendered and "Axis x Machine summary:" in rendered

    # Compressed KV health adjusts long-ctx decode ceiling (no fake >100% against fp16 KV floor)
    t_lctx = [{"machine": "strix", "model": "hy4", "metric": "decode", "ctx": "256K", "v1": 46.5, "target": 46.5,
               "ceiling": 20.3, "ceiling_kind": "bw_1u", "mode": "served"}]
    lc = _leg(tmp_path, "hy4-k4", 1, {"tok_s": 36.0}, bands=("256K",))
    lc["machine"] = "strix"
    lc["model"] = "hy4"
    json.dump(lc, open(lc["_path"], "w"))
    json.dump({"slots": 1, "weights_gb": 4.0, "kv_format": "k4v4"}, open(os.path.join(os.path.dirname(os.path.dirname(lc["_path"])), "health.json"), "w"))
    r_lc = sb.build(t_lctx, [lc], [], "abc1")[0]
    assert r_lc["ceiling"] > 35.0 and r_lc["pct_ceiling"] < 100.0 and "[k4v4]" in sb.render([r_lc])


def test_spec_arm_plain_toggle_after_boot_is_not_invalid(tmp_path):
    """--spec-arm toggles PlainDecode dynamically after the server boots with a drafter: boot with GraphSpec + later PlainDecode is valid, boot with PlainDecode is INVALID."""
    t_spec = [{"machine": "rtx", "model": "q27", "metric": "spec_prose", "ctx": "8K", "v1": 50.0, "target": 50.0,
               "ceiling": 100.0, "ceiling_kind": "bw_round_x_tau"}]
    srv_ok = (
        "graph engine warm-up: GraphSpec 9.5s\n"
        "kyojin core server (qwen, Cuda, decoder GraphSpec, drafter PackMTPDrafter, ctx 32768) on http://127.0.0.1:8878\n"
        "graph engine warm-up: PlainDecode 0.3s\n"
        "graph engine: flags changed, sessions reopened (speculation off)\n"
    )
    sp_ok = _spec_run(tmp_path / "toggle_ok", srv=srv_ok, health={"decoder": "GraphSpec"})
    sp_ok["machine"], sp_ok["model"] = "rtx", "q27"
    r_ok = sb.build(t_spec, [sp_ok], [], "abc1")[0]
    assert r_ok["status"] == "PASS", r_ok

    srv_bad = (
        "graph engine warm-up: PlainDecode 0.3s\n"
        "kyojin core server (qwen, Cuda, decoder PlainDecode, drafter None, ctx 32768) on http://127.0.0.1:8878\n"
    )
    sp_bad = _spec_run(tmp_path / "boot_bad", srv=srv_bad, health={"decoder": "PlainDecode"})
    sp_bad["machine"], sp_bad["model"] = "rtx", "q27"
    r_bad = sb.build(t_spec, [sp_bad], [], "abc1")[0]
    assert r_bad["status"] == "INVALID", r_bad
