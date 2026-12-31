"""CPU toy tests of the conversion bit planner (tools/conv): units, interpolation, planner, sweep driver, plan check."""
import json, math, os, subprocess, sys, types
import unit_sizes as US, sens_model as SM, plan_bits as PB, sens_sweep as SS, check_plan as CP

TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "conv")
NL = 12


def truth(l, b, g=1.0, lam=1.0, a=1e-4): return a * (l + 1) ** g * math.exp(-lam * (b - 3))


def toy_units(per_bit=1e9):
    return {f"L{l}.exp": {"layer": l, "cls": "exp", "per_bit": per_bit, "const": 0.0} for l in range(NL)}


def toy_groups(units, noise=0.0):
    G = []
    for lo, b in [(0, 2), (2, 3), (4, 2), (6, 3), (8, 2), (10, 3), (2, 2), (8, 3)]:
        us = [f"L{lo}.exp", f"L{lo + 1}.exp"]
        G.append({"id": f"g{lo}b{b}", "units": us, "bits": {u: b for u in us}, "kl": sum(truth(units[u]["layer"], b) for u in us) * (1 + noise), "top1": 0.99})
    return G


def test_classify_and_sizes():
    assert US.classify("model.layers.7.block_sparse_moe.experts.12.w1.weight") == (7, "exp")
    assert US.classify("model.layers.7.block_sparse_moe.shared_experts.w1.weight") == (7, "shared")
    assert US.classify("model.layers.7.self_attn.o_proj.weight") == (7, "attn")
    assert US.classify("model.layers.0.mlp.gate_proj.weight") == (0, "dense")
    assert US.classify("model.layers.7.block_sparse_moe.gate.weight") == (None, None)       # router: not quantised
    assert US.classify("model.layers.7.input_layernorm.weight") == (None, None)
    assert US.classify("lm_head.weight") == (None, "head")
    u = US.build_units({"model.layers.3.self_attn.o_proj.weight": [64, 32], "model.layers.3.self_attn.q.weight": [16, 16]})["L3.attn"]
    assert u["params"] == 64 * 32 + 256 and abs(US.unit_bytes(u, 4) - (u["params"] / 2 + (96 + 32) * 2)) < 1e-6
    assert US.strategy_key("L5.exp") == "L5.exp" and US.strategy_key("L5.shared") == "L5.mlp" and US.strategy_key("L0.dense") == "L0.mlp" and US.strategy_key("head") is None


def test_interpolation_recovers_truth():
    units = toy_units(); G = toy_groups(units)
    table, F = SM.fill(G, units, {"exp": [2, 3, 4]}, ridge=0.01)
    assert abs(F["g"] - 1.0) < 0.1 and abs(F["lam"] - 1.0) < 0.1
    for l in range(NL):
        for b in (2, 3, 4):
            e = table[f"L{l}.exp"][str(b)]
            assert abs(e["kl"] / truth(l, b) - 1) < 0.25, (l, b, e)
            assert (e["src"] == "measured") == (e["unc"] == 1.0)
    # a unit of a measured group at its measured width is measured; a never-measured one is flagged interp with unc > 1
    assert table["L0.exp"]["2"]["src"] == "measured" and table["L6.exp"]["2"]["src"] == "interp" and table["L6.exp"]["2"]["unc"] > 1.0
    # pair split follows the model: the sum of the two units equals the measurement
    assert abs(table["L0.exp"]["2"]["kl"] + table["L1.exp"]["2"]["kl"] - G[0]["kl"]) < 1e-12


def test_full_pack_calibration():
    units = toy_units(); G = toy_groups(units, noise=0.0)[:3]
    base = {u: 3 for u in units}; t0, _ = SM.fill(G, units, {"exp": [2, 3]}, ridge=0.01)
    M = sum(e["kl"] for u in units for b, e in t0[u].items() if b == "3" and (e["src"] == "measured" or e.get("local"))); I = sum(t0[u]["3"]["kl"] for u in units) - M
    total = M + 0.5 * I                                                                              # the real unmeasured part is half of the model's: kappa must find it
    G.append({"id": "FULL", "full": True, "units": list(units), "bits": base, "kl": total, "top1": 0.9})
    table, F = SM.fill(G, units, {"exp": [2, 3]}, ridge=0.01)
    assert abs(sum(table[u]["3"]["kl"] for u in units) - total) < 1e-9 and 0 < F["kappa"] < 1


def sens_of(units, G, bits=(2, 3, 4)):
    table, F = SM.fill(G, units, {"exp": list(bits)}, ridge=0.01)
    for u, row in table.items():
        for b, e in row.items(): e["bytes"] = US.unit_bytes(units[u], int(b))
    return {"sens": table, "fixed_gb": 5.0, "baseline": {"kl": 0.05}}


def args(**kw):
    d = dict(bits=None, pessimism=0.0, baseline=None, baseline_kl=0.05, fixed_gb=None, budget_gb=0, base_strategy=None, merge_gap=0)
    d.update(kw); return types.SimpleNamespace(**d)


def run_plan(sj, budget, base, **kw):
    open("/dev/null", "w")
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(base, f); f.close()
    try: return PB.plan(sj, args(budget_gb=budget, baseline=f.name, **kw))
    finally: os.unlink(f.name)


def test_planner_budget_and_direction():
    units = toy_units(); sj = sens_of(units, toy_groups(units))
    base = {u: 3 for u in units}                          # 12 layers x 3 bit x 1 GB = 36 GB + 5 fixed = 41
    p = run_plan(sj, 41.0, base, bits="2,3,4")
    assert p["total_gb"] <= 41.0 + 1e-9
    assert p["expected_kl"] <= 0.05 + 1e-12                # never worse than the baseline at the same budget
    # equal size: bits move from shallow (insensitive) to deep (sensitive) layers
    b = [p["bits"][f"L{l}.exp"] for l in range(NL)]
    assert b == sorted(b) and b[0] == 2 and b[-1] == 4 and p["expected_kl"] < 0.05
    p2 = run_plan(sj, 44.0, base, bits="2,3,4")           # +3 GB: spent on the deepest layers first
    assert p2["total_gb"] <= 44.0 + 1e-9 and p2["bits"]["L11.exp"] == 4 and p2["expected_kl"] < p["expected_kl"]
    assert p2["gap_vs_exact"] is not None and p2["gap_vs_exact"] < 1e-3 * 0.05 + 1e-6      # greedy + swaps within the DP optimum


def test_planner_exact_small():
    units = toy_units(); sj = sens_of(units, toy_groups(units))
    for budget in (30.0, 35.5, 38.2, 41.0, 47.9):
        p = run_plan(sj, budget, {u: 3 for u in units}, bits="2,3,4")
        assert p["total_gb"] <= budget + 1e-9 and p["gap_vs_exact"] <= 2e-4, (budget, p["gap_vs_exact"])


def test_strategy_and_commands():
    units = toy_units(); sj = sens_of(units, toy_groups(units))
    p = run_plan(sj, 41.0, {u: 3 for u in units}, bits="2,3")
    assert all(p["strategy"][f"L{l}.exp"] == p["bits"][f"L{l}.exp"] for l in range(NL))
    assert PB.ranges([1, 2, 3, 7, 9, 10]) == [[1, 3], [7, 7], [9, 10]] and PB.ranges([1, 3, 4], gap=1) == [[1, 4]]
    a = types.SimpleNamespace(merge_gap=0, conv="conv_generic.py", src="M", work="W", cal="C", strategy_path="s.json", old_pack="OLD", conv_extra="--k-attn 5")
    c = PB.conv_cmds([5, 6, 9], a)
    assert "--start 5 --end 7" in c[0] and "--start 9 --end 10" in c[1] and "--reuse-pack OLD" in c[0] and "--fp-prefix" in c[0] and "--k-attn 5" in c[0]


def test_sweep_jobs_and_collect(tmp_path):
    units = toy_units(); uj = tmp_path / "units.json"; json.dump({"units": units, "patterns": US.CLASS_PATTERNS}, open(uj, "w"))
    jobs = SS.make_jobs(units, [2, 3], 2, ["exp"], "PACK_B{bits}")
    assert len(jobs) == 2 * (NL // 2) and {j["ckpt"] for j in jobs} == {"PACK_B2", "PACK_B3"}
    first = [j["layers"] for j in jobs[:4]]; assert first[0] == "0-1" and "8-9" in first            # depth-spread order: any prefix of the sweep covers the range
    jf = tmp_path / "jobs.json"; json.dump({"jobs": jobs}, open(jf, "w"))
    res = tmp_path / "RESULTS.jsonl"
    with open(res, "w") as f:
        for j in jobs:
            if j["layers"] in ("0-1", "6-7", "10-11"): f.write(json.dumps({"id": j["id"], "kl_mean": sum(truth(units[u]["layer"], j["bits"][u]) for u in j["units"]), "top1": 0.99}) + "\n")
    out = tmp_path / "sens.json"
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "sens_sweep.py"), "collect", str(jf), "--results", str(res), "--units", str(uj), "-o", str(out), "--baseline-kl", "0.05"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    s = json.load(open(out))
    assert s["n_measured_groups"] == 6 and s["sens"]["L0.exp"]["2"]["src"] == "measured" and s["sens"]["L3.exp"]["2"]["src"] == "interp"
    assert s["sens"]["L3.exp"]["2"]["bytes"] == 2e9
    r = subprocess.run([sys.executable, os.path.join(TOOLS, "sens_sweep.py"), "run", str(jf), "--results", str(res)], capture_output=True, text=True)
    assert len(r.stdout.strip().splitlines()) == len(jobs) - 6, r.stderr                                    # finished jobs are not re-emitted
    jb = SS.spec_jobs(units, "exp:3-4:2,exp:7:3", "P{bits}"); assert [j["layers"] for j in jb] == ["3-4", "7"] and jb[1]["bits"] == {"L7.exp": 3}


def test_check_plan():
    plan = {"expected_kl": 0.05, "expected_kl_band": [0.04, 0.06], "baseline_kl": 0.097}
    assert CP.check(plan, {"id": "x", "kl_mean": 0.052, "top1": 0.95})["verdict"] == "PASS"
    assert CP.check(plan, {"id": "x", "kl_mean": 0.058, "top1": 0.95}, tol=1.0)["verdict"] == "PASS(in band)"
    assert CP.check(plan, {"id": "x", "kl_mean": 0.07, "top1": 0.95})["verdict"] == "WARN"
    assert CP.check(plan, {"id": "x", "kl_mean": 0.12, "top1": 0.95})["verdict"] == "BAD"


# ---------------------------------------------------------------- per-expert allocation
NE = 16


def toy_mass(tmp_path, skew=True, layers=range(NL)):
    d = tmp_path / "mass"; d.mkdir()
    for l in layers:
        c = [int(1000 * (0.5 ** (e / 2.0))) + 1 if skew else 100 for e in range(NE)]          # a few hot experts, a long cold tail
        json.dump({"layer": l, "tokens": 10000, "count": c, "gate_sum": [x * 0.1 for x in c]}, open(d / f"L{l}.json", "w"))
    return str(d)


def pe_args(mass, **kw):
    return args(mass_kind="gate", mass_floor=0.0, equal_size=True, **kw)


def test_load_mass_shares(tmp_path):
    sh = PB.load_mass(toy_mass(tmp_path), "gate", 0.0)
    assert len(sh) == NL and all(abs(sum(v) - 1) < 1e-12 for v in sh.values()) and sh[0][0] > sh[0][-1]
    sh2 = PB.load_mass(str(tmp_path / "mass"), "gate", 0.25)
    assert abs(sum(sh2[0]) - 1) < 1e-12 and min(sh2[0]) >= 0.25 / NE - 1e-12
    for kind in ("count", "gate2"): assert abs(sum(PB.load_mass(str(tmp_path / "mass"), kind, 0.1)[3]) - 1) < 1e-12


def test_expand_uniform_bits_give_back_layer_table(tmp_path):
    units = toy_units(); sj = sens_of(units, toy_groups(units)); opts = PB.options(sj["sens"]); sh = PB.load_mass(toy_mass(tmp_path), "gate", 0.1)
    eo = PB.expand(opts, sh)
    assert len(eo) == NL * NE and all("#" in u for u in eo)
    for b in (2, 3, 4):
        kl = sum(t[2] for u, o in eo.items() if u.startswith("L5.exp#") for t in o if t[0] == b)
        by = sum(t[1] for u, o in eo.items() if u.startswith("L5.exp#") for t in o if t[0] == b)
        ref = [t for t in opts["L5.exp"] if t[0] == b][0]
        assert abs(kl - ref[2]) < 1e-12 and abs(by - ref[1]) < 1e-3


def test_per_expert_beats_per_layer_same_bytes_and_hot_get_more_bits(tmp_path):
    units = toy_units(); sj = sens_of(units, toy_groups(units)); base = {u: 3 for u in units}
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump(base, f); f.close()
    try: c = PB.compare_plans(sj, pe_args(None, bits="2,3,4", budget_gb=5.0 + NL * 3.0, baseline=f.name, base_strategy=None), PB.load_mass(toy_mass(tmp_path), "gate", 0.0))
    finally: os.unlink(f.name)
    assert abs(c["per_expert"]["total_gb"] - c["per_layer"]["total_gb"]) < 1e-6                         # same bytes
    assert c["per_expert"]["kl_sum"] < c["per_layer"]["kl_sum"] * 0.9                                   # skewed routing: clearly lower predicted KL
    # hottest experts (low ids in the toy) get >= bits than the coldest, in the mixed layer
    eb = c["expert_bits"][str(NL - 1)]; mode = c["strategy"][f"L{NL - 1}.exp"]
    ks = [eb.get(str(e), mode) for e in range(NE)]
    assert ks[0] >= ks[-1] and ks[0] > ks[-1] and sum(ks) > 0 and max(ks) <= 4 and min(ks) >= 2
    assert abs(sum(r["gb"] for r in c["layers"].values()) + 5.0 - c["per_expert"]["total_gb"]) < 1e-6                 # layer rows add up to the plan total (fixed 5 GB)


def test_uniform_routing_gives_no_gain(tmp_path):
    units = toy_units(); sj = sens_of(units, toy_groups(units))
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump({u: 3 for u in units}, f); f.close()
    try: c = PB.compare_plans(sj, pe_args(None, bits="2,3,4", budget_gb=5.0 + NL * 3.0, baseline=f.name, base_strategy=None), PB.load_mass(toy_mass(tmp_path, skew=False), "gate", 0.0))
    finally: os.unlink(f.name)
    assert c["per_expert"]["kl_sum"] <= c["per_layer"]["kl_sum"] + 1e-12                                # never worse (superset of the layer plans)
    assert c["per_expert"]["kl_sum"] > c["per_layer"]["kl_sum"] * 0.97                                  # flat mass: nothing to gain beyond the fill


def test_expert_bits_json_precedence_and_converter_check(tmp_path):
    view = {"L0.exp": {"ks": [3, 3, 2, 4, 3, 3], "bytes": 0, "kl": 0, "unc": 1, "src": "measured"}, "L1.exp": {"ks": [2] * 6, "bytes": 0, "kl": 0, "unc": 1, "src": "measured"},
            "L2.attn": {"ks": None, "bytes": 0, "kl": 0, "unc": 1, "src": "measured"}}
    eb, strat = PB.expert_bits_json(view)
    assert strat == {"L0.exp": 3, "L1.exp": 2} and eb == {"0": {"2": 2, "3": 4}}                         # uniform layer: strategy only; mixed: exceptions off the mode
    for lay, m in eb.items():                                                                           # the checks of conv_generic.load_expert_bits
        assert lay == "*" or lay.isdigit() and all(1 <= int(k) <= 8 for k in m.values())


def test_slice_same_bytes_and_commands(tmp_path):
    units = toy_units(); sj = sens_of(units, toy_groups(units))
    import tempfile
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False); json.dump({u: 3 for u in units}, f); f.close()
    a = args(bits="2,3,4", budget_gb=0, baseline=f.name); _, opts, base, _ = PB.prep(sj, a); os.unlink(f.name)
    sh = PB.load_mass(toy_mass(tmp_path), "gate", 0.0)
    top = PB.rank_slices(opts, base, sh)
    assert len(top) == NL - 1 and top[0]["predicted_gain"] >= top[-1]["predicted_gain"]
    r = PB.slice_variants(opts, base, sh, 4, 5)
    assert r["B"]["bytes_equal_A"] and abs(r["B"]["gb"] - r["A"]["gb"]) < 1e-9 and r["B"]["kl"] < r["A"]["kl"]
    ks = [sum(k * n for k, n in h.items()) for h in r["B"]["hist"].values()]
    assert sum(ks) == round(sum(r["A"]["bits"].values()) * NE)                                          # sum of K = same number of expert-bits as the per-layer variant
    a.slice_out = str(tmp_path); a.old_pack = "/old"; a.py = "py"; a.src = "S"; a.conv = "c.py"; a.cal = "cal"; a.conv_launch = a.eval_launch = "H"; a.env = "E=1"
    a.keep_regex = r"\.experts\."; a.eval_stream = "ev.py"; a.eval_data = "D"; a.eval_cache = "C"; a.eval_domains = "R"
    jobs = PB.slice_commands(r, a); ids = [j["id"] for j in jobs]
    assert any(i.endswith("B_perexpert_build") for i in ids) and any(i.endswith("_B") for i in ids)
    assert any("--expert-bits" in j["cmd"] and "--start 4 --end 6" in j["cmd"] for j in jobs) and any("--pin-route" in j["cmd"] and "--swap '4-5:" in j["cmd"] for j in jobs)
    md = PB.slice_md(r, jobs, top[:3]); assert "Decision rule" in md
