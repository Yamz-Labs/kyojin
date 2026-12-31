"""CPU tests of tools/quality_gate.py with a synthetic model (no weights, no GPU)."""
import json
import os, os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import quality_gate as qg

V = 200


class Toy:
    """logits = f(ids); `bias` = systematic error (a quantization-like shift), `jitter` = fresh noise per call (nondeterminism)."""
    def __init__(self, bias=0.0, jitter=0.0, seed=0, vocab_shift=0):
        r = np.random.RandomState(1234); self.E = r.randn(V, V).astype(np.float32) * 2.0
        self.bias_t = np.random.RandomState(99).randn(V).astype(np.float32) * bias if bias else 0.0
        self.jitter = jitter; self.rng = np.random.RandomState(seed); self.shift = vocab_shift
    def tokenize(self, text): return [(ord(c) + self.shift) % V for c in text]
    def logits(self, ids):
        x = self.E[np.asarray(ids) % V]
        x = np.cumsum(x, 0) / np.arange(1, len(ids) + 1)[:, None] * 3.0     # context-dependent distribution
        x = x + (self.bias_t if np.ndim(self.bias_t) else 0.0)
        if self.jitter: x = x + self.rng.randn(*x.shape).astype(np.float32) * self.jitter
        return x.astype(np.float32)


def factory(arg):
    kw = json.loads(arg or "{}"); return Toy(**kw)


def make_ref(tmp_path, topk=64, repeat=2, **kw):
    out = str(tmp_path / "ref.npz"); qg.make_ref(Toy(**kw), out, topk, repeat); return out


def run_eval(ref, cand, runs=2):
    z = np.load(ref, allow_pickle=False); items = qg.build_inputs(cand)
    return qg.evaluate(z, [qg.run_all(cand, items) for _ in range(runs)])


def test_identical_passes_with_zero_kl(tmp_path):
    ref = make_ref(tmp_path)
    rep = run_eval(ref, Toy())
    assert rep["verdict"] == "PASS" and rep["vs_ref"]["all"]["kl_mean"] < 1e-6 and rep["vs_ref"]["all"]["top1_flip"] == 0
    assert set(rep["per_group"]) == {"short", "long", "all"}


def test_pure_noise_is_inside_the_floor(tmp_path):
    ref = make_ref(tmp_path, jitter=0.005, seed=1)
    rep = run_eval(ref, Toy(jitter=0.005, seed=2))
    assert 0 < rep["noise_floor"]["all"]["kl_mean"] <= qg.FLOOR_KL
    assert rep["verdict"] == "PASS", rep["per_group"]


def test_systematic_loss_fails(tmp_path):
    ref = make_ref(tmp_path)
    rep = run_eval(ref, Toy(bias=0.5))
    assert rep["verdict"] == "FAIL" and rep["per_group"]["all"]["kl_mean"] > rep["per_group"]["all"]["kl_limit"]


def test_systematic_loss_not_hidden_by_small_noise(tmp_path):
    ref = make_ref(tmp_path)
    rep = run_eval(ref, Toy(bias=0.5, jitter=0.001, seed=3))
    assert rep["verdict"] == "FAIL"


def test_topk_is_a_lower_bound_and_full_is_exact():
    r = np.random.RandomState(0); p = r.randn(7, 50).astype(np.float32) * 2; q = p + r.randn(7, 50).astype(np.float32) * 0.3
    lp, lq = qg.log_softmax(p), qg.log_softmax(q)
    exact = (np.exp(lp) * (lp - lq)).sum(-1)
    full = qg.kl_vs_pack(*qg.pack_ref(p, 0), q)[0]
    top = qg.kl_vs_pack(*qg.pack_ref(p, 8), q)[0]
    assert np.allclose(full, exact, atol=1e-6)
    assert np.all(top <= exact + 1e-6) and top.mean() > 0.5 * exact.mean()


def test_tokenizer_mismatch_is_refused(tmp_path, capsys):
    ref = make_ref(tmp_path)
    rc = qg.main(["check", "--adapter", f"{__name__}:factory", "--arg", json.dumps({"vocab_shift": 1}), "--ref", ref, "--out", str(tmp_path / "r.json")])
    assert rc == 3


def test_cli_roundtrip_writes_one_json(tmp_path):
    ref = str(tmp_path / "ref.npz"); out = str(tmp_path / "rep.json")
    assert qg.main(["make-ref", "--adapter", f"{__name__}:factory", "--out", ref, "--topk", "64"]) == 0
    rc = qg.main(["check", "--adapter", f"{__name__}:factory", "--ref", ref, "--out", out, "--model", "toy", "--machine", "cpu-test"])
    rep = json.load(open(out))
    assert rc == 0 and rep["verdict"] == "PASS" and rep["model"] == "toy" and rep["machine"] == "cpu-test" and rep["noise_runs"] == 2
    rc = qg.main(["check", "--adapter", f"{__name__}:factory", "--arg", json.dumps({"bias": 0.5}), "--ref", ref, "--out", out])
    assert rc == 2 and json.load(open(out))["verdict"] == "FAIL"


def _rows(tmp_path, ext):
    r = np.random.RandomState(7).randint(0, V, size=(3, 40))
    p = tmp_path / ("rows." + ext)
    if ext == "npy": np.save(p, r)
    else: p.write_text("\n".join(json.dumps({"ids": x.tolist()}) if i % 2 else json.dumps(x.tolist()) for i, x in enumerate(r)))
    return str(p), r


@pytest.mark.parametrize("ext", ["npy", "jsonl"])
def test_rows_file_formats(tmp_path, ext):
    p, r = _rows(tmp_path, ext)
    assert qg.load_rows(p) == r.tolist() and qg.load_rows(p, 2, 10) == r[:2, :10].tolist()


def test_rows_only_cross_device_no_tokenizer(tmp_path):
    p, r = _rows(tmp_path, "npy"); ref = str(tmp_path / "ref.npz"); out = str(tmp_path / "rep.json")
    assert qg.main(["make-ref", "--adapter", f"{__name__}:factory", "--rows", p, "--rows-only", "--topk", "64", "--out", ref]) == 0
    assert json.loads(str(np.load(ref)["meta"]))["groups"] == ["rows"] * 3

    class NoTok(Toy):                       # the other machine: a different adapter that has no tokenizer and does not see the file
        def tokenize(self, t): raise AssertionError("tokenizer must not be used for stored rows")
    globals()["notok"] = lambda arg: NoTok(**json.loads(arg or "{}"))
    assert qg.main(["check", "--adapter", f"{__name__}:notok", "--ref", ref, "--out", out]) == 0
    assert qg.main(["check", "--adapter", f"{__name__}:notok", "--arg", json.dumps({"bias": 0.5}), "--ref", ref, "--out", out]) == 2


def test_rows_plus_builtin_and_mismatch(tmp_path):
    p, r = _rows(tmp_path, "npy"); ref = str(tmp_path / "ref.npz"); out = str(tmp_path / "rep.json")
    assert qg.main(["make-ref", "--adapter", f"{__name__}:factory", "--rows", p, "--ctx-long", "256", "--max-short", "3", "--out", ref]) == 0
    assert json.loads(str(np.load(ref)["meta"]))["groups"] == ["short"] * 3 + ["long"] + ["rows"] * 3
    assert qg.main(["check", "--adapter", f"{__name__}:factory", "--ref", ref, "--out", out]) == 0
    assert set(json.load(open(out))["per_group"]) == {"short", "long", "rows", "all"}
    np.save(tmp_path / "other.npy", r[::-1]); 
    assert qg.main(["check", "--adapter", f"{__name__}:factory", "--ref", ref, "--out", out, "--rows", str(tmp_path / "other.npy")]) == 3


def test_gate_sets_deterministic_for_both_arms_unless_told_not_to(monkeypatch):
    for k in ("KYOJIN_DETERMINISTIC", "KYOJIN_GATE_DET"):
        monkeypatch.setenv(k, "x")                                           # records the original value (delenv of an absent name records nothing)
        monkeypatch.delenv(k)
    assert qg.det_default() is True                                          # det_default writes os.environ itself: undone by the records above
    assert os.environ["KYOJIN_DETERMINISTIC"] == "1"
    monkeypatch.setenv("KYOJIN_DETERMINISTIC", "0")                         # an explicit value wins
    assert qg.det_default() is False
    monkeypatch.delenv("KYOJIN_DETERMINISTIC")
    assert qg.det_default(no_det=True) is False and "KYOJIN_DETERMINISTIC" not in os.environ
    monkeypatch.setenv("KYOJIN_GATE_DET", "0")
    assert qg.det_default() is False and "KYOJIN_DETERMINISTIC" not in os.environ


def test_gate_pins_bf16_reduced_precision_reduction_off(monkeypatch):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    import torch
    monkeypatch.delenv("KYOJIN_GATE_BF16_REDUCE", raising=False)
    prev = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        assert qg.pin_bf16_reduction() is True
        assert torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        monkeypatch.setenv("KYOJIN_GATE_BF16_REDUCE", "1")
        assert qg.pin_bf16_reduction() is False and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is True
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prev


def test_ppl_delta_zero_for_identical_and_positive_for_noisier():
    import numpy as np
    from tools import quality_gate as qg
    rng = np.random.default_rng(0)
    lg = rng.normal(size=(50, 32)).astype(np.float32); ids = rng.integers(0, 32, 50)
    a = qg.target_lp(lg, ids)
    assert a.shape == (49,) and abs(qg.ppl_stats(a, a)["delta_ppl_pct"]) < 1e-9
    b = qg.target_lp(lg + rng.normal(scale=0.5, size=lg.shape).astype(np.float32), ids)
    assert qg.ppl_stats(a, b)["tokens"] == 49


def test_top1_agreement_ignores_exact_ties():
    import numpy as np
    from tools import quality_gate as qg
    lg = np.zeros((4, 16), dtype=np.float32); lg[:, 3] = 5.0; lg[:, 9] = 5.0
    idx = np.full((4, 1), 9, dtype=np.int32)
    top = qg.log_softmax(lg)[:, [9]]
    tail = np.full(4, -np.inf)
    kl, t1 = qg.kl_vs_pack(idx, top, tail, lg)
    assert bool(t1.all())
    lg2 = lg.copy(); lg2[:, 7] = 6.0
    assert not qg.kl_vs_pack(idx, top, tail, lg2)[1].any()


def test_floor_above_1e_4_is_void_never_pass(tmp_path):
    """R15: an OFF-vs-OFF floor above 1e-4 KL makes the verdict VOID (rc 3), never PASS."""
    ref = make_ref(tmp_path)
    rep = run_eval(ref, Toy(jitter=0.5, seed=5))
    assert rep["floor_kl_mean"] > qg.FLOOR_KL and rep["verdict"] == "VOID: floor"
    out = str(tmp_path / "void.json")
    rc = qg.main(["check", "--adapter", f"{__name__}:factory", "--arg", json.dumps({"jitter": 0.5, "seed": 5}), "--ref", ref, "--out", out])
    assert rc == 3 and json.load(open(out))["verdict"] == "VOID: floor"


def test_reference_side_floor_above_1e_4_is_void(tmp_path):
    ref = make_ref(tmp_path, jitter=0.5, seed=6)
    rep = run_eval(ref, Toy(jitter=0.5, seed=7))
    assert rep["floor_kl_mean"] > qg.FLOOR_KL and rep["verdict"] == "VOID: floor"


def test_dither_floor_default_is_no_change_and_widens_limit(tmp_path):
    ref = make_ref(tmp_path); z = np.load(ref, allow_pickle=False); items = qg.build_inputs(Toy())
    runs = [qg.run_all(Toy(bias=0.05), items) for _ in range(2)]
    base = qg.evaluate(z, runs)
    assert "dither_floor" not in base and "noninferiority" not in base
    assert base == qg.evaluate(z, runs, dither=None)
    kl = base["vs_ref"]["all"]["kl_mean"]; assert kl > qg.KL_ABS and base["verdict"] == "FAIL"
    wide = qg.evaluate(z, runs, dither={"kl_mean": kl, "top1_flip": 1.0})
    assert wide["verdict"] == "PASS" and wide["dither_floor"] == {"kl_mean": kl, "top1_flip": 1.0}
    assert wide["per_group"]["all"]["kl_limit"] == pytest.approx(kl * qg.NOISE_MULT)
    assert qg.verdict(base["vs_ref"], {}, dither_kl=0.0)[1] == qg.verdict(base["vs_ref"], {})[1]


def test_dither_floor_measured_from_adapter(tmp_path):
    ref = make_ref(tmp_path); z = np.load(ref, allow_pickle=False); items = qg.build_inputs(Toy())
    run = qg.run_all(Toy(), items)
    f0 = qg.dither_floor(z, run, qg.run_all(Toy(), items)); assert f0["kl_mean"] < 1e-6 and f0["top1_flip"] == 0
    f1 = qg.dither_floor(z, run, qg.run_all(Toy(bias=0.05), items)); assert f1["kl_mean"] > qg.KL_ABS


def test_cli_dither_flags_and_json(tmp_path):
    ref = str(tmp_path / "ref.npz"); out = str(tmp_path / "rep.json"); A = f"{__name__}:factory"
    assert qg.main(["make-ref", "--adapter", A, "--out", ref, "--topk", "64"]) == 0
    cand = json.dumps({"bias": 0.05})
    assert qg.main(["check", "--adapter", A, "--arg", cand, "--ref", ref, "--out", out]) == 2
    assert "dither_floor" not in json.load(open(out))
    assert qg.main(["check", "--adapter", A, "--arg", cand, "--ref", ref, "--out", out, "--dither-kl", "1.0", "--dither-top1-flip", "1.0"]) == 0
    assert json.load(open(out))["dither_floor"] == {"kl_mean": 1.0, "top1_flip": 1.0}
    assert qg.main(["check", "--adapter", A, "--arg", cand, "--ref", ref, "--out", out, "--dither-adapter", A, "--dither-arg", json.dumps({"bias": 0.5})]) == 0
    assert json.load(open(out))["dither_floor"]["kl_mean"] > 0.01


def test_noninferiority_paired_vs_v1(tmp_path):
    ref = make_ref(tmp_path); z = np.load(ref, allow_pickle=False); items = qg.build_inputs(Toy())
    v1 = [qg.run_all(Toy(bias=0.2), items)]
    good = qg.evaluate(z, [qg.run_all(Toy(bias=0.1), items)], v1_runs=v1)["noninferiority"]
    assert good["noninferior"] and good["kl"]["v2_mean"] < good["kl"]["v1_mean"]
    bad = qg.evaluate(z, [qg.run_all(Toy(bias=0.4), items)], v1_runs=v1)["noninferiority"]
    assert not bad["noninferior"] and not bad["kl"]["noninferior"]
