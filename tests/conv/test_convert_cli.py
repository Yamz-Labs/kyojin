"""tools/conv/convert.py: detect / presets / plan / resume flags (pure python) and an end-to-end CPU conversion of a tiny random dense model with the timing report.
The end-to-end test needs mlx, mlx-lm and the kyojin_mlx converter package (KYOJIN_MLX_ROOT=DIR containing kyojin_mlx/); it is skipped otherwise. CPU only, < 1 GB, a few minutes."""
import importlib.util, json, os, subprocess, sys
import pytest

TOOLS = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "conv")
spec = importlib.util.spec_from_file_location("convert_cli", os.path.join(TOOLS, "convert.py"))
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)


def write_cfg(d, cfg):
    os.makedirs(d, exist_ok=True)
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
    return str(d)


def test_detect_families(tmp_path):
    qd = C.detect(write_cfg(tmp_path / "a", {"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "num_hidden_layers": 4, "hidden_size": 256, "vocab_size": 10}}))
    assert qd["adapter"] == "qwen3_5" and not qd["moe"] and qd["layers"] == 4
    qm = C.detect(write_cfg(tmp_path / "b", {"model_type": "qwen3_5_moe", "text_config": {"num_hidden_layers": 2, "hidden_size": 256, "num_experts": 8, "moe_intermediate_size": 128}}))
    assert qm["adapter"] == "qwen3_5" and qm["moe"] and qm["experts"] == 8 and qm["dims_ok"]
    er = C.detect(write_cfg(tmp_path / "c", {"model_type": "ernie5_5_moe", "num_hidden_layers": 3, "hidden_size": 128, "n_routed_experts": 4}))
    assert er["adapter"] == "ernie5_5_moe" and er["moe"]
    assert C.detect(write_cfg(tmp_path / "d", {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 100}))["adapter"] is None


def cli(*a):
    return subprocess.run([sys.executable, os.path.join(TOOLS, "convert.py"), *a], capture_output=True, text=True)


def test_dry_run_args(tmp_path):
    src = write_cfg(tmp_path / "m", {"model_type": "qwen3_5_moe", "text_config": {"num_hidden_layers": 2, "hidden_size": 256, "num_experts": 8, "vocab_size": 64}})
    plan = tmp_path / "p.json"; plan.write_text("{}"); (tmp_path / "p.strategy.json").write_text("{}"); (tmp_path / "p.expert_bits.json").write_text("{}")
    r = cli("convert", src, str(tmp_path / "o"), "--cal", "c.safetensors", "--preset", "high", "--bits", "expert=2.5,head=8", "--plan", str(plan), "--routed", "--split", "h1",
            "--reuse", "OLD", "--dry-run", "--", "--bs", "4")
    assert r.returncode == 0, r.stderr
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("conv_generic ")][0]
    for tok in ("--k-attn 5.0", "--k-expert 2.5", "--head-bits 8", "--strategy " + str(tmp_path / "p.strategy.json"), "--expert-bits " + str(tmp_path / "p.expert_bits.json"),
                "--expert-mode routed", "--split-host h1", "--reuse-experts-from OLD", "--fp-prefix", "--bs 4"):
        assert tok in line, tok
    assert "--resume" not in line
    (tmp_path / "o" / "ckpt").mkdir(parents=True); (tmp_path / "o" / "ckpt" / "last.json").write_text("{}")             # interrupted run: resume by default, --fresh to restart
    assert "--resume" in cli("convert", src, str(tmp_path / "o"), "--cal", "c", "--dry-run").stdout
    assert "--resume" not in cli("convert", src, str(tmp_path / "o"), "--cal", "c", "--fresh", "--dry-run").stdout


def test_unsupported_model_is_refused(tmp_path):
    src = write_cfg(tmp_path / "l", {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 128})
    r = cli("convert", src, str(tmp_path / "o"), "--cal", "c", "--dry-run")
    assert r.returncode != 0 and "no converter adapter" in r.stderr


def test_report_groups(tmp_path):
    st = {"load": 1.0, "capture": 5.0, "capture.hessian": 2.0, "finalize": 1.0, "regular": 3.0, "ldlq": 4.0, "pack": 0.5, "ldlq.pack": 0.5, "io": 0.25, "advance": 1.0}
    (tmp_path / "timing_blocks.jsonl").write_text(json.dumps({"block": 0, "wall": 20.0, "stage": st}) + "\n" + json.dumps({"block": 0, "wall": 19.0, "stage": st}) + "\n")
    rep = C.report(str(tmp_path), quiet=True)
    b = rep["blocks"][0]
    assert len(rep["blocks"]) == 1 and b["wall"] == 19.0
    assert (b["load"], b["capture"], b["hessian"], b["search"], b["pack"], b["io"], b["other"]) == (1.0, 3.0, 3.0, 6.5, 1.0, 0.25, 1.0)


def test_end_to_end_tiny_dense_cpu(tmp_path):
    root = os.environ.get("KYOJIN_MLX_ROOT")
    pytest.importorskip("mlx_lm.models.qwen3_5")
    if not root or not os.path.isdir(os.path.join(root, "kyojin_mlx")):
        pytest.skip("KYOJIN_MLX_ROOT (dir with kyojin_mlx/) not set")
    src, cal, out = tmp_path / "src", tmp_path / "cal.safetensors", tmp_path / "out"
    mk = subprocess.run([sys.executable, os.path.join(TOOLS, "make_tiny.py"), str(src), "--experts", "0", "--layers", "1", "--hidden", "128", "--vocab", "128",
                         "--cal", str(cal), "--rows", "2", "--cols", "128"], capture_output=True, text=True)
    assert mk.returncode == 0, mk.stderr[-2000:]
    r = cli("convert", str(src), str(out), "--cal", str(cal), "--cpu", "--bits", "attn=2,mlp=2,head=2", "--dtype", "float32", "--mlx-root", root)
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert (out / "model.safetensors").exists() and (out / "conv_done.json").exists()
    rep = json.load(open(out / "timing_report.json"))
    assert [b["block"] for b in rep["blocks"]] == [0]
    b = rep["blocks"][0]
    assert b["search"] > 0 and b["capture"] > 0 and b["load"] > 0 and b["io"] > 0 and b["pack"] > 0 and b["hessian"] > 0
    assert rep["run_total_s"] >= b["wall"] and rep["outside_blocks"]["head_s"] > 0
