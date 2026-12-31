"""--reuse-experts-from is layout-agnostic: the unit (which linears, pack names, expert count, shared experts) comes from the converter's adapter, never from the model name.
Second family = tiny Qwen3.5-MoE (shared expert, gate/up/down, per-expert source layout), converted from scratch vs reusing pack A (byte identity),
in the routed mode and the batched ('all') mode; plus header-only / fake-pack tests of ReusePack and reuse_report on Mixtral, Qwen and ERNIE naming.
Run: ERNIE_REF_DIR=... python -m pytest tests/test_conv_reuse_general.py --noconftest -q  (tiny Metal run, < 1 GB)"""
import importlib, json, os, struct, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx.core", reason="Metal-only converter tests")
pytest.importorskip("kyojin_mlx", reason="Metal-only converter tests")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools")); sys.path.insert(0, str(ROOT / "tools" / "conv"))


def raw(p):
    b = open(p, "rb").read(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n]); d = b[8 + n:]
    return {k: (v["dtype"], v["shape"], d[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in h.items() if k != "__metadata__"}


def write_header_pack(d, ks):
    """safetensors with only trellis tensors of shape [1, 1, 16 K] (uint16 zeros): enough for header-only readers."""
    d.mkdir(parents=True, exist_ok=True)
    hdr, off = {}, 0
    for k, K in ks.items():
        n = 16 * K * 2; hdr[k] = {"dtype": "I16", "shape": [1, 1, 16 * K], "data_offsets": [off, off + n]}; off += n
    h = json.dumps(hdr).encode()
    (d / "model.safetensors").write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)


LAYOUTS = {   # (prefix, expert key template) of three MoE families
    "ernie": ("model.layers.{L}.mlp.experts.{E}.{leaf}", ("up_proj", "gate_proj", "down_proj")),
    "qwen": ("model.language_model.layers.{L}.mlp.experts.{E}.{leaf}", ("gate_proj", "up_proj", "down_proj")),
    "mixtral": ("model.layers.{L}.block_sparse_moe.experts.{E}.{leaf}", ("w1", "w3", "w2")),
}


@pytest.mark.parametrize("fam", list(LAYOUTS))
def test_report_any_layout(tmp_path, fam, capsys, monkeypatch):
    rr = importlib.import_module("reuse_report")
    tpl, leaves = LAYOUTS[fam]
    ks = {tpl.format(L=L, E=E, leaf=lf) + ".trellis": 3 for L in (1, 2) for E in range(4) for lf in leaves}
    ks[tpl.format(L=1, E=0, leaf="x").replace("experts.0.x", "shared_experts.up") + ".trellis"] = 3        # shared expert: never counted
    write_header_pack(tmp_path / "old", ks)
    plan = tmp_path / "plan.json"; plan.write_text('{"1":{"0":4,"2":3},"2":{"1":2}}')
    monkeypatch.setattr(sys, "argv", ["rr", str(plan), str(tmp_path / "old"), "--k-expert", "3"])
    rr.main()
    out = capsys.readouterr().out
    # layer 1: e0 -> 4 changes, e1 split_bits(3,2)=3 same, e2 3 same, e3 same ; layer 2: e1 -> 2 changes
    assert "total 8 experts: reused 6" in out and "requantised 2" in out


def test_report_custom_pattern(tmp_path, monkeypatch, capsys):
    rr = importlib.import_module("reuse_report")
    write_header_pack(tmp_path / "old", {f"net.blk{L}.moe.e{E}.w.trellis": 3 for L in (0, 1) for E in range(2)})
    plan = tmp_path / "p.json"; plan.write_text('{"0":{"1":4}}')
    monkeypatch.setattr(sys, "argv", ["rr", str(plan), str(tmp_path / "old"), "--expert-pattern", r"^(net\.blk(\d+)\.moe\.e(\d+)\..+?)\.trellis$"])
    rr.main()
    assert "total 4 experts: reused 3" in capsys.readouterr().out


@pytest.mark.parametrize("fam", list(LAYOUTS))
def test_reusepack_any_layout(tmp_path, fam):
    """ReusePack over a fake pack of each layout: a unit of 2 or 3 leaves is taken when every leaf has the target K and a row, else None."""
    mx = pytest.importorskip("mlx.core")
    cg = importlib.import_module("conv_generic")
    tpl, leaves = LAYOUTS[fam]
    lp = tpl.split("experts")[0].format(L=2)
    t, rows = {}, []
    for E in range(3):
        for lf in leaves:
            nm = tpl.format(L=2, E=E, leaf=lf)[len(lp):]
            K = 4 if (E == 1 and lf == leaves[-1]) else 3
            t[lp + nm + ".trellis"] = mx.zeros((1, 1, 16 * K), dtype=mx.int16)
            t[lp + nm + ".suh"] = mx.ones((4,)); t[lp + nm + ".svh"] = mx.ones((4,)) * 2
            rows.append({"layer": 2, "name": nm, "K": K, "proxy": 0.1, "g": 1.0})
    (tmp_path).mkdir(exist_ok=True)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), t)
    json.dump(rows, open(tmp_path / "conv_report.json", "w"))
    rp = cg.ReusePack(str(tmp_path))
    names = lambda E: [tpl.format(L=2, E=E, leaf=lf)[len(lp):] for lf in leaves]            # noqa: E731
    got = rp.take(2, lp, names(0), {n: 3 for n in names(0)})
    assert got is not None and len(got[1]) == len(leaves) and set(k.rsplit(".", 1)[1] for k in got[0]) == set(cg.UNIT_TENSORS)
    assert rp.take(2, lp, names(1), {n: 3 for n in names(1)}) is None                      # one leaf has K4
    assert rp.take(2, lp, names(0), {n: 4 for n in names(0)}) is None                      # target changed
    assert rp.take(2, lp, names(9), {n: 3 for n in names(9)}) is None                      # unknown expert
    assert rp.stat == {"reused": 1, "requant": 2, "missing": 1}


@pytest.mark.parametrize("mode", ["routed", "all"])
def test_qwen_moe_reuse_equals_full_requant(tmp_path, monkeypatch, capfd, mode):
    """Second family (Qwen3.5-MoE: shared expert, 8 routed experts, gate/up/down): reuse == from scratch, byte for byte."""
    mk = pytest.importorskip("make_tiny_moe"); gen = importlib.import_module("conv_generic")
    src, cal = tmp_path / "src", tmp_path / "cal.safetensors"
    monkeypatch.setattr(sys, "argv", ["mk", str(src), "--layout", "perexpert", "--layers", "3", "--cal", str(cal), "--rows", "16", "--cols", "128"])
    mk.main()
    eb = tmp_path / "eb.json"; eb.write_text('{"1":{"0":2,"3":4},"2":{"5":2}}')
    base = ["--cal", str(cal), "--rows", "16", "--cols", "128", "--k-attn", "4", "--k-mlp", "4", "--k-expert", "3", "--head-bits", "6", "--fp-prefix", "--expert-mode", mode,
            "--dtype", "float32", "--min-expert-tokens", "4", "--bs", "8", "--hessian-weight", "gate", "--keep-ckpt", "--layer-resume", "--expert-batch", "4"]

    def run(out, *extra):
        monkeypatch.setattr(sys, "argv", ["conv", str(src), str(out), *base, *extra])
        gen.main()
        return raw(out / "model.safetensors")
    A = run(tmp_path / "A")
    C = run(tmp_path / "C", "--expert-bits", str(eb))
    B = run(tmp_path / "B", "--expert-bits", str(eb), "--reuse-experts-from", str(tmp_path / "A"))
    assert B == C and json.load(open(tmp_path / "B/conv_report.json")) == json.load(open(tmp_path / "C/conv_report.json"))
    changed = {k.rsplit(".", 1)[0] for k in B if k.endswith(".trellis") and ".experts." in k and B[k] != A[k]}
    assert len(changed) == 9                                                           # (1,0) (1,3) (2,5) x gate up down; the others equal A (determinism)
    assert all(B[k] == A[k] for k in B if ".experts." in k and k.rsplit(".", 1)[0] not in changed)
    log = capfd.readouterr()
    reused = [int(l.split("reused expert units ")[1].split()[0]) for l in (log.out + log.err).splitlines() if "reused expert units" in l][-3:]   # the B run, blocks 0 1 2
    if mode == "routed":
        assert reused == [16, 12, 14]                                                  # 2 units per expert (gate+up, down): 8, 6, 7 experts keep their K
    else:
        assert reused[0] == 16 and 0 < reused[1] < 16 and 0 < reused[2] < 16           # batched units: whole batches that keep K (the rest is quantised as from scratch)
