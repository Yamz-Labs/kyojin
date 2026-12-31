"""Commonality ratchet (tools/common_audit.py): model-named files in the op layers, model branches and machine
branches, and sizes of one model frozen in a gate or a kernel, may only go DOWN. Lower tests/data/generic_debt_ratchet.json when you remove debt; the
target is 0. `python tools/common_audit.py . --sizes` lists the frozen sizes; a real limit says `size-ok: <why>` on its line."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("model_files", "model_branch", "machine_branch", "debt_files", "debt_lines", "frozen_sizes")


def test_audit_ratchet():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "common_audit.py"), ROOT, "--json"],
                         capture_output=True, text=True, check=True).stdout
    rows = json.loads(out)
    tot = {k: sum(v.get(k, 0) for v in rows.values()) for k in KEYS}
    limit = json.load(open(os.path.join(ROOT, "tests", "data", "generic_debt_ratchet.json")))
    grew = {k: (tot[k], limit[k]) for k in KEYS if tot[k] > limit[k]}
    assert not grew, f"generic debt grew (now, allowed): {grew}"
    shrunk = {k: (tot[k], limit[k]) for k in KEYS if tot[k] < limit[k]}
    assert not shrunk, f"debt shrank: lower tests/data/generic_debt_ratchet.json to {tot}"


def test_audit_ratchet_per_area():
    """per area: model_branch / model_files may only go down (tests/data/common_audit_ratchet.json)"""
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "common_audit.py"), ROOT, "--json"],
                         capture_output=True, text=True, check=True).stdout
    rows = json.loads(out)
    limit = json.load(open(os.path.join(ROOT, "tests", "data", "common_audit_ratchet.json")))
    grew = {a: (rows.get(a, {}).get(k, 0), v[k]) for a, v in limit.items() for k in v if rows.get(a, {}).get(k, 0) > v[k]}
    assert not grew, f"model debt grew per area (now, allowed): {grew}"


def test_a_frozen_size_is_found_and_a_real_limit_is_not(tmp_path):
    d = tmp_path / "kyojin_core" / "backends"
    d.mkdir(parents=True)
    (d / "gate.py").write_text(
        "HD = 256\n"
        "def f(c, x, d, top_k):\n"
        "    a = tuple(c.router.shape) == (128, 2304)\n"
        "    b = d in (64, 128)\n"
        "    e = x.shape[-1] != HD\n"
        "    g = c.get('head_dim') == 128\n"
        "    ok = d % 64 == 0 and d <= 512 and x.shape[0] == d and top_k == 1\n"
        "    h = d == 32    # size-ok: quantization block\n")
    (d / "k.hip").write_text("constexpr int HD = 128;\nconstexpr int BN = 32;\n#define HD 256  // size-ok: vendor tile\n")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "common_audit.py"), str(tmp_path), "--sizes"], capture_output=True, text=True, check=True).stdout
    assert sorted(l.rsplit("/", 1)[-1].split(": ")[0] for l in out.splitlines()) == ["gate.py:3", "gate.py:4", "gate.py:5", "gate.py:6", "k.hip:1"]
