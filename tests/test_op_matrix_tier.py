"""Tier ratchet (tools/op_matrix.py): fallback + missing cells per backend may only go DOWN; every registered callable exists."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_op_matrix_tier_ratchet():
    res = json.loads(subprocess.run([sys.executable, os.path.join(ROOT, "tools", "op_matrix.py"), "--json"],
                                    capture_output=True, text=True, check=True).stdout)
    assert not res["missing"], f"registered implementations not found: {res['missing']}"
    limit = json.load(open(os.path.join(ROOT, "tests", "data", "op_matrix_tier_ratchet.json")))
    for be in set(res["tiers"]) | set(limit):
        for tier in ("fallback", "missing"):
            a = res["tiers"].get(be, {}).get(tier, 0)
            b = limit.get(be, {}).get(tier, 0)
            assert a <= b, f"{be} {tier} cells grew {b} -> {a}"
            assert a >= b, f"{be} {tier} cells shrank {b} -> {a}: lower tests/data/op_matrix_tier_ratchet.json"


def test_op_matrix_single_source_ratchet():
    res = json.loads(subprocess.run([sys.executable, os.path.join(ROOT, "tools", "op_matrix.py"), "--json"],
                                    capture_output=True, text=True, check=True).stdout)
    limit = json.load(open(os.path.join(ROOT, "tests", "data", "op_matrix_single_ratchet.json")))["single"]
    assert res["single"] >= limit, f"single-source cells shrank {limit} -> {res['single']}"
