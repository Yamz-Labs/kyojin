"""Op matrix ratchet (tools/op_matrix.py): every registered implementation exists, and the number of (op class, backend, regime) groups with more than
one implementation may only go DOWN. Lower tests/data/op_matrix_ratchet.json when you merge two implementations into one."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_op_matrix_ratchet():
    out = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "op_matrix.py"), "--json"], capture_output=True, text=True, check=True).stdout
    res = json.loads(out)
    assert not res["missing"], f"registered implementations not found: {res['missing']}"
    limit = json.load(open(os.path.join(ROOT, "tests", "data", "op_matrix_ratchet.json")))
    now = {}
    for k, n in res["by_class"].items():
        be, cls = k.split(":")
        now.setdefault(be, {})[cls] = n
    for be in set(now) | set(limit):
        for cls in set(now.get(be, {})) | set(limit.get(be, {})):
            a, b = now.get(be, {}).get(cls, 0), limit.get(be, {}).get(cls, 0)
            assert a <= b, f"{be}:{cls} duplicate groups grew {b} -> {a}"
            assert a >= b, f"{be}:{cls} shrank {b} -> {a}: lower tests/data/op_matrix_ratchet.json"
