# SPDX-License-Identifier: MIT
"""The served routes are right on both sides of every size where the code changes its route: tools/right_lengths.py, short form, on the cards.

One case per reference file (`right_lengths.py ref PACK NAME.pt --layers N`, made once on the CPU, it names its pack) in $KYOJIN_RIGHT_LENGTHS, default
~/.cache/kyojin/right_lengths. None there, or no GPU: skipped. The CPU tests below hold the tool itself."""
import glob
import importlib.util
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOL = os.path.join(ROOT, "tools", "right_lengths.py")
REFS = sorted(glob.glob(os.path.join(os.path.expanduser(os.environ.get("KYOJIN_RIGHT_LENGTHS") or "~/.cache/kyojin/right_lengths"), "*.pt")))


def _tool():
    s = importlib.util.spec_from_file_location("right_lengths", TOOL)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_lengths_hold_both_sides_of_every_limit():
    R = _tool()
    shapes = [(24, 3072), (3072, 12288)]
    ns = set(R.lengths(shapes))
    at = {r for v in R.limits().values() for r in v} | set(R.scaled_rows(shapes)) | {8, 16, 64, 512, 2048, 4096, 8192}
    assert all({r, r + 1} <= ns for r in at if 1 <= r < R.TOP)
    assert set(R.fast(sorted(ns))) <= ns and len(R.fast(sorted(ns))) >= 8


def test_a_value_that_is_not_finite_is_over_any_bound():
    R = _tool()
    r = torch.arange(1.0, 9.0)
    assert R.err(r, r) == 0.0 and abs(R.err(r * 1.01, r) - 0.01) < 1e-6
    assert R.err(torch.full((8,), float("nan")), r) == float("inf")


def test_a_cut_config_keeps_one_entry_a_layer():
    c = _tool()._cut_config({"text_config": {"num_hidden_layers": 6, "layer_types": list("abcdef"), "vocab_size": 6}, "x.block_count": 6, "x.kv": [1, 2]}, 2)
    assert c == {"text_config": {"num_hidden_layers": 2, "layer_types": ["a", "b"], "vocab_size": 6}, "x.block_count": 2, "x.kv": [1, 2]}


@pytest.mark.own_process_card
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("ref", REFS or [None], ids=lambda r: os.path.basename(r)[:-3] if r else "none")
def test_served_logits_at_every_length(ref):
    if ref is None:
        pytest.skip("no reference file (tools/right_lengths.py ref)")
    r = subprocess.run([sys.executable, TOOL, "check", ref, "--fast"], capture_output=True, text=True, timeout=90, env={**os.environ, "PYTHONPATH": ROOT})
    if r.returncode == 77:
        pytest.skip(r.stdout.strip().splitlines()[-1])
    assert r.returncode == 0, (r.stdout + r.stderr[-1500:])[-3000:]
