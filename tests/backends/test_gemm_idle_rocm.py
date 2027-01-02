"""csrc/hgemm.cu dtune: a queued key leaves the queue once it is tuned, whatever the sign of the winning rocBLAS solution."""
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="needs a ROCm device")

# a process of its own: the extension reads the tune file once, and keys it already knows are never queued
CODE = """
import torch
from kyojin_core.ext import load_ext
ext, half = load_ext(), dict(dtype=torch.half, device="cuda")
for n, k, m in ((2048, 512, 2048), (512, 2560, 3840), (640, 2560, 2816), (2560, 2560, 1024)):
    ext.hgemm_recon(torch.randn((m, k), **half), torch.randn((k, n), **half).mul_(0.02), torch.empty((m, n), **half))
print(ext.hgemm_tune_pending_count(), [ext.hgemm_tune_pending(1) for _ in range(4)], ext.hgemm_tune_pending_count())
"""


def test_idle_tuning_empties_the_queue(tmp_path):
    path = tmp_path / "tune.txt"
    env = dict(os.environ, EXL3_DENSE_GEMM_TUNE_FILE=str(path), EXL3_DENSE_GEMM_TUNE_SCREEN_S="1", EXL3_DENSE_GEMM_TUNE="1",
               EXL3_DENSE_GEMM_TUNE_INLINE="0", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    out = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split("\n")[-2] == "4 [1, 1, 1, 1] 0"
    wins = [int(line.split()[-1]) for line in path.read_text().splitlines()]
    assert len(wins) == 4
    if not any(w < 0 for w in wins):
        pytest.skip("no winner with a negative index on this card")
