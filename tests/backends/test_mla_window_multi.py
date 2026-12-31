"""mla_window_decode with T verify rows (one launch) == one call per row: bit-equal, fp16 / bf16, with / without sinks, windows clamped at the start.
Runs the Triton kernels in the interpreter on CPU tensors, in a subprocess (TRITON_INTERPRET must be set before triton is imported)."""
import os
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("triton")

CODE = textwrap.dedent('''
    import torch
    from kyojin_core.backends import kpool_triton as K
    torch.manual_seed(0)
    H, DA, DR, W, CAP = 16, 128, 64, 96, 400
    bad = []
    for dt in (torch.float16, torch.bfloat16):
        k = torch.randn(CAP, DA + DR).to(dt)
        q = torch.randn(4, H, DA + DR).to(dt)
        sinks = torch.randn(H)
        for pos in ([200, 201, 202, 203], [3, 4, 5, 6], [95, 96, 97, 98]):
            pos = torch.tensor(pos)
            for sk in (None, sinks):
                m = K.mla_window_decode(q, k, pos, W, 0.1, sk, DA)
                s = torch.cat([K.mla_window_decode(q[t:t + 1], k, pos[t:t + 1], W, 0.1, sk, DA) for t in range(4)])
                if not torch.equal(m, s):
                    bad.append((str(dt), pos.tolist(), sk is not None))
    print("BAD", bad)
''')


def test_window_multi_equals_rows():
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="-1")
    r = subprocess.run([sys.executable, "-c", CODE], env=env, capture_output=True, text=True, timeout=600, cwd=os.path.join(os.path.dirname(__file__), "..", ".."))
    assert r.returncode == 0, r.stderr[-800:]
    assert "BAD []" in r.stdout, r.stdout[-400:]
