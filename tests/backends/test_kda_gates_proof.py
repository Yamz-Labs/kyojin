# SPDX-License-Identifier: MIT
"""KDA decay gates single-source core (portable_kda_gates_core): the torch-op fallback of ext.portable_glue.kda_gates equals the formula (always);
the Metal entry equals it on mlx (opt-in KOPS_RUN_METAL=1 under gpulock mac). CUDA / ROCm proof vs the old Triton kernel: tools/kda_gates_proof.py."""
import os

import numpy as np
import pytest


def _ref(f, dt, al, lb, H, D):
    T = f.shape[0]
    x = np.exp(al.astype(np.float32)).reshape(1, H, 1) * (f.astype(np.float32) + dt.astype(np.float32).reshape(1, -1)).reshape(T, H, D)
    return (lb / (1.0 + np.exp(-x))).astype(np.float32)


def test_torch_fallback_matches_formula():
    torch = pytest.importorskip("torch")
    from kyojin_core.ext import portable_glue as PG

    rng = np.random.default_rng(0)
    H, D, T = 4, 32, 9
    f = (rng.standard_normal((T, H * D)) * 3).astype(np.float16)
    dt = rng.standard_normal(H * D).astype(np.float32)
    al = rng.standard_normal(H).astype(np.float32)
    g = PG.kda_gates(torch.from_numpy(f), torch.from_numpy(dt), torch.from_numpy(al), -5.0, H, D).numpy()
    assert g.shape == (T, H, D) and np.abs(g - _ref(f, dt, al, -5.0, H, D)).max() < 1e-5


@pytest.mark.skipif(os.environ.get("KOPS_RUN_METAL") != "1", reason="opt-in live Metal (KOPS_RUN_METAL=1 under gpulock mac)")
def test_metal_entry_matches_formula():
    import mlx.core as mx

    from kyojin_core.ext.mlx import gpu_port_glue as gp

    rng = np.random.default_rng(1)
    for H, D, dtp in ((4, 32, np.float16), (8, 128, np.float32)):
        for T in (1, 9, 300):
            f = (rng.standard_normal((T, H * D)) * 3).astype(dtp)
            dt = rng.standard_normal(H * D).astype(np.float32)
            al = rng.standard_normal(H).astype(np.float32)
            g = np.array(gp.kda_gates(mx.array(f), mx.array(dt), mx.array(al), -5.0, H, D))
            assert g.shape == (T, H, D) and np.abs(g - _ref(f, dt, al, -5.0, H, D)).max() < 2e-6
