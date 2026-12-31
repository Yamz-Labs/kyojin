"""Every 'dt' pick of a shipped route seed has the dense GEMM solution it was measured with in the shipped dtune seed.

The route's 'dt' arm runs the ext's NN GEMM (csrc/hgemm.cu dtune), whose rocBLAS solution is screened per (n, k, 256-row class); on ROCm a
key missing from the tune cache is screened INSIDE the call (tens of seconds on a request). The route seed is measured with tuned solutions,
so a 'dt' pick is only true on a fresh machine if every row class its bucket can serve is in backends/tunable/dense_gemm_tune_seed.txt."""
import glob
import json
import os
import re

import pytest
pytest.importorskip("torch")
from kyojin_core.backends import foreign_quant_kernels as fq
from kyojin_core.ext import dense_tune
from kyojin_core.tune.core import SEED_DIR

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HGEMM = os.path.join(ROOT, "kyojin_core", "ext", "csrc", "hgemm.cu")


def _rocm_min_m() -> int:
    src = open(HGEMM).read()
    rocm = src[src.index("#if defined(USE_ROCM)"):src.index("#endif // USE_ROCM")]
    m = re.search(r"constexpr int MIN_M = (\d+);", rocm)
    assert m, "MIN_M not found in the ROCm section of csrc/hgemm.cu"
    return int(m.group(1))


def _m_class(m: int) -> int:
    return -(-m // 256) * 256   # csrc/hgemm.cu m_class


def _route_seeds() -> list:
    return sorted(glob.glob(os.path.join(SEED_DIR, f"fq_q8_0_prefill_b{fq.ROUTE_BUCKET}_*.json")))


def _shipped_keys() -> set:
    out = set()
    for ln in dense_tune.seed_path().read_text().splitlines():
        f = ln.split()
        if len(f) == 7:
            out.add((f[0].split("|")[1], int(f[1]), int(f[2]), int(f[3]), int(f[4]), int(f[5])))
    return out


def test_a_route_seed_is_shipped_for_gfx1151():
    assert any(p.endswith("_gfx1151.json") for p in _route_seeds())


def test_every_dt_pick_has_its_dense_gemm_solutions_shipped():
    min_m, shipped, missing, n_dt = _rocm_min_m(), _shipped_keys(), [], 0
    for path in _route_seeds():
        d = json.load(open(path))
        arch = d["validators"]["arch"]
        for key, e in d["entries"].items():
            if e.get("pick") != "dt":
                continue
            n_dt += 1
            f = key.split("|")
            n, k, mb = int(f[1]), int(f[2]), int(f[3])
            # a bucket key serves every M of its bucket; a 'tuned' key (5th field) only its exact M
            lo = mb if len(f) > 4 else max(min_m, mb - fq.ROUTE_BUCKET + 1)
            for cls in sorted({_m_class(m) for m in range(lo, mb + 1)}):
                # contiguous A and C (ldc == n -> pitch field 1), fp16 output (f32 field 0): the dt arm's call
                if (arch, n, k, cls, 1, 0) not in shipped:
                    missing.append(f"{os.path.basename(path)} {key} -> class {cls}")
    assert n_dt > 0
    assert not missing, f"{len(missing)} dt row classes without a shipped dtune line, e.g. {missing[:5]}"
