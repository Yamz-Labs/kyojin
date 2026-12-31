"""GPU check (run as a job): solve_group == solve per job, bit for bit, and rate. env EXL3_ROOT (tree), KYO_QT_EXT_DIR optional."""
import os, sys, time, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ["EXL3_ROOT"]); sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from exllamav3.modules.quant.exl3_lib.quantize import ldlq, ldlq_batched
from exllamav3.modules.quant.exl3_lib import quantize as Q
import rtx_split_worker as W
import qt_kernel; qt_kernel.patch()
dev = torch.device("cuda:0"); g = np.random.default_rng(0); k = n = 2048; out = {}
for K in (2, 3):
    jobs = []
    for i in range(8):
        A = g.standard_normal((k, k), dtype=np.float32); Hm = A @ A.T / k + np.eye(k, dtype=np.float32)
        L, _ = Q.block_ldl(torch.from_numpy(Hm).to(dev), 16, {"K": K, "devices": [dev]}, False)
        jobs.append((g.standard_normal((k, n), dtype=np.float32), L.cpu().numpy(), False, K))
    Ts = [dict() for _ in jobs]; s = time.time(); single = [W.solve(j, dev, ldlq, {}) for j in jobs]; t1 = time.time() - s
    s = time.time(); grp = W.solve_group(jobs, dev, ldlq_batched, Ts); t2 = time.time() - s
    out[f"K{K}_identical"] = all(np.array_equal(a[0], b[0]) for a, b in zip(single, grp)); out[f"K{K}_single_s"] = t1; out[f"K{K}_group_s"] = t2
print(out); json.dump(out, open(os.environ.get("OUT", "test_group_gpu.json"), "w"))
