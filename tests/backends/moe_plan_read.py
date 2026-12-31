"""Host decode of the router / grouped-experts Plan buffer (moe_gguf_experts.cu), for the parity tests."""
import numpy as np


def read_plan(plan, n=64):
    """n = entries the plan was compiled for: 8 rows x top-k"""
    b = plan.cpu().numpy().tobytes()
    nu = int(np.frombuffer(b, np.int32, 1, 0)[0])
    eid = np.frombuffer(b, np.int32, n, 8).copy()
    mask = np.frombuffer(b, np.uint32, n, 8 + 4 * n).copy()
    w = np.frombuffer(b, np.float32, 8 * n, 8 + 8 * n).reshape(n, 8).copy()
    return nu, eid, mask, w
