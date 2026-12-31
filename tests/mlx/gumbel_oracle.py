"""CPU oracle of kyojin_core/ext/mlx/gumbel_sample.reject for point-mass drafts (numpy, one row)."""
import math

import numpy as np


def _draw_val(raw, inv_t):
    """CPU oracle twin of kj_draw_val (f32)."""
    x = np.float32(np.float32(raw) * np.float32(inv_t))
    if np.isnan(x):
        return np.float32(-np.inf)
    if x == 0:
        return np.float32(0.0)
    if np.isinf(x) and x > 0:
        return np.float32(np.finfo(np.float32).max)
    cap = np.frombuffer(np.uint32(0x7F7FFFFE).tobytes(), dtype=np.float32)[0]
    return np.minimum(x, cap)


def _u32(v):
    return int(v) & 0xFFFFFFFF


def _mix32(h):
    h = _u32(h)
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x846CA68B) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def _gumbel(id_, k0, k1):
    h = _mix32(_mix32(_u32(_u32(id_) * 0x9E3779B1 + _u32(k0))) + _u32(k1))
    u = np.float32(float(h >> 9) + 0.5) * np.float32(1.1920928955078125e-7)
    return np.float32(-math.log(-math.log(float(u)))), u


def cpu_reference_point_mass(logits, d_id: int, is_point_mass: bool, sp, k0: int, k1: int):
    """Python oracle for one row of `reject` (deterministic q = one_hot(d)): -> (accept, tok)."""
    inv_t = 1.0 / max(float(getattr(sp, "temperature", 1.0)), 1e-6)
    top_p = 1.0 if getattr(sp, "top_p", 1.0) is None else float(sp.top_p)
    top_k = int(getattr(sp, "top_k", 0) or 0)
    min_p = float(getattr(sp, "min_p", 0.0) or 0.0)
    lmp = math.log(max(min_p, 1e-38)) if min_p > 0.0 else -math.inf
    x = np.asarray(logits, dtype=np.float32)
    V = x.size
    vals = np.array([_draw_val(np.float32(a), inv_t) for a in x], dtype=np.float32)
    m = float(vals.max()) if np.isfinite(vals).any() or vals.max() > -np.inf else -math.inf
    if not (m > -math.inf):
        return (1 if (is_point_mass and int(d_id) == 0) else 0, 0)
    order = np.argsort(-vals, kind="stable")  # descending by value; equal values keep lower token id first
    use_k = top_k > 0 and top_k < V
    support = list(order)
    if use_k:
        kth = vals[order[top_k - 1]]
        support = [int(i) for i in order if vals[i] >= kth]
    z_k = 0.0
    for i in support:
        v = float(vals[i])
        if v > -math.inf:
            z_k += math.exp(v - m)
    p_lim = max(top_p, 1.17549435e-38) * z_k
    above = 0.0
    best_s = -math.inf
    best_id = support[0] if support else 0
    for rank, i in enumerate(support):
        v = float(vals[i])
        if not (v > -math.inf):
            break
        keep = (rank == 0) or ((top_p >= 1.0 or above <= p_lim) and (min_p <= 0.0 or (v - m) >= lmp))
        if keep:
            g = (v - m) + float(_gumbel(i, k0, k1)[0])
            if g > best_s or (g == best_s and i < best_id):
                best_s = g
                best_id = i
        above += math.exp(v - m)
    return (1 if (is_point_mass and int(best_id) == int(d_id)) else 0, int(best_id))
