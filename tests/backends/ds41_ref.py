"""Framework-free numpy references for the DeepSeek-V4.1 catalog blocks (fp64 maths), transcribed from V1 exllamav3/dsv41/ops.py.
The torch tests (torch venv) and the MLX tests (mlx venv) both compare to these on the same seeded inputs, so torch == MLX holds through it
(no venv on the Mac has torch and mlx together). `inputs_*` build the shared seeded inputs."""
from __future__ import annotations

import numpy as np


def inputs_route(seed=0, T=5, D=64, E=32):
    r = np.random.default_rng(seed)
    x = r.standard_normal((T, D)).astype(np.float32)
    w = (r.standard_normal((E, D)) / np.sqrt(D)).astype(np.float32)
    bias = (0.1 * r.standard_normal(E)).astype(np.float32)
    return x, w, bias


def route(x, w, bias, top_k, score, norm, scale, eps=1e-20):
    """V1 ops.route (model.py Gate.forward) with the graph's norm flag: scores from the unbiased logits, selection on scores + bias,
    weights = unbiased scores of the winners, normalised (sum + eps), x scale. -> (sel [T, k] sorted by id, w [T, k] in the same order)."""
    lg = x.astype(np.float64) @ w.astype(np.float64).T
    if score == "sqrtsoftplus":
        sc = np.sqrt(np.logaddexp(lg, 0.0))
    elif score in ("sigmoid", "sigmoid_stable", "sigmoid_logit"):
        sc = 1.0 / (1.0 + np.exp(-lg))
    elif score == "softmax":
        e = np.exp(lg - lg.max(-1, keepdims=True))
        sc = e / e.sum(-1, keepdims=True)
    else:
        raise ValueError(score)
    sel = np.argsort(-((lg if score == "sigmoid_logit" else sc) + (0.0 if bias is None else bias.astype(np.float64))), axis=-1, kind="stable")[:, :top_k]
    wt = np.take_along_axis(sc, sel, -1)
    if norm:
        wt = wt / (wt.sum(-1, keepdims=True) + eps)
    return canon(sel, wt * scale)


def canon(sel, w):
    """(sel, w) in ascending expert-id order per row: top-k order is not part of the contract."""
    sel, w = np.asarray(sel).astype(np.int64), np.asarray(w, np.float64)
    o = np.argsort(sel, -1)
    return np.take_along_axis(sel, o, -1), np.take_along_axis(w, o, -1)
