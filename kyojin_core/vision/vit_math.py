"""numpy-only tower arithmetic of the vision towers: one definition, no backend drift"""
import numpy as np


def src_coords(n_out, side, mode):
    """source coordinates of n_out samples over a side-long axis: "linspace" (corners on corners) | "half_pixel" (F.interpolate
    align_corners=False: (i + 0.5) * side / n_out - 0.5, clamped at 0)"""
    if mode == "half_pixel_offset":                      # F.interpolate(scale_factor=(n + 0.1) / side, align_corners=False)
        return np.maximum((np.arange(n_out, dtype=np.float32) + 0.5) * np.float32(side / (n_out + 0.1)) - 0.5, 0.0).astype(np.float32)
    if mode == "half_pixel":
        return np.maximum((np.arange(n_out, dtype=np.float32) + 0.5) * np.float32(side / n_out) - 0.5, 0.0).astype(np.float32)
    return np.linspace(0, side - 1, n_out, dtype=np.float32)


def rope_rows_np(grid, head_dim, merge, theta, style="halves_hw", base=0, cls=False):
    """rotary angles [rows, head_dim] of every row the blocks see (per frame: the class row at (0, 0) when cls, then the patches in merge-group
    order at (row + base, col + base)). halves_hw: [h, w, h, w] quarters (rotate halves); pairs_wh: [w, h] with each angle on an
    interleaved channel pair"""
    t, h, w = (int(v) for v in grid)
    hp = np.broadcast_to(np.arange(h)[:, None], (h, w)).reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    wp = np.broadcast_to(np.arange(w)[None, :], (h, w)).reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    ids = np.stack([hp, wp], -1) + base
    if cls:
        ids = np.concatenate([np.zeros((1, 2), ids.dtype), ids])
    ids = np.tile(ids, (t, 1)).astype(np.float32)
    dim = head_dim // 2
    inv = (1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))).astype(np.float32)
    fh, fw = ids[:, :1] * inv, ids[:, 1:] * inv
    if style == "pairs_wh":
        return np.repeat(np.concatenate([fw, fh], -1), 2, axis=-1).astype(np.float32)
    a = np.concatenate([fh, fw], -1)
    return np.concatenate([a, a], -1).astype(np.float32)
