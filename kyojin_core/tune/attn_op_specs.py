# SPDX-License-Identifier: MIT
"""Backend-neutral op contracts, shape validators, and tune keys for attention ops.

Covers:
  - `qsa_prefill` (gathered sparse QSA prefill attention)
  - `dsa_lat_gather_pf` (gathered DSA latent prefill attention)
  - `swa_prefill` (SWA + pool prefill attention)

Zero torch/triton/mlx imports so contracts and keys are unit-testable on any host.
"""
from __future__ import annotations

from kyojin_core.backends import caps

# -------------------------------------------------------------------------------------- qsa_prefill
QSA_OP_NAME = "qsa_prefill"
QSA_OP_VERSION = 1
QSA_VARIANTS = ("triton", "hip")
QSA_DEFAULT_MARGIN = 0.03
QSA_DEFAULT_ATOL = 4e-3
QSA_DEFAULT_RTOL = 1e-2
QSA_KPAD = 2080
QSA_MAX_HIP_BLOCK_TOPK = 512


def qsa_bucket_len(n: int, floor: int = 64) -> int:
    """Power-of-two bucket with a floor so chunked prefill keeps a compact tuner key space."""
    v = max(int(n), int(floor))
    return 1 << (v - 1).bit_length()


def qsa_triton_shape_ok(n_head: int, n_kv: int, head_dim: int, r: int) -> bool:
    """True when the shape matches `triton_qsa_prefill` (head_dim caps.tile_width, valid GQA, 1 <= r <= 64)."""
    return (
        caps.tile_width(head_dim)
        and int(n_kv) > 0
        and int(n_head) > 0
        and int(n_head) % int(n_kv) == 0
        and 1 <= int(r) <= 64
    )


def qsa_hip_shape_ok(T: int, n_head: int, n_kv: int, head_dim: int, r: int, block_topk: int) -> bool:
    """True when the shape matches `qsa_pf_wmma.hip` (T>=64, n_kv=2, hd=256, 2<=group<=12, r=4, block_topk<=512)."""
    return (
        int(T) >= 64
        and int(n_kv) == 2
        and int(head_dim) == 256
        and int(n_head) > 0
        and int(n_head) % 2 == 0
        and 2 <= int(n_head) // 2 <= 12
        and int(r) == 4
        and 1 <= int(block_topk) <= QSA_MAX_HIP_BLOCK_TOPK
    )


def qsa_key_of(T: int, need: int, n_head: int, n_kv: int, head_dim: int, r: int, block_topk: int) -> tuple:
    """Canonical tuner key for a gathered sparse QSA prefill attention call."""
    return (
        qsa_bucket_len(T, 64),
        qsa_bucket_len(need, 256),
        int(n_head),
        int(n_kv),
        int(head_dim),
        int(r),
        int(block_topk),
    )


def qsa_validate_inputs(q_shape, k_shape, v_shape, top_b_shape, q_ends_shape, *, P: int, r: int, block_topk: int) -> tuple:
    """Validate the tensor shape contract of QSA prefill and return `(T, cap, n_head, n_kv, head_dim, k_sel)`."""
    if len(q_shape) != 3:
        raise ValueError(f"q must be 3D [T, n_head, head_dim], got {tuple(q_shape)}")
    if len(k_shape) != 3 or tuple(v_shape) != tuple(k_shape):
        raise ValueError(f"K and V must be matching 3D [n_kv, cap, head_dim], got K={tuple(k_shape)} V={tuple(v_shape)}")
    T, n_head, head_dim = (int(x) for x in q_shape)
    n_kv, cap, k_hd = (int(x) for x in k_shape)
    if n_head <= 0 or n_kv <= 0 or head_dim <= 0 or n_head % n_kv != 0:
        raise ValueError(f"invalid GQA dims: n_head={n_head} n_kv={n_kv} head_dim={head_dim}")
    if k_hd != head_dim:
        raise ValueError(f"head_dim mismatch: q has {head_dim}, K/V have {k_hd}")
    if len(top_b_shape) != 2 or int(top_b_shape[0]) != T or int(top_b_shape[1]) <= 0:
        raise ValueError(f"top_b must be [T={T}, k_sel>0], got {tuple(top_b_shape)}")
    k_sel = int(top_b_shape[1])
    if len(q_ends_shape) != 1 or int(q_ends_shape[0]) != T:
        raise ValueError(f"q_ends must be [T={T}], got {tuple(q_ends_shape)}")
    if int(P) < 0 or int(r) <= 0 or int(block_topk) <= 0:
        raise ValueError(f"invalid block config: P={P} r={r} block_topk={block_topk}")
    return T, cap, n_head, n_kv, head_dim, k_sel


# -------------------------------------------------------------------------------------- dsa_lat_gather_pf & swa_prefill
DSA_LAT_GATHER_PF_VERSION = 2      # 2: keys per selected row in the key (a pick measured on short lists shadowed the long ones)
SWA_PREFILL_VERSION = 1
ROW_CAP = 1024


def bucket_rows(t: int, cap: int = ROW_CAP) -> int:
    """Prefill row count T as a tune key holds it: the next power of two from 64, `cap` at most. A row reads its own key list, so it costs the same past the
    cap and one measured pick serves every longer pass. A key is tuned in seconds on an idle server and the next request waits for it, so a new prompt
    length must not make a new key."""
    return min(int(cap), 1 << max(6, (int(t) - 1).bit_length()))


def dsa_hip_shape_supported(H: int, D: int, d_c: int) -> bool:
    """Shape contract for `rocm/kernels/dsa_lat_gather_pf.latent_attn`: heads by 16, whole groups of four 8-column copies, whole 16-row tiles of the
    latent for each wave of a head group, and the two staged forms of a 16-key tile + the partial scores + the id ring within the 64 KB of LDS (the kernel's
    path with the key rows in registers takes less)"""
    H, D, dc = int(H), int(D), int(d_c)
    if H <= 0 or H % 16 or dc <= 0 or D < dc or D % 32:
        return False
    waves = 4 if H % 64 == 0 else 8 if H % 32 == 0 else 16
    return dc % (16 * waves) == 0 and 32 * (D + 8) + 48 * dc + 18 * 1024 <= 64 * 1024


def dsa_triton_shape_supported(H: int, D: int, d_c: int) -> bool:
    """Shape contract for `triton_dsa_gather.latent_attn`."""
    dc = int(d_c)
    return int(H) > 0 and dc > 0 and (dc & (dc - 1)) == 0 and int(D) >= dc and int(D) % 64 == 0


def bucket_keys(k: int) -> int:
    """Round the key-list width up to a power of two (minimum 16) for tune keys."""
    return 1 << max(4, (int(k) - 1).bit_length())


def dsa_lat_gather_pf_key(H: int, D: int, d_c: int, T: int, dtype, has_sinks: bool, keys: int) -> tuple:
    """Shape/format tune key for `dsa_lat_gather_pf`; `keys` = the width of the per-row key lists (the cost of a row follows it, not the context)."""
    dt = str(dtype).replace("torch.", "")
    return (int(H), int(D), int(d_c), bucket_rows(T), dt, int(bool(has_sinks)), bucket_keys(keys))


def swa_hip_shape_supported(H: int, hd: int, dtype_s: str = "bfloat16") -> bool:
    """Shape/dtype contract for `triton_swa_prefill._hip_swa` (rocm/kernels/dsa_lat_gather_pf MQA form)."""
    return dsa_hip_shape_supported(H, hd, hd) and str(dtype_s) in ("float16", "bfloat16", "float32")


def swa_triton_shape_supported(H: int, hd: int) -> bool:
    """Shape contract for `triton_swa_prefill._swa_prefill_kernel`."""
    d = int(hd)
    return d >= 128 and (d & (d - 1)) == 0 and int(H) > 0 and int(H) % 8 == 0


def swa_prefill_key(H: int, hd: int, W: int, ratio: int, T: int, dtype, has_pool: bool, has_sinks: bool) -> tuple:
    """Shape/format tune key for `swa_prefill`."""
    dt = str(dtype).replace("torch.", "")
    return (int(H), int(hd), int(W), int(ratio), bucket_rows(T), dt, int(bool(has_pool)), int(bool(has_sinks)))
