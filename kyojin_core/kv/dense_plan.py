# SPDX-License-Identifier: MIT
"""Launch plan of the dense attention kernels (rows, length, window, relative bias, sink), one body for Metal, Triton and HIP: which call a kernel
covers (`bind` + `floats`), how many key splits it takes, how a key range is cut, and the smaller tiles tried when a launch does not fit. Pure
functions of shapes; no array library."""
from __future__ import annotations

from kyojin_core.kv.packed_plan import cdiv, key_chunk

HALF = ("float16", "bfloat16")
FLOATS = HALF + ("float32",)


def bind(spec: str, *arrays, **dims) -> dict | None:
    """The dims of a call from one letter per axis ("THD SKD SKD"): a letter has one size over all arrays (and equals the size given in `dims`), 1 is
    a literal one, "." any size. None when a rank or a size does not match."""
    for names, x in zip(spec.split(), arrays, strict=True):
        shape = tuple(x.shape)
        if len(shape) != len(names):
            return None
        for name, size in zip(names, shape):
            if name != "." and (1 if name == "1" else dims.setdefault(name, size)) != size:
                return None
    return dims


def dtype_name(x) -> str:
    return str(x.dtype).split(".")[-1]


def floats(*arrays, of=FLOATS) -> bool:
    """every array has the dtype of the first one, one of `of`"""
    return dtype_name(arrays[0]) in of and all(a.dtype == arrays[0].dtype for a in arrays)


def fit_mask(shape, want: tuple) -> tuple | None:
    """the shape of a mask brought to the rank of the scores `want` ([batch, heads, rows, keys]) by leading 1s added or dropped, when it broadcasts to
    them, else None"""
    extra = max(0, len(shape) - len(want))
    full = (1,) * (len(want) - len(shape)) + tuple(shape[extra:])
    return full if all(m == 1 for m in shape[:extra]) and all(m in (1, w) for m, w in zip(full, want)) else None


def pow2_splits(keys: int, *, min_keys: int, top: int, programs: int = 1, fill: int | None = None) -> int:
    """key splits of a launch of `programs` programs per split: doubled up to `top` while the GPU is not filled (`fill` programs) and every split
    keeps min_keys keys"""
    ns = 1
    while ns < top and (fill is None or programs * ns < fill) and 2 * ns * min_keys <= keys:
        ns *= 2
    return ns


def core_splits(keys: int, groups: int, *, cores: int, per_core: float, min_keys: int, up: bool = False) -> int:
    """about (up: at least) `per_core` programs per GPU core over `groups` programs per split, min_keys keys each at least"""
    x = per_core * cores / groups
    return max(1, min(-int(-x // 1) if up else round(x), keys // min_keys))


def key_chunks(keys: int, splits: int, block: int) -> tuple[int, int]:
    """(splits, keys per split) of a range cut in at most `splits` chunks of whole `block`-key tiles; the last chunk is the short one"""
    chunk = key_chunk(keys, splits, block)
    return max(1, cdiv(keys, chunk)), chunk


def tail_chunks(keys: int, splits: int, block: int) -> tuple[int, int]:
    """(splits, keys per split) with the remainder in the LAST chunk: every chunk holds at least `block` keys"""
    chunk = max(block, keys // splits // block * block)
    return max(1, keys // chunk), chunk


def prompt_call_rows(T: int, past: int, head_dim: int) -> int:
    """query rows per call of the fused flash attention for a causal chunk of T rows after `past` keys; 0 = one call. Past ~1e10 (row, key, dim) products the
    row blocks in flight no longer share the key tiles of the L2 and one call is slower (RTX 3090, 8192 rows over 40K keys: head_dim 128 72.6 -> 52.9 ms,
    256 107 -> 80); below it the split costs a partial last wave (8192 rows alone, head_dim 256: 8.8 -> 9.4)."""
    rows = max(512, (1 << 18) // max(1, head_dim))
    return rows if T > rows and (T * past + T * (T + 1) // 2) * head_dim >= 10 ** 10 else 0


def key_tiles_pay(rows: int, keys: int, head_dim: int) -> bool:
    """long causal prompt rows on CUDA that triton_gqa_prefill reads faster than torch's fused SDPA: head features that fill its 128-wide tile, thousands of
    rows over thousands of keys. RTX 3090 at its power cap, same output within 6e-5: 4096 - 8192 rows over 8K - 128K keys 1.02 - 1.07x with 2 - 16 query
    heads a key head, 1.2x with one. Elsewhere it loses (2048 rows in a served pass 0.99x, 100 rows 0.4 - 0.5x, head_dim 256 0.71x, 64 / 96 0.95x)."""
    return head_dim == 128 and rows >= 4096 and keys >= 8192      # size-ok: the kernel's tile, any model of that head width


def staged_copy_pays(T: int, n_head: int, n_kv: int) -> bool:
    """a causal chunk is worth one contiguous copy of its keys: the copy grows with n_kv x keys, the work with rows x heads x keys (gfx1151, head_dim 128:
    even at 2048 rows x heads per key head)"""
    return T * n_head >= 2048 * n_kv


def launch_fit(fitted: dict, key, tiles: tuple, smaller, launch):
    """launch(*tiles), stepping to smaller(*tiles) while the compiler refuses the tiles (Triton OutOfResources, matched by name); `fitted` keeps the
    tiles that launched per `key` (device, shape, flags), so a shape pays the failed compiles once. smaller -> None: the error is raised."""
    tiles = fitted.get(key, tiles)
    while True:
        try:
            out = launch(*tiles)
        except Exception as e:                                   # noqa: BLE001
            tiles = smaller(*tiles) if type(e).__name__ == "OutOfResources" else None
            if tiles is None:
                raise
            continue
        fitted[key] = tiles
        return out
