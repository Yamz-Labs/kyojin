# SPDX-License-Identifier: MIT
"""Disk KV codec of MLX (engine/kv_disk): an mx.array <-> (uint8 buffer view, dtype name, shape).

Registered in backends/registry.ARRAY_CODECS under the tag "mx" (the tag the KV file skeleton stores); the common tier asks
registry.array_codec(tag), never the framework name. mlx is imported inside the calls so this module stays importable without it."""
from .common import dtype_name, make_from_bytes, make_to_bytes, zero_bytes

TAG = "mx"
TYPES = ("array",)


def dtype(dt):
    """the mx dtype named `dt` (as to_bytes writes it)"""
    import mlx.core as mx
    return mx.bool_ if dt in ("bool", "bool_") else getattr(mx, dt)


OPEN_LEAF_CHUNK = 64 << 20          # host bytes staged per device write of a restore: one sync per chunk, not one per page


def settle(xs) -> list:
    """the uint8 numpy views of these arrays, materialized together (one device sync for a whole checkpoint, not one per array)"""
    import mlx.core as mx
    import numpy as np
    views = [x.reshape(-1).view(mx.uint8) if x.size else None for x in xs]
    mx.eval(*[v for v in views if v is not None])
    return [zero_bytes() if v is None else np.array(v, copy=False) for v in views]


def _mx_to_bytes(x):
    import mlx.core as mx
    import numpy as np
    dt = dtype_name(x)
    shape = list(x.shape)
    if x.size == 0:
        return zero_bytes(), dt, shape
    return np.array(x.reshape(-1).view(mx.uint8), copy=False), dt, shape


def _mx_from_bytes(raw, dt, shape, device=None):
    import mlx.core as mx
    if not raw.size:
        return mx.zeros(shape, dtype=dtype(dt))
    return mx.array(raw).view(dtype(dt)).reshape(shape)


to_bytes = make_to_bytes(_mx_to_bytes)
from_bytes = make_from_bytes(_mx_from_bytes)


def open_leaf(dt, sh, size):
    """(write(off, page), close() -> array): one preallocated device buffer filled OPEN_LEAF_CHUNK bytes at a time through one host staging
    buffer, donated to each slice_update (no host blob of the array, no second device allocation); all-zero chunks are already there."""
    import mlx.core as mx
    import numpy as np
    box = [mx.zeros((size,), dtype=mx.uint8)]
    mx.eval(box[0])
    stage = np.zeros(min(size, OPEN_LEAF_CHUNK), np.uint8)
    at = [0, 0]                                     # first byte of the staged chunk, bytes staged

    def flush():
        base, n = at
        if n and stage[:n].any():
            box.append(mx.slice_update(box.pop(), mx.array(stage[:n]), mx.array([base], dtype=mx.int32), (0,)))
            mx.eval(box[0])
        at[0], at[1] = base + n, 0

    def write(off, raw):
        page = np.frombuffer(raw, np.uint8)
        if off != at[0] + at[1]:
            flush()
            at[0] = off
        while page.size:
            k = min(page.size, stage.size - at[1])
            stage[at[1]:at[1] + k] = page[:k]
            at[1] += k
            page = page[k:]
            if at[1] == stage.size:
                flush()

    def close():
        flush()
        shape = [int(x) for x in (sh or [])]
        return box[0].view(dtype(dt)).reshape(shape) if size else mx.zeros(shape, dtype=dtype(dt))

    return write, close
