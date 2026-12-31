# SPDX-License-Identifier: MIT
"""ModelOpt NVFP4 safetensors weights: group a stored `<p>.weight` U8 [N, K/2] with its
`<p>.weight_scale` F8_E4M3 [N, K/16] and `<p>.weight_scale_2` F32 scalar into the composite
Tensor fmt "nvfp4" (parts weight / scale / weight_scale_2) the shared decimal kernels read,
and decode such a composite to dense bf16/f16 for tables that are not linears (embeddings).
Layout: byte b holds element 2b in the low nibble and 2b+1 in the high nibble; value = (e2m1 * e4m3) * g.
"""
from __future__ import annotations

import numpy as np

from .formats import BYTE_PAIR_FORMATS, NVFP4_FMT
from .tensor import Tensor


def composite(ws, t):
    """The composite NVFP4 Tensor of a raw safetensors `<p>.weight` when its scale companions are in ws, else None."""
    if t.fmt not in BYTE_PAIR_FORMATS or len(t.shape) != 2:
        return None
    nat = str(getattr(t, "native", "") or "")
    if not nat.endswith(".weight"):
        return None
    pre = nat[:-len(".weight")]
    sc_n, gs_n = pre + ".weight_scale", pre + ".weight_scale_2"
    if sc_n not in ws or gs_n not in ws:
        return None
    s, g = ws.get(sc_n), ws.get(gs_n)
    n, k2 = int(t.shape[0]), int(t.shape[1])
    k = 2 * k2
    if s.fmt != "f8_e4m3" or len(s.shape) != 2 or tuple(int(x) for x in s.shape) != (n, k // 16):
        return None
    if g.fmt != "f32" or int(g.nbytes) != 4:
        return None
    return Tensor(t.name, t.native, "nvfp4", (n, k), int(t.nbytes) + int(s.nbytes) + int(g.nbytes), None,
                  parts={"weight": t, "scale": s, "weight_scale_2": g}, meta={"group_size": 16})


def global_scale(values, name: str, inverse: bool = False) -> float:
    """the one global scale of an NVFP4 matrix, checked: a per-row / per-group one would be applied wrongly as element 0. inverse: the file stores the divisor"""
    g2 = np.asarray(values, np.float32)
    if g2.size != 1:
        raise ValueError(f"{name}: NVFP4 global scale has {g2.size} values {tuple(g2.shape)}, this reader serves one per matrix")
    g = float(g2.reshape(-1)[0])
    if not np.isfinite(g) or (inverse and g == 0.0):
        raise ValueError(f"{name}: NVFP4 global scale {g} is not usable")
    return g


def stored_parts(t):
    """(weight nibbles uint8 [N, K/2], raw e4m3 scale bytes [N, K/16], global scale) of a composite nvfp4 Tensor; the scale is its own part or in `meta`"""
    w = np.ascontiguousarray(t.parts["weight"].view()).reshape(int(t.shape[0]), -1).view(np.uint8)
    s = np.ascontiguousarray(t.parts["scale"].view()).reshape(int(t.shape[0]), -1).view(np.uint8)
    gs = t.parts.get("weight_scale_2") or t.parts.get("global_scale")
    if gs is None:
        return w, s, float((getattr(t, "meta", None) or {}).get("global_scale", 1.0))
    return w, s, global_scale(np.frombuffer(np.ascontiguousarray(gs.view()), dtype=np.float32), str(getattr(t, "name", "") or "nvfp4"))


def pair_table(g: float) -> np.ndarray:
    """[65536] complex64: the two float32 values (low nibble, high nibble) of a weight byte b under the raw scale byte s, at s << 8 | b; value = (e2m1 * e4m3) * g"""
    from .formats import E2M1_SIGNED, e4m3_lut, unpack_nibbles
    two = E2M1_SIGNED[unpack_nibbles(np.arange(256, dtype=np.uint8)[:, None])]                   # [256, 2]
    vals = (two[None] * e4m3_lut()[:, None, None]).astype(np.float32)
    if g != 1.0:
        vals *= np.float32(g)
    return np.ascontiguousarray(vals).reshape(-1).view(np.complex64)


def dense_rows(w, s, g: float, lo: int, hi: int, table=None):
    """float32 [hi - lo, K] rows lo..hi of a ModelOpt NVFP4 pair: w U8 [N, K/2], s raw e4m3 scale bytes [N, K/16]; value = (e2m1 * e4m3) * g."""
    at = np.repeat(np.asarray(s, np.uint8)[lo:hi].astype(np.uint16) << 8, 8, axis=1)
    at |= np.asarray(w, np.uint8)[lo:hi]
    return (pair_table(g) if table is None else table)[at].view(np.float32)


def chunks(t, rows: int = 4096, ahead: int = 4):
    """Yield (lo, float32 [r, K]) dense tiles of a composite nvfp4 Tensor, exact value (e2m1 * e4m3) * g; `ahead` tiles are decoded in threads (numpy frees the GIL)"""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    w, s, g = stored_parts(t)
    n, table, todo = w.shape[0], pair_table(g), deque()
    with ThreadPoolExecutor(ahead) as pool:
        for lo in range(0, n, rows):
            todo.append((lo, pool.submit(dense_rows, w, s, g, lo, min(n, lo + rows), table)))
            if len(todo) > ahead:
                at, tile = todo.popleft()
                yield at, tile.result()
        while todo:
            at, tile = todo.popleft()
            yield at, tile.result()


def _composites(raw: dict, is_w) -> list:
    """Keys `<p>.weight` of every NVFP4 triple in `raw`: `is_w(w)` is the backend's 2-D uint8 check, `.weight_scale` and `.weight_scale_2` must be present."""
    return [k for k in list(raw) if k.endswith(".weight") and is_w(raw[k])
            and k[:-len(".weight")] + ".weight_scale" in raw and k[:-len(".weight")] + ".weight_scale_2" in raw]


def modelopt_experts_spec(ws, name, t, w_shape, s_shape):
    """ModelOpt stacked experts (`<base>.weight` + `.block_scale` [+ `.amax` / `.outer_scale_denominator`]) -> (mode, outer-scale tensors or None, rows layout).
    The one reader of that layout for every backend: callers only build their own arrays from it (mode 'nvfp4' | 'mxfp8')."""
    from .source import layout_of
    if int(s_shape[-1]) <= 0 or int(w_shape[-1]) % int(s_shape[-1]) != 0:
        raise ValueError(f"{name}: invalid ModelOpt weight/scale shapes {tuple(w_shape)} vs {tuple(s_shape)}")
    ratio = int(w_shape[-1]) // int(s_shape[-1])
    mode = {8: "nvfp4", 32: "mxfp8"}.get(ratio)
    if mode is None:
        raise ValueError(f"{name}: weight/scale ratio {ratio} is neither nvfp4 (8) nor mxfp8 (32)")
    base = name[:-7]
    has_am, has_dn = (base + ".amax") in ws, (base + ".outer_scale_denominator") in ws
    if mode == NVFP4_FMT and has_am != has_dn:
        raise ValueError(f"{name}: incomplete NVFP4 outer scale (amax={has_am}, outer_scale_denominator={has_dn})")
    outer = (ws.get(base + ".amax"), ws.get(base + ".outer_scale_denominator")) if mode == NVFP4_FMT and has_am else None
    native_name = getattr(t, "native", None) or ""
    interleaved = ".gate_up." in name and (layout_of(ws, "experts_gate_up") == "interleaved" or "w13_weight" in native_name)
    return mode, outer, "interleaved" if interleaved else "concat"


def modelopt_experts_arrays(ws, name, t, raw):
    """`raw(tensor) -> bytes-like` -> (packed uint8 array, scale uint8 array, mode, outer, rows): the byte reads + checks every backend repeated before building its own expert arrays."""
    import numpy as np
    s_t = ws.get(name[:-7] + ".block_scale")
    w_np = np.frombuffer(raw(t), dtype=np.uint8).reshape(tuple(int(x) for x in t.shape))
    s_np = np.frombuffer(raw(s_t), dtype=np.uint8).reshape(tuple(int(x) for x in s_t.shape))
    if int(w_np.shape[-1]) % 4 != 0:
        raise ValueError(f"{name}: packed row length {w_np.shape[-1]} is not a multiple of 4 bytes")
    return (w_np, s_np) + modelopt_experts_spec(ws, name, t, w_np.shape, s_np.shape)
