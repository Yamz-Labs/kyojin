# SPDX-License-Identifier: MIT
"""Disk KV codec of the torch frameworks (engine/kv_disk): a state array <-> (uint8 buffer view, dtype name, shape).

Registered in backends/registry.ARRAY_CODECS under the framework tag "torch" (the tag the KV file skeleton stores); the common tier asks
registry.array_codec(tag), never the framework name. torch is imported inside the calls so this module stays importable without it."""
from .common import dtype_name, make_from_bytes, make_to_bytes, zero_bytes

TAG = "torch"
TYPES = ("Tensor", "Parameter")


def _torch_to_bytes(x):
    import torch
    from . import host_copy
    t = x.detach()
    dt = dtype_name(t)
    shape = list(t.shape)
    t = host_copy.move(t, "cpu").contiguous().reshape(-1)
    return (t.view(torch.uint8).numpy() if t.numel() else zero_bytes(), dt, shape)


def _torch_from_bytes(raw, dt, shape, device=None):
    import torch
    from . import host_copy
    dtype = getattr(torch, dt)
    if not raw.size:
        return torch.empty(shape, dtype=dtype, device=device or "cpu")
    t = torch.from_numpy(raw.copy()).view(dtype).reshape(shape)
    return t if device in (None, "cpu") or str(device) == "cpu" else host_copy.move(t, device)


to_bytes = make_to_bytes(_torch_to_bytes)
from_bytes = make_from_bytes(_torch_from_bytes)
