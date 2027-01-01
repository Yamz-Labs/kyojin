# SPDX-License-Identifier: MIT
"""Copies between host and card, for cards whose runtime can lose a part of a copy of pageable memory (caps.lossy_host_copy, by architecture).

On gfx1151 `tensor.cuda()` / `.cpu()` of a pageable buffer over 128 KiB can leave pieces of about 1 KiB unwritten when the runtime copies with a shader:
HSA_ENABLE_SDMA=0, or no SDMA queue left (a process holds one, the card has 6, so from the 7th process on). Pure torch, processes of 3 s, SDMA on:
wrong 0 of 240 with an SDMA queue, 12 of 68 without. SDMA=0, 8 at once: the runtime's copy 47 of 320, this module 0 of 160, launches without a
copy 0 of 80. One process alone with SDMA=0: 2 of 6665 copies. No runtime setting tried cured it.
Here a copy goes through two pinned buffers of our own, by turns, and a buffer is used again only when the card has finished with it.
Smaller copies and pinned memory keep torch's own path, so a step pays nothing.
A non_blocking copy of a small pageable tensor goes through pinned memory on every card (pinned()).
The host half of a piece is a plain memmove on the calling thread: torch's copy_ hands it to the OpenMP pool, and waking that pool cost 5-6 ms a
piece (32 threads; memmove of 4 MiB: 0.06 ms), 1 s to park a conversation of many small state tensors."""
from __future__ import annotations

import ctypes
import os
import threading
import warnings

import torch

from . import caps

SMALL = 128 << 10                        # bytes up to which the runtime's copy was never wrong
PIECE = 4 << 20
_OWN = threading.local()                 # loader threads copy side by side, each through its own buffers
_LOSSY: dict = {}


def lossy(dev) -> bool:
    """`dev` is a card that needs the staged copy"""
    d = torch.device(dev)
    if not caps.on_accel(d):
        return False
    i = torch.cuda.current_device() if d.index is None else d.index
    if i not in _LOSSY:
        c = caps.current()
        _LOSSY[i] = bool(c.lossy_host_copy) and caps.device_arch(c, torch.cuda.get_device_properties(i)) in c.lossy_host_copy
        if _LOSSY[i] and os.environ.get("HSA_ENABLE_SDMA") == "0":
            warnings.warn("HSA_ENABLE_SDMA=0 on this card: the runtime can lose parts of a host <-> card copy over 128 KiB. The engine's own copies "
                          "are staged and stay exact, other programs' are not: unset it.", RuntimeWarning, stacklevel=2)
    return _LOSSY[i]


def _buffers():
    b = getattr(_OWN, "b", None)
    if b is None:
        b = _OWN.b = [(torch.empty(PIECE, dtype=torch.uint8, pin_memory=True), torch.cuda.Event()) for _ in range(2)]
    return b


def _bytes(x):
    return x.contiguous().reshape(-1).view(torch.uint8)


def _memcpy(dst, src):
    """contiguous host bytes src -> dst, on this thread"""
    ctypes.memmove(dst.data_ptr(), src.data_ptr(), src.numel())


def into(dst, src):
    """dst[...] = src, both in host memory: a memmove when the two are contiguous and of one type, else torch's copy_"""
    if dst.shape == src.shape and dst.dtype == src.dtype and dst.is_contiguous() and src.is_contiguous():
        ctypes.memmove(dst.data_ptr(), src.data_ptr(), src.nbytes)
    else:
        dst.copy_(src)


def _card(x):
    return torch.cuda.device(x.device)


@torch.no_grad()
def upload(h, dev, wait: bool = True):
    """a new tensor on `dev` with the values of the host tensor h"""
    out = torch.empty(h.shape, dtype=h.dtype, device=dev)
    src, dst = _bytes(h), _bytes(out)
    with _card(out):
        for i, at in enumerate(range(0, src.numel(), PIECE)):
            buf, ev = _buffers()[i % 2]
            ev.synchronize()                                  # a no-op before the first record
            n = min(PIECE, src.numel() - at)
            _memcpy(buf[:n], src[at:at + n])
            dst[at:at + n].copy_(buf[:n], non_blocking=True)
            ev.record()
        if wait:
            for _, ev in _buffers():
                ev.synchronize()
    return out


@torch.no_grad()
def download(x):
    """a new host tensor with the values of the card tensor x"""
    out = torch.empty(x.shape, dtype=x.dtype)
    src, dst = _bytes(x), _bytes(out)
    held = [None, None]

    def take(j):
        buf, ev = _buffers()[j]
        ev.synchronize()
        if held[j] is not None:
            at, n = held[j]
            _memcpy(dst[at:at + n], buf[:n])
            held[j] = None
        return buf, ev
    with _card(x):
        k = 0
        for at in range(0, src.numel(), PIECE):
            buf, ev = take(k)
            n = min(PIECE, src.numel() - at)
            buf[:n].copy_(src[at:at + n], non_blocking=True)
            ev.record()
            held[k] = (at, n)
            k ^= 1
        take(k)
        take(k ^ 1)
    return out


def staged(x, dev, non_blocking: bool = False):
    """x.to(dev) through our own buffers, None when the runtime's copy is right for it, or when x is a bound weight, no tensor: its own `to` places it"""
    if not isinstance(x, torch.Tensor) or x.nbytes <= SMALL:
        return None
    if caps.on_accel(x):
        return download(x.detach()) if torch.device(dev).type == "cpu" and lossy(x.device) else None
    if x.device.type == "cpu" and lossy(dev) and not x.is_pinned() and not caps.capturing():
        return upload(x, dev, wait=not non_blocking)
    return None


def pinned(x, dev):
    """the source of a copy to a card that must not wait: a small pageable tensor in pinned memory, anything else as it is. From pageable memory the
    runtime first waits for all the stream holds. The block is of torch's caching host allocator: the non_blocking copy records its stream on it, and it
    is handed out again only after the card has read it. So each copy takes its own block and none is held here."""
    if not isinstance(x, torch.Tensor) or x.device.type != "cpu" or not caps.on_accel(dev) or x.nbytes > PIECE or x.is_pinned() or caps.capturing():
        return x
    y = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
    into(y, x)
    return y


def move(x, dev, non_blocking: bool = False):
    """x.to(dev), exact on every card"""
    y = staged(x, dev, non_blocking)
    if y is not None:
        return y
    return (pinned(x, dev) if non_blocking else x).to(dev, non_blocking=non_blocking)


def own_host(x):
    """a host copy of x that shares nothing with it"""
    if caps.on_accel(x):
        return move(x, "cpu")
    y = torch.empty_like(x, device="cpu")
    into(y, x.detach())
    return y
