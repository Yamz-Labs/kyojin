"""The device side of EXL3 on CUDA and ROCm, chosen by WEIGHT FORMAT (`weight.fmt == "exl3"`): the kernel module `ek` that the bodies of graph/exl3_block.py
and graph/exl3_experts.py are bound to (`owner` = any backend holding the weight cache), its torch stream and head launches, and `Exl3Mixin`."""
from __future__ import annotations

import sys

import torch
from kyojin_core.backends import head_ops as _ho
from kyojin_core.graph import exl3_block as _XB, exl3_experts as _XE

_ME = sys.modules[__name__]
globals().update(_XE.entry_points(_ME))          # linear, lm_head, moe_experts*, Exl3Op, caps, ...: graph/ and engine/, the bodies bound to this module
_gated_hidden = _ho.gated_hidden


def _head_epilogue(y, vocab, softcap):
    from kyojin_core.backends import fuse_triton
    return fuse_triton.head_epilogue(y, vocab, softcap)


def dec_gemv_r_many(x, trellis, suh, svh, outs, scratch, counters, K, mcg=0, *, strips_hint=0, ext=None):
    """Run 1..4 EXL3 matrices sharing x [R, K] (R = 1..32) via exl3_dec_gemv_r_many."""
    if ext is None:
        from kyojin_core.ext import load_ext
        ext = load_ext()
    kw = {"strips_hint": int(strips_hint)} if strips_hint else {}
    ext.exl3_dec_gemv_r_many(x, trellis, suh, svh, outs, scratch, counters, K, int(mcg), **kw)
    return outs


def _forked(st, key, dev, fn):
    """fn() on the owner's side stream of `dev`, forked from the current stream (captured into the same CUDA graph as a parallel branch) ->
    (result, event recorded behind it). One stream per device and one event per call site (`key`, kept alive: its id stays unique)."""
    cur = torch.cuda.current_stream(dev)
    side = cached(st.setdefault("side_streams", {}), dev, lambda: torch.cuda.Stream(dev))
    done = cached(st.setdefault("side_events", {}), id(key), lambda: (torch.cuda.Event(), key))[0]
    side.wait_stream(cur)
    with torch.cuda.stream(side):
        y = fn()
        done.record(side)
    y.record_stream(cur)                                                  # read on the current stream
    return y, done


def _wait(done, dev) -> None:
    """Wait the current stream of `dev` on `done` (recorded by `_forked`)."""
    torch.cuda.current_stream(dev).wait_event(done)


def beside(owner, side_fn, main_fn):
    """side_fn() on the owner's forked stream (its own decode workspace) next to main_fn() on the current one, joined behind both -> side_fn's value"""
    from kyojin_core.graph.exl3_linear import side_workspace
    main = torch.cuda.current_stream()
    side = cached(owner.__dict__, "_moe_side_stream", torch.cuda.Stream)
    side.wait_stream(main)
    with torch.cuda.stream(side), side_workspace:
        y = side_fn()
    main_fn()
    main.wait_stream(side)
    return y


class Exl3Mixin(_XB.DeviceExl3Blocks):
    """backend mixin (cuda + rocm): exl3 weights -> served trellis kernels (this module), anything else -> the next class of the chain"""

    @property
    def _exl3_kernels(self):
        return _ME
