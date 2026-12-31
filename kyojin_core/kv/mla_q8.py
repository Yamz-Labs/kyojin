"""8-bit MLA latent KV (KYOJIN_MLA_KV=q8): the absorbed-MLA latent store [cap, R + P] as int8 codes + one fp16 scale per 64-value group.

Layout of a q8 state (the fp16 one is {k [cap, R+P], n}): k int8 [cap, R+P], ks fp16 [cap, NG], n. NG = R / 64 (+ 1 when P > 0: the roped tail is ONE group, so
P must be 64 or 128). 528 B per token and layer at R = 512, P = 0 (fp16: 1024 B): the ~48 % of the latent KV a long context needs back.

Code = round(x / s), s = absmax(group) / 127 stored in fp16 (the codes are made with the stored scale), x ~ code * s: relative error <= 1/254 of the group max.
The capture-safe sparse decode / verify kernels (backends/kpool_triton.py, Q8 variants) dequantise in the tile loads; every other reader (prefill, dense masks, the
window / full decodes, tools) gets a transient fp16 copy of rows [0, n + T) through `eager` (a shadow state, one layer at a time).
Off by default; a state is q8 only when it is allocated under the flag. Model-agnostic (any absorbed-MLA layer that has no window)."""
from __future__ import annotations

import os

from kyojin_core.backends import caps
from kyojin_core.graph.mla_ops import doubled, regrown
from kyojin_core.graph.ops import get_ops, ops_of
from kyojin_core.kv.contract import KVPoolCaps

KV_CAPS = KVPoolCaps(paged=False, packed=True, light_rewind=True)

G = 64                         # values per scale group (= the kernels' BD / BV tile)
CODE_MAX = 127.0


def enabled() -> bool:
    return os.environ.get("KYOJIN_MLA_KV", "").strip().lower() in ("q8", "int8", "8")


def layout_ok(R: int, P: int, window: int = 0) -> bool:
    """the latent store this layout takes (no window, kv_lora a multiple of the group, rope tail 0 / 64 / 128)"""
    return not window and R > 0 and R % G == 0 and P % 64 == 0 and caps.rope_width(P)


def supported(R: int, P: int, window: int = 0) -> bool:
    return enabled() and layout_ok(R, P, window)


def n_groups(R: int, P: int) -> int:
    return R // G + (1 if P > 0 else 0)


def group_index(col: int, R: int) -> int:
    """scale group of column `col` in [0, R + P): latent columns by G, the roped tail one group"""
    return min(int(col), int(R)) // G


def _bounds(R: int, P: int):
    b = [(g * G, (g + 1) * G) for g in range(R // G)]
    if P > 0:
        b.append((R, R + P))
    return b


def is_q8(state) -> bool:
    return isinstance(state, dict) and "ks" in state and str(getattr(state.get("k"), "dtype", "")).rsplit(".", 1)[-1] == "int8"


def alloc(state: dict, cap: int, R: int, P: int, device, framework: str = "torch") -> None:
    o = get_ops(framework)
    state.update(k=o.zeros((cap, R + P), "int8", device), ks=o.zeros((cap, n_groups(R, P)), "float16", device) + 1, n=0, _q8=(int(R), int(P)))


def quant(x, R: int, P: int):
    """x [T, R + P] (any float dtype) -> (codes int8 [T, R + P], scales fp16 [T, NG])"""
    o, codes, scales = ops_of(x), [], []
    x = o.cast(x, "float32")
    for a, b in _bounds(R, P):
        seg = x[:, a:b]
        s16 = o.cast(o.clamp_min(o.amax(abs(seg), 1) / CODE_MAX, 1e-8), "float16")
        scales.append(s16)
        codes.append(o.cast(o.clip(o.xp.round(seg / o.cast(s16, "float32")[:, None]), -CODE_MAX, CODE_MAX), "int8"))
    return o.concat(codes, 1), o.stack(scales, 1)


def dequant(codes, scales, R: int, P: int, dtype="float16"):
    o = ops_of(codes)
    return o.concat([o.cast(o.cast(codes[:, a:b], "float32") * o.cast(scales[:, g], "float32")[:, None], dtype) for g, (a, b) in enumerate(_bounds(R, P))], 1)


def ensure(state: dict, need: int, cap=None) -> None:
    """rows >= need in BOTH the codes and the scales (the buffers are sized for the served context at allocation; this covers a state that
    outgrew it, and re-pairs a store whose codes were grown without their scales)"""
    k, ks = state["k"], state["ks"]
    have = min(k.shape[0], ks.shape[0])                               # codes and scales grow together: the shorter one bounds the store
    if have >= need and k.shape[0] == ks.shape[0]:
        return
    o, new, n = ops_of(k), doubled(have, need, cap), min(int(state["n"]), have)
    state["k"], state["ks"] = regrown(o, k, new, n), regrown(o, ks, new, n, fill=1)


def write(state: dict, rows, p0: int) -> None:
    """quantise `rows` [T, R+P] (already roped) into positions [p0, p0 + T)"""
    o = ops_of(rows)
    for key, x in zip(("k", "ks"), quant(rows, *state["_q8"])):
        state[key] = o.slice_update(state[key], x, p0, 0)


def view(state: dict, n: int, dtype="float16", extra: int = 0):
    """fp16 copy of rows [0, n) with `extra` spare rows behind them (a transient, one layer at a time)"""
    R, P = state["_q8"]
    o, step = ops_of(state["k"]), 1 << 16
    out = o.empty((n + extra, R + P), dtype, state["k"])
    for a in range(0, n, step):
        b = min(n, a + step)
        out = o.slice_update(out, dequant(state["k"][a:b], state["ks"][a:b], R, P, dtype), a, 0)
    return out


def shadow(state: dict, T: int, dtype) -> dict:
    """a transient 16-bit state holding the q8 rows, for a call of T rows no q8 kernel serves: exactly n + T rows, so that call never reallocates"""
    n = int(state["n"])
    return {"k": view(state, n, dtype, T), "n": n}


def fold(state: dict, sh: dict) -> None:
    """the rows a call appended to the shadow go back into the q8 store"""
    n, n2 = int(state["n"]), int(sh["n"])
    ensure(state, n2, state.get("max_ctx") and state["max_ctx"] + 16)
    write(state, sh["k"][n:n2], n)
    state["n"] = n2
