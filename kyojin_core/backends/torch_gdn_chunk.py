"""Long prompt chunks of a gdn layer on the chunked delta rule (graph/rec_rows chunk_rows hook): HIP WMMA op on ROCm, chunked Triton on CUDA."""
from __future__ import annotations

import torch

from kyojin_core.graph.rec_rows import put_mark, take_marks


def min_rows(dk: int, hip: bool) -> int:
    """rows from which the chunked rule on the Triton kernels beats the per-token recurrence, served layer: RTX 3090 128 rows x1.04 - 1.19 (heads of 64, 128,
    256; 96 rows x0.88 - 1.01), heads of 32 x0.81 at 128 and x1.05 at 192, 8192 rows x2.8 - 11; gfx1151 256 rows x0.80 - 1.05, 512 x1.07 - 1.58"""
    return 512 if hip else 128 if dk >= 64 else 192


def chunk_marks(mixed, dk) -> bool:
    """does the chunk op of these heads write the state at marks inside a call? (the HIP WMMA op, every 64 rows; the Triton kernels: no)"""
    if not torch.version.hip or dk != 128:
        return False
    from kyojin_core.ext.fla.hip.linattn_delta_hip import enabled
    return enabled(mixed.device)


CALL_ROWS_HIP = 2048                                                  # rows per call of the Triton kernels there: 32 heads of 64, 2048 rows 2.1 ms, 8192 in one call 16.6


def chunk_rows(mixed, state, taps, g, beta, n_k, n_v, dk, dv):
    """a long prompt chunk of a gdn layer on the chunked delta rule (ext/fla chunk_layer_rows: the HIP WMMA op on ROCm gfx11.5 for heads of 128, else the
    Triton kernels, any head size): conv + SiLU in fp32 -> 16-bit row, q / k L2-normed on their strided views, v head h on q / k head h // (n_v / n_k). -> o [T, n_v, dv], state
    advanced; None = not this path (state untouched): the per-token recurrence.
    Marks (ROCm): the op's state side-write every 64 rows of the call (<= 8 a call), tapped with the conv rows before it (rec_rows.put_mark)."""
    from kyojin_core.backends.kda_triton import conv_silu_bf16_prefill
    from kyojin_core.ext.fla import chunk_layer_rows
    T, S, hip, marks = mixed.shape[0], state["S"], bool(torch.version.hip), ()
    wmma = chunk_marks(mixed, dk)
    if wmma:
        marks = take_marks(state, mixed, 64, 8)
    elif T < min_rows(dk, hip):
        return None
    step = CALL_ROWS_HIP if hip and not wmma else T
    if mixed.stride(1) != 1:
        mixed = mixed.contiguous()
    # CUDA fp16 row: bf16 chunk inputs cost KL 4.4e-3 vs the recurrence (double the decode KL)
    y = conv_silu_bf16_prefill(mixed, state["hist"], taps, **({} if wmma else {"dtype": torch.float16}))
    row = lambda t: t.reshape(1, T, n_v).float().contiguous()
    cks = [{"s": torch.empty_like(S)[None], "chunk": rr // 64} for _, rr in marks] or None
    g, beta, kw = row(g), row(beta), dict(n_k=n_k, dk=dk, dv=dv, ckpt=cks, o_dtype=None if wmma else torch.float32)
    o = [chunk_layer_rows(y[None, a:a + step], g[:, a:a + step], beta[:, a:a + step], S, **kw) for a in range(0, T, step)]
    o = o[0] if len(o) == 1 else torch.cat(o, 1)
    for (mk, rr), ck in zip(marks, cks or ()):
        if ck.get("ok"):
            put_mark(state, mk, rr, ck["s"][0], mixed)
    state["hist"].copy_(mixed[-3:])
    return o[0]


_LAID = {}                                                            # the layout of a pass, kept for its other layers


def _lay(Ts, cuts, device):
    """slices of Ts rows, slice s cut after its rows cuts[s], end to end on the 64-row chunks of the rule: every piece starts a chunk, the three rows the conv window
    reads before it (its session's history, or the end of the piece before) stand in the padding. -> (source of each cell: a row of the pass, or sum(Ts) + 3 s + j =
    history row j of slice s; 1 / 0 for a real / an empty cell; the cells of the rows in pass order; span, ends of delta_loop; [(slice, cut, end cell)] by state slot)"""
    key = tuple(Ts), tuple(cuts), str(device)
    if key in _LAID:
        return _LAID[key]
    import numpy as np
    NT, cells, real, span, ends, saved, at = sum(Ts), [], [], [], {}, [], 0
    for s, T in enumerate(Ts):
        prev, first, a = [NT + 3 * s + j for j in range(3)], None, 0
        for b in sorted({*cuts[s], T}):
            if cells or b - a < 3:                                    # the very first piece takes its history from the conv launch itself
                pad = -(len(cells) + 3) % 64
                cells += [0] * pad + prev
                real += [0] * (pad + 3)
            first = len(cells) // 64 if first is None else first
            cells += range(at + a, at + b)
            real += [1] * (b - a)
            prev, a = cells[-3:], b
            ends[(len(cells) - 1) // 64] = len(saved)
            saved.append((s, b, len(cells)))
        span.append((first, (len(cells) - 1) // 64 + 1))
        at += T
    put = lambda x, dt: torch.from_numpy(np.asarray(x, dtype=dt)).pin_memory().to(device, non_blocking=True)
    while len(_LAID) >= 4:
        _LAID.pop(next(iter(_LAID)))
    out = _LAID[key] = (put(cells, "int64"), put(real, "float32")[:, None], put(np.flatnonzero(real), "int64"), put(span, "int32"),
                        put([ends.get(c, -1) for c in range((len(cells) - 1) // 64 + 1)], "int32"), saved)
    return out


def _takes(mixed, Ts, n_k, n_v, dk, dv) -> bool:
    return bool(torch.version.cuda) and mixed.is_cuda and sum(Ts) >= min_rows(dk, False) and dk == dv and dk <= 256 and dk % 8 == 0 and n_v % n_k == 0


def chunk_sessions(mixed, states, Ts, cuts, taps, g, beta, n_k, n_v, dk, dv):
    """chunk_rows for prompt slices of several sessions (rows session-major, Ts each), one launch a stage over all of them (_lay), every state advanced; cuts[s]: the
    rows of slice s to give the state after. -> (o [rows, n_v, dv], {(s, row): (S, hist)} of the cuts), for slices chunk_sessions.takes() accepts"""
    from kyojin_core.backends.kda_triton import conv_silu_bf16_prefill
    from kyojin_core.ext.fla import chunk_layer_sessions
    src, real, back, span, ends, saved = _lay(Ts, cuts, mixed.device)
    h = states[0]["hist"]
    m = torch.cat([mixed.to(h.dtype), *(st["hist"] for st in states)]).index_select(0, src)
    y = conv_silu_bf16_prefill(m, h, taps, dtype=torch.float16)
    grid = lambda t: (torch.cat([t, t[:1].expand(3 * len(Ts), -1)]).index_select(0, src).float() * real)[None]
    o, S = chunk_layer_sessions(y[None], grid(g), grid(beta), torch.stack([st["S"] for st in states]).float(), (span, ends, len(saved)), n_k=n_k, dk=dk, dv=dv,
                                o_dtype=torch.float32)
    marks = {}
    for i, (s, r, end) in enumerate(saved):
        if r == Ts[s]:
            states[s]["S"].copy_(S[i])
            states[s]["hist"].copy_(m[end - 3:end])
        if r in cuts[s]:
            marks[s, r] = S[i].to(states[s]["S"].dtype, copy=True), m[end - 3:end].clone()
    return o[0].index_select(0, back), marks


chunk_sessions.takes = _takes
