# SPDX-License-Identifier: MIT
"""The decode rows of a key-indexed attention in few launches, CUDA and ROCm: ext/csrc/key_attn.cu (a launch takes a table of 8, a call up to TABLES of them). `rank`: the new index keys written, every key scored, the
top-K ids. `attend`: the new K / V rows written, the selected keys read in place. The rows may belong to several sessions: one table entry per row."""
from __future__ import annotations

import ctypes

import torch

from kyojin_core.backends import caps
from kyojin_core.backends.rocm.kernels import bind, launch

_LIB: list = []
_HIP = torch.version.hip is not None
_P, _L = ctypes.c_void_p, ctypes.c_longlong
TABLES = 8              # tables of rows a `rank` / `attend` call is cut into at most: 64 rows (16 sessions of a 4-row verify pass); longer slices take the callers' prompt routes

ONE_SESSION = 16        # rows of one session `rank` / `attend` take; more of one session are a prompt slice, which keeps the prompt routes


class _ScoreSet(ctypes.Structure):
    _fields_ = [("k32", _P), ("k16", _P), ("ipos", _P), ("slot", _L), ("back", _L), ("r0", ctypes.c_int), ("rows", ctypes.c_int)]


class _AttnRow(ctypes.Structure):
    _fields_ = [("k", _P), ("v", _P), ("ids", _P), ("sn", _L), ("sh", _L)]


def lib():
    """(library, its limits: rows, index heads x width, head width, selected keys, keys per block, keys of a store and head width for a prompt slice); None when it cannot be built here"""
    if not _LIB:
        try:
            from kyojin_core.ext.build import lib_so_path
            so = ctypes.CDLL(lib_so_path("rocm", "libkey_attn.so") if getattr(torch.version, "hip", None) else lib_so_path("cuda", "libkey_attn_cuda.so"))
            bind(so, ka_limit="I", ka_score_launch="PIPPPPPIIIP", ka_attend_launch="PIIPPPPFIIIIPPPPP", ka_ids_launch="PPPPIIIP",
                 ka_prompt_launch="PPPLLPPPFIIIIIP",
                 ka_score_slots_launch="PPIIPPPPPIIIP", ka_attend_slots_launch="PPPIPIIPPPPFIIIIPPPPP")
            _LIB.append((so, [so.ka_limit(i) for i in range(7)]))
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] key-indexed attention rows unavailable ({type(e).__name__}: {str(e)[:160]}): one launch per operation", flush=True)
            _LIB.append(None)
    return _LIB[0]


def _table(kind, rows):
    return (kind * len(rows))(*[kind(*r) for r in rows])


def _fp16(*ts):
    return all(t.dtype == torch.float16 for t in ts)


def _width(d: int, most: int) -> bool:
    """a width the kernels are compiled for"""
    return 32 <= d <= most and d & (d - 1) == 0


def ranks(q, pos) -> bool:
    """q [R, H, d] are rows `rank` takes"""
    from kyojin_core.ext import portable_glue as _pg
    if not (caps.on_accel(q) and torch.is_tensor(pos) and caps.on_accel(pos) and pos.dtype == torch.int64 and pos.numel() == q.shape[0]) or lib() is None:
        return False
    rows, elems, width = lib()[1][:3]
    return q.shape[0] <= TABLES * rows and q.shape[1] * q.shape[2] <= elems and _width(q.shape[2], width) and _pg.LAUNCH.has("tok_topk")


def score_sets(rows, most: int):
    """rows of `rank` -> (keys, copy, positions, slot, back, first row, rows) of each run of rows at consecutive slots of one buffer, at most `most` long: a run reads its keys once.
    Slot -1: the run starts at the device position of its first row, the rows after it (`back` counts them) follow"""
    out = []
    for r, (a, b, p, s, back) in enumerate(rows):
        if out:
            a0, k0, _, s0, b0, _, n = out[-1]
            if a is a0 and b is k0 and back == b0 + n and n < most and (s == s0 + n if s0 >= 0 else s == s0):
                out[-1][-1] += 1
                continue
        out.append([a, b, p, s, back, r, 1])
    return out


def rank(q, k, w, pos, rows, N: int, K: int):
    """q [R, H, d], k [R, d], w [R, H] fp32; rows: (keys fp32, keys fp16 (either may be None; both: a mirrored store), positions or None, slot of the row's key or -1 = pos[row], new rows of the
    same buffer before it) -> int32 [R, K] ids of the best keys at or before the row's own, ascending, -1 = none"""
    from kyojin_core.ext import portable_glue as _pg
    return _pg.try_portable_tok_topk(score(q, k, w, pos, rows, N), K)


def score(q, k, w, pos, rows, N: int):
    """`rank`'s first launch: the rows' keys written at their slots, every row scored over N keys -> fp32 [R, N]"""
    R, H, d = q.shape
    ptr = lambda t: None if t is None else t.data_ptr()
    sc = torch.empty((R, N), dtype=torch.float32, device=q.device)
    q, w, k, pos = (t.contiguous() for t in (q.float(), w.float(), k.float(), pos.reshape(-1)))
    so, lim = lib()
    sets = score_sets(rows, lim[1] // (H * d))
    for i in range(0, len(sets), lim[0]):
        # a set names its rows of the whole q / w / k / pos / out (and reads new keys of rows before it from k): the tensors are never cut
        part = sets[i:i + lim[0]]
        launch(so.ka_score_launch, _table(_ScoreSet, [(ptr(a), ptr(b), ptr(p), *at) for a, b, p, *at in part]), len(part), q, w, k, pos, sc, H, d, N)
    return sc


def indexes(n_head: int, head_dim: int, K: int, rows: int) -> bool:
    """`score_slots` + a top-K of K + `attend_slots` cover an index of n_head x head_dim, `rows` rows a session"""
    from kyojin_core.ext import portable_glue as _pg
    if lib() is None:
        return False
    _, elems, width, most = lib()[1][:4]
    return rows * n_head * head_dim <= elems and _width(head_dim, width) and 0 < K <= most and _pg.LAUNCH.has("tok_topk")


def reads(head_dim: int) -> bool:
    """a K / V head width `attend_slots` is compiled for"""
    return lib() is not None and _width(head_dim, lib()[1][2])


def score_slots(q, k, w, pos, tab, slots, N: int):
    """`score` over the slot arena: q [B * T, H, d] rows session-major, tab int64 [slots, 3] = (keys fp32, fp16 copy or 0, rows held), slots int32 [B] on the
    device (None: tab is the one row). The keys are written at pos -> fp32 [B * T, N]. No host read of a slot: one capture serves any set of sessions"""
    R, H, d = q.shape
    B = 1 if slots is None else slots.shape[0]
    sc = torch.empty((R, N), dtype=torch.float32, device=q.device)
    q, w, k, pos = (t.contiguous() for t in (q.float(), w.float(), k.float(), pos.reshape(-1)))
    launch(lib()[0].ka_score_slots_launch, tab, slots, B, R // B, q, w, k, pos, sc, H, d, N)
    return sc


def attend_slots(q, ids, pad, tab, slots, scale: float, *, n_kv: int, new, pos):
    """`attend` over the slot arena: the store of row r is the address row of slot slots[r // (R / B)] (tab int64 [slots, 3] = K, V in elements from `pad`,
    cap); ids int32 [R, K]; new = (k, v) written at pos"""
    R, Hq, D = q.shape
    K, C = ids.shape[1], -(-ids.shape[1] // lib()[1][4])
    f = lambda *s: torch.empty(s, dtype=torch.float32, device=q.device)
    dt = q.dtype if q.dtype in (torch.float16, torch.float32) else torch.float32
    q, kn, vn = (t.to(dt).contiguous() for t in (q, *new))
    out = torch.empty((R, Hq, D), dtype=dt, device=q.device)
    at = pos.reshape(-1).to(torch.int64).contiguous()
    pm, pl, pv = f(R, Hq, C), f(R, Hq, C), f(R, Hq, C, D)
    launch(lib()[0].ka_attend_slots_launch, pad, tab, slots, R // (1 if slots is None else slots.shape[0]), ids.contiguous(), R, int(dt == torch.float32), q, kn, vn, at,
           float(scale), n_kv, Hq // n_kv, D, K, pm, pl, pv, out)
    return out


def attends(q, keys, values, K: int) -> bool:
    """rows q [R, Hq, D] over the stores keys[r] / values[r] ([.., D], fp16, one layout) with K selected keys"""
    if not caps.on_accel(q) or lib() is None or not _fp16(*keys, *values):
        return False
    rows, _, width, most = lib()[1][:4]
    return (q.shape[0] <= TABLES * rows and _width(q.shape[2], width) and 0 < K <= most
            and all(k.stride(-1) == 1 and k.shape == v.shape and k.stride() == v.stride() for k, v in zip(keys, values)))


def attend(q, ids, stores, scale: float, *, n_kv: int, new=None, pos=None):
    """q [R, Hq, D]; ids: int32 [K] of each row (-1 = none); stores: (K, V, stride of a key, stride of a K / V head) of each row; new = (k, v) [R, n_kv * D], written at pos [R]
    -> [R, Hq, D] in q's dtype. fp32 scores, softmax and sums; a row without a key gives 0"""
    so, lim = lib()
    R, Hq, D = q.shape
    K, C = ids[0].shape[0], -(-ids[0].shape[0] // lim[4])
    f = lambda *s: torch.empty(s, dtype=torch.float32, device=q.device)
    dt = q.dtype if q.dtype in (torch.float16, torch.float32) else torch.float32
    q, kn, vn = (None if t is None else t.to(dt).contiguous() for t in (q, *(new or (None, None))))
    out = torch.empty((R, Hq, D), dtype=dt, device=q.device)
    at = pos.reshape(-1).to(torch.int64).contiguous() if new else None
    pm, pl, pv = f(R, Hq, C), f(R, Hq, C), f(R, Hq, C, D)
    for a in range(0, R, lim[0]):                     # the launch indexes its row tensors from 0: each table gets its own slice of them
        b = min(R, a + lim[0])
        cut = lambda t: None if t is None else t[a:b]
        table = _table(_AttnRow, [(k.data_ptr(), v.data_ptr(), i.data_ptr(), sn, sh) for i, (k, v, sn, sh) in zip(ids[a:b], stores[a:b])])
        launch(so.ka_attend_launch, table, b - a, int(dt == torch.float32), cut(q), cut(kn), cut(vn), cut(at), float(scale), n_kv, Hq // n_kv, D, K,
               cut(pm), cut(pl), cut(pv), cut(out))
    return out


def prompts(q, K, V, n_kv: int, N: int) -> bool:
    """q [T, Hq, D] is a prompt slice `prompt` takes over the stores K / V [n_kv, cap, D], N keys written"""
    if not caps.on_accel(q) or _HIP or lib() is None or not _fp16(K, V):
        return False
    return (q.shape[2] >= 64 and _width(q.shape[2], lib()[1][6]) and q.shape[1] % n_kv == 0 and q.shape[0] < 65536
            and K.stride() == V.stride() and K.stride(-1) == 1 and K.stride(0) % 8 == 0 and K.stride(1) % 8 == 0 and K.data_ptr() % 16 == 0 and V.data_ptr() % 16 == 0)


def sorts(idx, N: int) -> bool:
    """`sorted_ids` takes a store of N keys (its bitmap); past it gqa_token_gather.sorted_rows sorts with torch"""
    return caps.on_accel(idx) and lib() is not None and N <= lib()[1][5]


def listed(ids):
    """`sorted_ids` of ids already in that order (KeyAllow.ids: ascending, then -1)"""
    return ids.clamp(min=0).contiguous(), (ids >= 0).sum(1, dtype=torch.int32)


def sorted_ids(idx, valid, N: int):
    """idx [T, K] key ids, valid [T, K] bool -> (int32 [T, K] ascending, 0 past the count; int32 [T] counts)"""
    T, K = idx.shape
    ids, cnt = (torch.empty(s, dtype=torch.int32, device=idx.device) for s in ((T, K), (T,)))
    launch(lib()[0].ka_ids_launch, idx.to(torch.int64).contiguous(), valid.contiguous(), ids, cnt, T, K, N)
    return ids, cnt


def prompt(q, K, V, allow, N: int, scale: float):
    """q [T, Hq, D] over the Ksel keys a row of `allow` (KeyAllow) of the fp16 stores K / V [n_kv, cap, D] -> [T, Hq, D] fp16. fp32 scores and sums, weights in two fp16 parts"""
    T, Hq, D = q.shape
    from kyojin_core.backends.rocm.kernels.gqa_token_gather import sorted_rows
    ids, cnt = sorted_rows(allow.idx, allow.valid, N) if allow.ids is None else listed(allow.ids)
    out = torch.empty((T, Hq, D), dtype=torch.float16, device=q.device)
    launch(lib()[0].ka_prompt_launch, q.half().contiguous(), K, V, K.stride(1), K.stride(0), ids, cnt, out, float(scale), K.shape[0], Hq // K.shape[0], D, ids.shape[1], T)
    return out
