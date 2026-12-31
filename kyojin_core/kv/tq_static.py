# SPDX-License-Identifier: MIT
"""TurboQuant (TQ) static KV store for the torch GQA attentions (CUDA / ROCm): the shared format of kyojin_core/kv/tq_format.py
(docs/TQ_COMMON.md) behind the common Backend ops kv_tq_write / attn_tq_decode, the same ones MLX implements.

Config (read when a state is first allocated): KYOJIN_TQ = "kbits:vbits:sink:window" (e.g. 6:6:4:256; unset / 0 / off = off), the MLX knob.
margin(): 80 fp16 ring rows kept beyond the window (>= the verify rows - 1).

State (one sequence, positions [0, n)):
    tq_kw / tq_vw  int32 [1, n_kv, cap, D/32*bits]  pool words, EVERY position (rows layout, rotated domain)
    tq_ks / tq_vs  fp16  [1, n_kv, cap]             pool scales
    tq_sk / tq_sv  fp16  [1, n_kv, sink, D]         rotated fp16 rows of positions [0, sink)
    tq_rk / tq_rv  fp16  [1, n_kv, NRm, D]          circular fp16 ring, slot p % NRm = position p (NRm = window + margin; 0 when window == 0)
    tq_hi          host int: the ring holds positions [tq_hi - NRm, tq_hi)
    _tqfmt         (kbits, vbits, sink, window, NRm)
    n              live rows (written by the caller)
Decode / verify (T <= 8): attn_tq_decode over (pool, sink, linear ring view). Prefill: past keys assembled in the rotated domain (pool dequant, fp16
sink, fp16 ring for the last `window` positions), new rows fp16, causal SDPA, output rotated back. The host `length` makes the decode step
non-capturable: a backend with a TQ store runs eager (capture_safe() False).
A rewind (spec verify, prefix reuse) only moves n back; ring slots overwritten past it are refilled from the pool on the next call (rows older
than the window, never read at fp16 when the rewind is <= margin rows)."""
from __future__ import annotations

import importlib

from kyojin_core.backends import caps
from kyojin_core.engine import tq_store as S
from kyojin_core.kv.contract import KVPoolCaps
from . import tq_format as F
from .live import PAGE, page_ceil

KV_CAPS = KVPoolCaps(paged=False, packed=True, light_rewind=True)

CHUNK_MIN = 16384                       # past length above which the prefill goes chunked (the one-shot path dequants the whole past to fp16)
CHUNK_BYTES = 32 << 20                  # fp16 scratch budget of one past-key chunk (K and V each)

_RESERVE = 0
_LOGGED = False

def config():
    """(kbits, vbits, sink, window) from KYOJIN_TQ, or None (off)"""
    return F.parse_config()


def margin() -> int:
    return 80


def supported(n_head: int, n_kv: int, head_dim: int, cfg) -> bool:
    return (cfg is not None and n_kv > 0 and n_head % n_kv == 0 and F.supported(head_dim, cfg[0]) and F.supported(head_dim, cfg[1])
            and (n_head // n_kv) <= 16)   # rows per call (group * T) are capped at 64 by the kernels (smem): see attend()


def is_tq(state) -> bool:
    return isinstance(state, dict) and "_tqfmt" in state


def reserve_rows(n: int) -> None:
    """rows every new TQ store is sized for at least (the served --ctx of a single-session pool): the pool is allocated once, `_grow` (old + new alive: ~2.5x
    the pool) never fires inside the served context"""
    global _RESERVE
    _RESERVE = max(0, int(n))


def initial_cap(need: int) -> int:
    from kyojin_core.kv.live import live_cap
    if _RESERVE and int(need) <= _RESERVE:
        return page_ceil(max(_RESERVE, 1))                                        # exact served ctx: the 12.5% grow slack would cost ~1 GiB at 480K
    return live_cap(max(int(need), _RESERVE), 0)


def dev_enabled(head_dim: int = F.SUPPORTED_DIMS[0], kbits: int | None = None, vbits: int | None = None) -> bool:
    """the native TQ kernels take these code widths (default: the configured ones): decode / verify rows run on device positions and can be captured"""
    if kbits is None:
        kbits, vbits = (config() or (4, 4))[:2]
    return importlib.import_module("kyojin_core.backends.torch_kv.tq_attn").widths_ok(head_dim, kbits, vbits)


try:                                                             # spec verify rewind / reset: move n back (the ring is repaired on the next call)
    from kyojin_core.spec.state_iface import CounterKV, register as _register_kind

    class TqKV(CounterKV):
        name = "tq_kv"
        caps = KV_CAPS

        def matches(self, state):
            return is_tq(state)

    _register_kind(TqKV())
except ImportError:
    pass


def _kit():
    return importlib.import_module("kyojin_core.backends.torch_kv.tq_static").KIT


def alloc(state: dict, cap: int, n_kv: int, head_dim: int, cfg, dev) -> None:
    global _LOGGED
    k, (kb, vb, sink, window) = _kit(), cfg
    cap = page_ceil(max(cap, 1))
    S.circular_alloc(k, state, cap=cap, n_kv=n_kv, head_dim=head_dim, cfg=cfg, margin=margin(), like=dev)
    if not _LOGGED:
        _LOGGED = True
        print(f"[kyojin] TurboQuant KV active: k{kb}/v{vb} sink={sink} window={window} n_kv={n_kv} D={head_dim} cap={cap}", flush=True)
    k.warm(head_dim, (kb, vb), dev)


def _grow(state: dict, need: int) -> None:
    k = _kit()
    S.grow(k.o, k, state, need, page_ceil)


def _ring_fix(state: dict, n: int) -> None:
    k = _kit()
    S.ring_fix(k.o, k, state, n, state["tq_hi"])
    state["tq_hi"] = n


def _write(state: dict, kr, vr, n0: int) -> None:
    k = _kit()
    S.write(k.o, k, state, kr, vr, n0)


def _write_dev(state: dict, kr, vr, p) -> None:
    k = _kit()
    S.write_at(k.o, k, state, kr, vr, p)


def _ring_linear(state: dict, L: int):
    k = _kit()
    return S.ring_linear(k.o, k, state, L)


def _past(state: dict, n0: int, which: str, a: int = 0, b: int | None = None):
    k = _kit()
    return S.past(k.o, k, state, n0, which, a, b)


def _rot(k_new, v_new, n_kv: int, D: int, R=None):
    """raw k / v rows [T, n_kv * D] -> fp32 rotated [n_kv, T, D]"""
    k = _kit()
    return tuple(S.rotated(k.o, k, x, n_kv, D) for x in (k_new, v_new))


def attend(state: dict, q, k_new, v_new, n0: int, *, n_head: int, n_kv: int, head_dim: int, op, scale: float | None = None, pos=None, bias=None, bias_pf=None):
    """engine/tq_store.circular_attend. `op` = Backend.attn_tq_decode. bias = (tab [T, n_head, ext] fp32 | None, sinks [T, n_head] fp32 | None, ext) =
    Inkling rel-bias + sink logit on the device decode / verify path (needs window >= ext); bias_pf(qr, K, V, n0) -> fp16 [n_head, T, D] = the backend's
    relbias prefill kernel for T > 8 rows (rotated domain)."""
    k = _kit()
    return S.circular_attend(k.o, k, state, q, k_new, v_new, n0, n_head=n_head, n_kv=n_kv, head_dim=head_dim, op=op, scale=scale, pos=pos,
                             bias=bias, bias_pf=bias_pf, page=PAGE, page_ceil=page_ceil, chunk_min=CHUNK_MIN, chunk_bytes=CHUNK_BYTES)


def sparse_ok(allow, T: int) -> bool:
    return T <= 8 and S.sparse_parts(_kit().o, allow, T) is not None


def attend_sparse(state: dict, q, k_new, v_new, n0: int, allow, *, n_head: int, n_kv: int, head_dim: int, scale: float | None = None):
    k = _kit()
    return S.circular_attend_blocks(k.o, k, state, q, k_new, v_new, n0, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, scale=scale,
                                    page_ceil=page_ceil)


def attend_masked_prefill(state: dict, q, k_new, v_new, n0: int, allow, *, n_head: int, n_kv: int, head_dim: int, scale: float | None = None):
    k = _kit()
    return S.circular_attend_masked(k.o, k, state, q, k_new, v_new, n0, allow, n_head=n_head, n_kv=n_kv, head_dim=head_dim, scale=scale,
                                    page=PAGE, page_ceil=page_ceil, chunk_bytes=CHUNK_BYTES)
