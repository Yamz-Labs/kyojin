"""KVWIN on the packed (quantized) static KV store: exact fp16 sink rows + a recent window next to the quantized pool.

V1 parity (1.x cache/kvwin.py), re-based on the V2 packed state (kv/qc_static.py, one sequence per state dict). The packed pool stays complete;
next to it the state owns ONE ring of fp16 K/V rows per full-attention layer: S sink rows (positions 0..S-1) and a cyclic region of
Rc = W + MAX_DRAFT rows holding the last Rc positions. Attention reads the pool for positions [S, q-W] and the ring for the sinks and
[q-W+1, q] (one more flash-decoding partial merged by the existing combine, ext/attn_fn/kvwin_triton.py), so a speculative verify of up to
MAX_DRAFT rows never evicts a live window row.

Switch: KYOJIN_KVWIN=S:W (V1: --kvwin SINK:WINDOW) with KYOJIN_KV_BITS set; unset / 0 / off = no ring (the packed store alone, bit-identical to
before). Rewinds of <= MAX_DRAFT rows in total are free (positional ring: stale rows are overwritten before they are read); a longer one or a reset
marks the ring cold: the pool alone serves the next Rc rows (the ring keeps being written), then the ring resumes.
The ring lives under state["_kvwin"] ("_ring" is the row capacity of an SWA ring). It belongs to one state: a clone forks it, a park or disk copy
leaves it out (the pool is whole), and a session restored from such a copy runs on the pool alone until its next reset (its sink rows are not there).
"""
from __future__ import annotations

import os
from typing import Any, NamedTuple

from kyojin_core.graph.ops import get_ops

MAX_DRAFT = 16            # rows one verify step writes at once (the decode kernels' q_len cap)
MAX_ROWS = 256 * 8        # sink + window upper bound (V1: PAGE_SIZE * 8)


class KVWinCfg(NamedTuple):
    S: int          # sink rows
    W: int          # window rows
    Rc: int         # cyclic rows (W + MAX_DRAFT)
    R: int          # ring rows (S + Rc)


def parse_spec(spec) -> KVWinCfg | None:
    """'S:W' -> KVWinCfg; None / '' / '0' / 'off' -> None"""
    if spec is None:
        return None
    spec = str(spec).strip().lower()
    if spec in ("", "0", "off", "false", "no"):
        return None
    try:
        s, w = spec.split(":")
        S, W = int(s), int(w)
    except ValueError:
        raise ValueError(f"KYOJIN_KVWIN / --kvwin must be 'sink:window' (e.g. 4:128), got {spec!r}")
    if S < 0 or W < 1 or S + W > MAX_ROWS:
        raise ValueError(f"KYOJIN_KVWIN={spec}: need sink >= 0 and 1 <= window, sink + window <= {MAX_ROWS}")
    return KVWinCfg(S, W, W + MAX_DRAFT, S + W + MAX_DRAFT)


def env_cfg() -> KVWinCfg | None:
    return parse_spec(os.environ.get("KYOJIN_KVWIN"))


class KVWinCtx(NamedTuple):
    """what the attention kernels need for one call: the ring state, the per-row slots, prefill: the chunk's own fp16 rows [bsz, q_len, kvh, hd]"""
    state: Any
    slots: Any
    chunk_k: Any = None
    chunk_v: Any = None

    @property
    def cfg(self) -> KVWinCfg:
        return self.state.cfg


class RingState:
    """the ring of one packed state: cfg + the fp16 arrays [1, R, n_kv, hd] (slot 0)"""
    def __init__(self, cfg: KVWinCfg, n_kv: int, head_dim: int, dev, framework: str = "torch"):
        o, shape = get_ops(framework), (1, cfg.R, n_kv, head_dim)
        self.cfg, self.slots = cfg, o.zeros((1,), "int32", dev)
        self.ov_k, self.ov_v = o.zeros(shape, "float16", dev), o.zeros(shape, "float16", dev)
        self.cold_until = 0         # host row count below which the pool alone serves (after a rewind > MAX_DRAFT / a reset)
        self.top = 0                # rows written before the small rewinds still counted against MAX_DRAFT
        self.blind = False          # the sink rows are another sequence's: off until a reset

    def fork(self, n: int) -> "RingState":
        """a ring of its own for a copy of the first n rows: the sink rows copied, the window cold until it is written again"""
        _, _, n_kv, head_dim = self.ov_k.shape
        r = RingState(self.cfg, n_kv, head_dim, self.ov_k.device)
        S = self.cfg.S
        r.ov_k[:, :S], r.ov_v[:, :S] = self.ov_k[:, :S], self.ov_v[:, :S]
        r.cold_until, r.top, r.blind = n + self.cfg.Rc, n, self.blind
        return r


def attach(state: dict, n_kv: int, head_dim: int, dev) -> None:
    """state["_kvwin"] = RingState when KYOJIN_KVWIN is on (called when a packed state is allocated)"""
    cfg = env_cfg()
    if cfg is not None and "_kvwin" not in state:
        state["_kvwin"] = RingState(cfg, n_kv, head_dim, dev)


def ctx_for(state: dict, n0: int | None, chunk_k=None, chunk_v=None) -> KVWinCtx | None:
    """the ring context of this call, None = pool alone (no ring, or the ring is cold at host row count n0)"""
    r = state.get("_kvwin")
    if r is None or r.blind or (n0 is not None and n0 < r.cold_until):
        return None
    return KVWinCtx(r, r.slots, chunk_k, chunk_v)


def note_rewind(state: dict, old_n: int, new_n: int) -> None:
    """rewinds of <= MAX_DRAFT rows in total are free; past that (or a reset) the window is stale: cold for the next Rc rows"""
    r = state.get("_kvwin")
    if r is None:
        return
    if new_n == 0:                                                  # a new sequence writes its own sink rows
        r.blind = False
    r.top = max(r.top, old_n)
    if r.top - new_n > MAX_DRAFT:
        r.cold_until, r.top = new_n + r.cfg.Rc, new_n


def lose(state: dict, n: int) -> None:
    """the pool was just given n rows the ring never saw (a restored copy): the pool alone serves until a reset"""
    r = state.get("_kvwin")
    if r is not None:
        r.blind, r.cold_until, r.top = r.cfg.S > 0, n + r.cfg.Rc, n
