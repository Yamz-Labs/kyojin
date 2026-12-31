# SPDX-License-Identifier: MIT
"""EngineAPI over the MLX Stepper (backends/mlx_stepper: chunked eager prefill + one compiled T = 1 decode step on fixed-shape states), for
`python -m kyojin_core.server --device mlx`. Imported only for that device: no torch here, and mlx is imported on the engine thread only.

    eng = MlxEngine.from_pack(meta, ctx=32768); eng.start(); eng.ready.wait()

One slot. Requests queue FIFO and are served one after the other (a second session would double the state, not the speed). Greedy only (temperature 0;
any sampled request is a ValueError = HTTP 400). Stop ids are the ones the server passes to submit (the pack's EOS set; none with ignore_eos). One thread owns
every MLX call: loading the weights, warm-up, prefill, decode; the HTTP threads only read queues.

Prefix reuse. The swa_pool states (window ring + compressed pool) cannot be cut back to an arbitrary prefix: the ring has dropped
the keys before the window and finished pool entries are folded in. So the engine never trims; it reuses a state that holds EXACTLY the shared prefix:
  - snapshots: while it reads a prompt it keeps Stepper.snapshot() at the last few chunk-aligned positions before the prompt end
    (MLX arrays are immutable values and every state update rebinds a dict entry, so a shallow snapshot is exact). The prompt is always fed in pieces cut at
    absolute multiples of the chunk, so a request restored from a snapshot runs the same chunks as a fresh prefill: the same state, bit for bit.
  - continuation: when the new prompt extends everything the state has read (previous prompt + the generated tokens fed back), it reads only the rest
    (mathematically exact; the generated tokens were read by T = 1 steps, so not bit-identical to a fresh chunked prefill).
The longest of these that is a proper prefix of the new prompt wins; anything else is a full re-prefill from an empty state (cached_tokens 0)."""
from __future__ import annotations

import os
import sys
import time                                                           # noqa: F401  (the lone run's clock: the tests swap it here)

# Avoid MLX's default 50 MB command-buffer split committing a new Metal buffer on every MoE expert bank.
os.environ.setdefault("MLX_MAX_MB_PER_BUFFER", "200")

from kyojin_core.backends import mlx_memory
from kyojin_core.backends.mlx_load import (                           # noqa: F401  (re-exported)
    STEPPERS, generic_stepper_factory, hc_hybrid_exl3_stepper_factory, stepper_builder)
from kyojin_core.backends.mlx_state import _pc_ns, _rows, _snap_parts, mx_argmax    # noqa: F401  (re-exported)
from kyojin_core.engine import scheduler as _sched_mod
from kyojin_core.engine import warm as WU
from kyojin_core.engine import kv_budget as KB                                       # noqa: F401  (re-exported: tools, tests)
from kyojin_core.engine.kv_budget import CHUNK_ROW_BYTES, HEAVY_ROW_BYTES, HEAVY_WEIGHTS_FRAC, SLOT_HEADROOM_FRAC, SLOT_MARGIN_MIN  # noqa: F401
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.engine.stepper_lanes import WaveHolderMixin
from kyojin_core.engine.stepper_prefix import StepperPrefixMixin
from kyojin_core.engine.stepper_start import StepperStartMixin
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.spec.stepper_spec import EngineSpecMixin
from kyojin_core.spec.tap_prompt import TapPromptMixin

from . import mlx_meta
from .api import Sampling
from .engine import Engine, read_memory
from .mlx_lone import _Solo                                           # noqa: F401  (re-exported: tests)
from .tok import Tok                                                  # noqa: F401  (re-exported)

rt = get_runtime("mlx")


class MlxEngine(StepperStartMixin, StepperPrefixMixin, WaveHolderMixin, _sched_mod.SnapshotPrefix, _sched_mod.EngineLifecycleMixin, EngineSpecMixin, WU.StepperWarmMixin, TapPromptMixin, Engine):
    """make_stepper(): called once ON the engine thread, returns a Stepper-like object (prefill(ids) -> logits, step([tok]) -> logits, snapshot(),
    restore(snap), n, chunk). pick(logits) -> int (default: argmax of the last row)."""
    wants_stages = False
    runtime_key = "mlx"
    sampling_cls = Sampling
    rt, memory, meta, flags = rt, mlx_memory, mlx_meta, _flags
    greedy_pick = property(lambda self: mx_argmax)                     # the picker a speculative batch lane may verify with (argmax)
    thread_name = "kyojin-mlx-engine"
    company_min = 2                                                    # Engine._company: one eligible queued request is enough to batch
    live_flags = frozenset({"KYOJIN_SPEC"})                          # /admin/flags: read per request (spec_on); KYOJIN_MAC_SPEC stays load-time

    def __init__(self, make_stepper, ctx: int, log=print, warm_ids=None, pick=None, chunk: int | None = None, slots: int | None = 1,
                 cfg: dict | None = None, state_cap: int | None = None, ctx_auto: bool = False):
        from kyojin_core import device as _D
        try:
            _D.get()
        except RuntimeError:                  # no core device yet: install the MLX one (graph executor submit points use it)
            _D.install("mlx")
        self._init_stepper(make_stepper, ctx, log=log, warm_ids=warm_ids, pick=pick, chunk=chunk, slots=slots, cfg=cfg, state_cap=state_cap,
                           ctx_auto=ctx_auto)

    @staticmethod
    def _stepper_builder(model_type):                                  # engine/stepper_start.from_pack
        return stepper_builder(model_type)

    nslots = property(lambda self: self.batch_slots)                  # status 'slots': resolved after load (_configure_batch_and_pc)
    _join_rows = staticmethod(_rows)

    # ------------------------------------------------------------------ what the shared stepper engine asks of MLX
    def _prefix_ns(self) -> str:
        return _pc_ns()

    def _snap_parts(self, snap, tail=None) -> dict:
        return _snap_parts(snap, tail)

    def _has_device(self) -> bool:
        return sys.modules.get("mlx.core") is not None

    def _idle_beat(self, idle_s: float) -> None:
        """one tiny command: Metal lets go of the weights of a queue idle for about 2 s, and the next request paid 0.3 to 1.2 s to get them back"""
        if self._has_device():
            rt.materialize(rt.zeros((1,), rt.dtype("float32")) + 1)
            mlx_memory.idle_give_back(idle_s)

    def _active_bytes(self) -> int:
        return int(sys.modules["mlx.core"].get_active_memory())

    def _memory_budget(self):
        return mlx_memory.system_memory_budget(sys.modules.get("mlx.core"))

    def _read_memory(self, active_fail=None):
        return read_memory(sys.modules.get("mlx.core"), mlx_memory.plan_free_bytes, mlx_meta.CACHE_INFO.get("cache_limit_gb"), mlx_memory.cache_limit_bytes, active_fail)

    def _wave_mod(self):
        from kyojin_core.server import mlx_batch
        return mlx_batch

    def _batch_ops(self):
        from kyojin_core.backends import mlx_batch_decode
        return mlx_batch_decode
