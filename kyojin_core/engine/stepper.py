# SPDX-License-Identifier: MIT
"""Framework-neutral Stepper protocol for chunked prefill, decode, verify, rewind, and snapshot/restore.

Zero torch, mlx, or numpy imports. Backends (MLX, Torch, etc.) implement or adapt to this contract
so engine/ scheduling and speculative-decoding logic can drive any stepper uniformly.
"""
from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence, runtime_checkable

class StepperDefaults:
    """what the engines read of a stepper without asking: class defaults, set per instance by the stepper factory / the spec arm.
    A backend stepper (backends/mlx_stepper.Stepper) and every test stand-in inherits them."""
    ex = None                   # the graph executor; None = no graph (the engine cannot batch over it)
    aux = ()                    # layer outputs the stepper captures as drafter taps
    aux_rows = None             # tap rows of the last prefill pieces (when aux is set)
    rebuild = None              # () -> a fresh stepper over the same bound weights; None = this stepper cannot be rebuilt
    engine_chunk = None         # the prompt piece size the factory asks of the engine (CED layout); None = the engine's own
    drafter = None              # the armed drafter; spec_depth / spec_depth_fixed / tap_window go with it
    spec_depth = 0
    spec_depth_fixed = 0        # depth of the rounds no controller drives (0 = spec_depth)
    tap_window = 128
    prefill_ahead_ok = False    # prefill(ids, ahead=...) overlaps the next piece's host work
    half_ok = False             # prefill(ids, follow=rows of the next forward) may leave the decoder half of its last chunk to that forward (engine/ced.py)
    asked = 0                   # prompt length of the last request over this state (PrefixPolicy.reply_only)
    half_tail = 0               # what half_read is then: the rows the decoder half of a prompt chunk reads (0 = this graph has no such half)
    half_read = 0               # > 0: the last prefill did, or the state was restored from such a point: the next forward has to read more rows than this, then the state is whole
    _spec_cfg = None            # (drafter, depth, aux, capture, captured) a plain lane parked while its spec config is off

    def cut_point(self, n: int, snap=None) -> int:
        """the deepest row <= n the state (or the snapshot `snap`) can be cut back to (`cut`); 0 = it only goes on from its end"""
        return 0

    def drop_caps(self) -> None:
        """drop the recurrent-block captures a verify step left (no-op: nothing captured)"""

    def plain_run_ok(self) -> bool:
        """True when a pipelined plain stretch (launch_rows1) may run on this stepper"""
        return False


@runtime_checkable
class Stepper(Protocol):
    """Minimal framework-neutral single-sequence stepper interface."""

    @property
    def pos(self) -> int: ...

    @property
    def cap(self) -> int: ...

    @property
    def chunk(self) -> int: ...

    def prefill_rows(self, ids: Sequence[int]) -> Any: ...

    def decode_rows(self, ids: Sequence[int]) -> Any: ...

    def verify_rows(self, ids: Sequence[int]) -> Any: ...

    def rewind(self, keep: int) -> None:
        """back to `keep` rows, a position inside the last verify_rows block (its start included)"""
        ...

    def snapshot(self, light: bool = False) -> Any: ...

    def restore(self, snap: Any) -> None: ...
