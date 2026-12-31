"""Generic loop block: a looped core (layers [core_start, core_end) run `passes` times with shared weights) laid out as applied
layers, plus the LoopCD-Hidden decoding option. No model names here; a builder takes a LoopSchedule from its config.

Applied layer il -> physical layer phys(il):  prelude il < cs | core pass p = (il - cs) // n_core | coda il >= cs + passes * n_core.

LoopCD-Hidden (arXiv 2610.02185, training-free, 0 extra FLOP): the hidden state leaving the core after the last pass, h_R, is pushed
away from the state after the first pass, h_1: h' = h_R + omega (h_R - h_1), before the coda layers. It is what lets a looped model run
fewer passes at equal quality. OPT-IN: omega = 0 (default) adds no node and the graph is unchanged.
Options (config keys): "loop.passes" (override the trained pass count, 0 = trained),
"loop.cd_hidden" (omega, 0 = off).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LoopSchedule:
    n_phys: int                    # physical (stored) layers
    core_start: int = 0
    core_end: int = 0
    passes: int = 1

    @classmethod
    def from_applied(cls, n_app: int, core_start: int, core_end: int, passes: int) -> "LoopSchedule":
        """GGUF style: block_count already counts the applied layers (prelude + passes * core + coda)."""
        s = cls(0, int(core_start), int(core_end), int(passes))
        return cls(int(n_app) - s.n_extra, s.core_start, s.core_end, s.passes)

    @property
    def n_core(self) -> int:
        return self.core_end - self.core_start if self.passes > 1 else 0

    @property
    def n_extra(self) -> int:
        return (self.passes - 1) * self.n_core

    @property
    def n_app(self) -> int:
        return self.n_phys + self.n_extra

    @property
    def core_exit(self) -> int:
        """applied index of the first coda layer (== n_app - (n_phys - core_end) when looped)"""
        return self.core_start + self.passes * self.n_core

    def phys(self, il: int) -> int:
        if self.passes < 2 or il < self.core_start:
            return il
        if il < self.core_exit:
            return self.core_start + (il - self.core_start) % self.n_core
        return il - self.n_extra

    def pass_of(self, il: int):
        """core pass of applied layer il, None outside the looped core"""
        if not self.n_core or not (self.core_start <= il < self.core_exit):
            return None
        return (il - self.core_start) // self.n_core

    def with_passes(self, passes: int) -> "LoopSchedule":
        if not self.n_core or int(passes) < 1:
            return self
        return LoopSchedule(self.n_phys, self.core_start, self.core_end, int(passes))

    def relayout(self, per_app: list, other: "LoopSchedule") -> list:
        """per-applied-layer values laid out for `self` -> the same values laid out for `other` (same physical layers)"""
        assert len(per_app) == self.n_app and other.n_phys == self.n_phys
        by_phys = {}
        for il, v in enumerate(per_app):
            by_phys.setdefault(self.phys(il), v)
        return [by_phys[other.phys(il)] for il in range(other.n_app)]


def _opt(c: dict, key: str, cast, default):
    v = c.get(key)
    return cast(v) if v not in (None, "") else default


def loop_options(c: dict) -> tuple:
    """(passes override or 0, LoopCD-Hidden omega or 0.0); both 0 = the trained schedule, no extra node."""
    return _opt(c, "loop.passes", int, 0), _opt(c, "loop.cd_hidden", float, 0.0)
