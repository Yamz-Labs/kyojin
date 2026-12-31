# SPDX-License-Identifier: MIT
"""Is restoring a stored state (a host copy, a disk checkpoint) faster than reading the rows it saves? Both sides from what this process
measured; the one rule of every tier that stands beside the sessions held."""
from __future__ import annotations


class RestoreCost:
    """mixin of a tier: `stats` holds bytes_loaded / load_s of its restores; `_faster(ids, n, above)` says whether the state of ids[:n] pays"""
    read_rows_s = 0.0                    # prompt rows a second of the engine's prefill forwards (EMA), 0 = none timed yet
    READ_ROWS_MIN = 64                   # a shorter forward is mostly its fixed cost: not timed

    def note_read(self, rows: int, seconds: float) -> None:
        if rows >= self.READ_ROWS_MIN and seconds > 0:
            r = rows / seconds
            self.read_rows_s = r if not self.read_rows_s else 0.7 * self.read_rows_s + 0.3 * r

    def _pays(self, size: int, rows: int) -> bool:
        """is loading `size` bytes faster than reading `rows` rows? True while either rate is missing"""
        done, secs = self.stats["bytes_loaded"], self.stats["load_s"]
        return not (self.read_rows_s and done > 0 and secs > 0) or size * secs / done < rows / self.read_rows_s
