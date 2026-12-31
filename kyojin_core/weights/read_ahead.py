# SPDX-License-Identifier: MIT
"""The host reads of the routed-expert stack sets of a pack, ahead of the bind cursor: the disk reads set j + 1 while set j is copied to the device.
One rule for every engine (MLX: weights/pack_bind; torch: graph/exl3_experts). No array library here."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from kyojin_core.engine.kv_budget import physical_ram_bytes, reclaimable_bytes

from .pack_descriptor import ahead_sets, moe_ahead_targets


class SetReadAhead:
    """read(key) -> one host dict per projection of the set, each with its packed words in "buf"; order: the keys in the order they are bound"""

    def __init__(self, read, order: list, sets: int = 2):
        self.read, self.order, self.sets, self.fut = read, order, sets, {}
        self.ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="moe-read-ahead")

    def take(self, key, bound=()) -> list:
        """the host read of `key` (from the thread when it was started there), and the start of the reads of the sets that follow it: `sets` at most,
        fewer when the memory left gets short"""
        fut = self.fut.pop(key, None)
        host = fut.result() if fut is not None else self.read(key)
        n = self.sets
        room, ram = reclaimable_bytes(), physical_ram_bytes()
        if room is not None and ram:                   # near the end of a pack that fills the machine: the sets read ahead pushed the bound weights out of memory
            one = sum(int(h["buf"].nbytes) for h in host)
            n = ahead_sets(room - one - ram // 8, one, n)      # - one: this set is about to be copied to the device
        for nxt in moe_ahead_targets(self.order, key, bound, self.fut, n):
            self.fut[nxt] = self.ex.submit(self.read, nxt)
        return host

    def close(self) -> None:
        for f in self.fut.values():
            f.cancel()
        self.fut.clear()
        self.ex.shutdown(wait=True)
