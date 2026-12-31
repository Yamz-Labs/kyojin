# SPDX-License-Identifier: MIT
"""Opt-in SSD-cold experts of quantised stacks (KYOJIN_EXPERT_OFFLOAD=1), for every backend that runs graph/packed_experts.

Every expert of a layer is one fixed-size byte record in a store file (gate_up parts, then down parts); an ExpertCache keeps the hottest records in
host memory. Per call the distinct experts of `sel` are fetched (one host sync on `sel`) and stacked in ascending expert id into a compact slab, `sel`
is remapped to slab slots (monotone, so the sort order and the slot order of a token are the resident ones) and the unchanged op runs on the slab:
bit-equal to the resident stack. A call whose distinct experts exceed the cache is split by token rows.

KYOJIN_EXPERT_OFFLOAD_DIR = directory of the record files, KYOJIN_EXPERT_OFFLOAD_GIB = cache budget per layer."""
from __future__ import annotations

import itertools
import os
import tempfile

import numpy as np

from kyojin_core.backends.common import make_env_flag
from kyojin_core.weights.expert_cache import ExpertCache, ExpertStore, write_store

ENV = "KYOJIN_EXPERT_OFFLOAD"
enabled = make_env_flag(ENV)
_DIRS: dict = {}                 # configured directory -> this process's own sub-directory (removed at exit)
_LAYER = itertools.count()


class OffloadedPair:
    """the (gate_up, down) stacks of one layer as records on disk + the cache of the hot ones"""

    def __init__(self, o, gate_up, down, path: str, budget_bytes: int, pinned=()):
        if gate_up.q is None or down.q is None or gate_up.tiles is not None or down.by_input:     # like() makes copies by output
            raise ValueError("expert offload needs stacks in the stored layout")
        self.o, self.pair, self.E = o, (gate_up.like(), down.like()), gate_up.n_expert
        arrays = [(i, k, o.host(a)) for i, st in enumerate((gate_up, down)) for k, a in st.parts().items()]
        self.layout, size = [], 0                                    # (stack, part, per-expert shape, dtype, offset, bytes)
        for i, k, a in arrays:
            self.layout.append((i, k, a.shape[1:], a.dtype, size, a[0].nbytes))
            size += a[0].nbytes
        write_store(path, (np.concatenate([np.ascontiguousarray(a[e]).reshape(-1).view(np.uint8) for *_, a in arrays]) for e in range(self.E)))
        self.cache = ExpertCache(ExpertStore(path, self.E, size), budget_bytes, pinned)

    def slab(self, ids, device) -> list:
        """[gate_up, down] stacks of the experts `ids` (ascending)"""
        recs, parts = self.cache.get_many(ids), ({}, {})
        for i, k, shape, dt, off, nb in self.layout:
            parts[i][k] = self.o.put(np.stack([recs[e][off:off + nb].view(dt).reshape(shape) for e in ids]), device)
        return [st.like((len(ids), *st.shape[1:]), **p) for st, p in zip(self.pair, parts)]

    def run(self, fn, x, sel, w, **kw):
        s = self.o.host(sel)
        ids = np.unique(s).tolist()
        if len(ids) > self.cache.capacity and s.shape[0] > 1:
            h = s.shape[0] // 2
            return self.o.concat([self.run(fn, x[:h], sel[:h], w[:h], **kw), self.run(fn, x[h:], sel[h:], w[h:], **kw)], 0)
        gate_up, down = self.slab(ids, self.o.device_of(x))
        remap = np.zeros(self.E, dtype=s.dtype)
        remap[ids] = np.arange(len(ids), dtype=s.dtype)
        kw.pop("n_expert", None)                                     # the slab holds the experts of this call only
        return fn(x, self.o.put(remap[s], self.o.device_of(x)), w, gate_up=gate_up, down=down, **kw)


def of(o, gate_up, down) -> OffloadedPair:
    """the offloaded form of a layer's stacks: written at its first call, the resident arrays dropped"""
    pair = getattr(gate_up, "offloaded", None)
    if pair is None:
        d = os.environ.get(ENV + "_DIR")
        if not d:
            raise ValueError(ENV + "_DIR must name the directory of the expert record files")
        if d not in _DIRS:
            os.makedirs(d, exist_ok=True)
            _DIRS[d] = tempfile.TemporaryDirectory(prefix="experts-", dir=d)
        path = os.path.join(_DIRS[d].name, f"{next(_LAYER)}.experts")
        pair = OffloadedPair(o, gate_up, down, path, int(float(os.environ.get(ENV + "_GIB", "1")) * (1 << 30)))
        gate_up.offloaded = pair
        for st in (gate_up, down):
            st.q = st.scales = st.biases = None
    return pair
