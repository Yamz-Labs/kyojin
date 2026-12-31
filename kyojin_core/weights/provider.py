# SPDX-License-Identifier: MIT
"""THE name -> weight object pipeline of the array backends: cache / aliases -> input-column order -> format routes
(`pack_descriptor.routes`) -> names the source does not store. A provider is this body plus its `_route_<route>` methods:
`array_bind.GgufArrays` / `PackedArrays` (arrays the graph runners read) and `pack_bind` (kernel objects)."""
from __future__ import annotations

import numpy as np

from . import gguf_common as _gt
from . import pack_ops as P
from .pack_descriptor import ROUTES, dispatch


class InPermLinear:
    """a bound linear whose stored input columns are permuted: y = inner(x[..., perm]) (one gather, as V1 ForeignLinear in_perm)"""

    def __init__(self, o, inner, perm):
        self.o, self.inner = o, inner
        self.perm = o.put(np.asarray(perm).astype(np.int32))
        self._in_inv = o.put(np.argsort(np.asarray(perm)).astype(np.uint32))      # inner input[inv[c]] = x[c]: lets the producer (gdn_fuse) write the permuted row

    def __call__(self, x):
        return self.inner(self.o.gather(x, self.perm, -1))


class Provider:
    """`provider(name)` -> the weight object, bound once. `kit` (array_bind.ArrayKit) holds the backend primitives."""

    device = None
    binds_in_perm = False                       # True: converter column orders (tensor meta `in_perm`) are applied here

    def __init__(self, kit, ws, device=None):
        if kit is not None:                     # else the subclass carries its kit as a class attribute
            self.kit = kit
        self.ws, self.device = ws, device
        self.cache: dict = {}
        self.bound: dict[str, str] = {}         # name -> what it was bound as (load report)
        self._aliases: dict | None = None       # a dict keys the cache by the tensor's canonical name

    def __call__(self, name: str):
        return P.lookup(self.ws, self.cache, name, self._bind_named, self._bind_missing, self._aliases)

    def _bind_missing(self, name: str):
        """a name the source does not store: the grouped object that serves it, or None"""
        return None

    def _bind_named(self, name: str, t):
        meta = getattr(t, "meta", None)
        perm = meta.get("in_perm") if self.binds_in_perm and isinstance(meta, dict) else None
        if perm is None:                        # converter column order (weights/gguf_foreign): W_hf x = W_stored x[..., perm]
            return self._finish(self._bind(name, t))
        val = self._apply_in_perm(name, t, self._bind_unpermuted(name, t), perm)
        self.bound[name] = str(self.bound.get(name, "")) + "+in_perm"
        return self._finish(val)

    def _bind_unpermuted(self, name: str, t):
        return self._bind(name, t)

    def _finish(self, val):
        return val

    def _apply_in_perm(self, name: str, t, val, perm):
        """dense [out, in]: the columns go back to the HF order once (exact, V1 dense path); anything else: gather the activation"""
        if not self.kit.o.is_tensor(val):
            return InPermLinear(self.kit.o, val, perm)
        if val.ndim != 2 or int(val.shape[1]) != len(perm):
            raise ValueError(f"{name}: in_perm of {len(perm)} on a dense weight of shape {tuple(val.shape)}: only a 2-D linear weight is bound permuted")
        return self.kit.permute_cols(val, perm)

    # ---- format dispatch ------------------------------------------------------------------------------------------------------------------
    def _bind(self, name: str, t):
        handlers = self.__dict__.get("_handlers")
        if handlers is None:
            handlers = self._handlers = {r: h for r in ROUTES if (h := getattr(self, "_route_" + r, None)) is not None}
        v = dispatch(self.ws, name, t, handlers, _gt.BIG_TABLE_ROWS)
        return self._unserved(name, t) if v is None else v

    def _unserved(self, name: str, t):
        raise NotImplementedError(f"{type(self).__name__}: no binder for format {t.fmt!r} on {name} (source kind={getattr(self.ws, 'kind', None)!r})")

    def _read(self, t):
        """the stored bytes of a tensor on the host"""
        return t.view()

    def _route_modelopt(self, name: str, t):
        return self.kit.modelopt(self.ws, name, t, self.device, read=self._read)
