"""hc_hybrid family weights from OUR EXL3 pack (converter layout, CONVERT_ERNIE.md): same canonical names as `HcHybridWeights`, so the hc_hybrid graph runs unchanged.

Binding is by WEIGHT FORMAT, never by model: a linear is "quantised" iff `<hf key minus .weight>.trellis` exists in the pack (parts trellis / suh / svh / mul1|mcg).
Backend-specific helpers are resolved via the backend's `weight_binding()` and
the weight binding (`weights/binding.py`)."""
from __future__ import annotations

import glob
import os

from . import fastload, loadcache
from .fastload import load_workers  # noqa: F401
from .ggml_dequant import bf16_to_f32
from .safetensors import read_header
from .hc_hybrid_hf import HcHybridSource, HcHybridWeights, _lp, binding_of, legacy_name  # noqa: F401
from .binding import DTYPE_NAMES

PARTS = ("trellis", "suh", "svh", "mul1", "mcg")


class PackSource(HcHybridSource):
    """a directory of pack shards (*.safetensors, no index file needed): key -> shard map built from the headers"""

    def __init__(self, path, fw):
        from safetensors import safe_open
        self.fw = fw
        self.dir = os.path.expanduser(path)
        self.map = {}
        for f in sorted(glob.glob(os.path.join(self.dir, "*.safetensors"))):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    self.map[k] = os.path.basename(f)
        self._open = {}

    def raw(self, k, clone=True):
        """tensor `k` copied out of its shard; only the LAST shard stays mapped, older ones are closed and their page cache dropped."""
        from safetensors import safe_open
        sh = self.map[k]
        t = fastload.read_tensor(self.fw.ops, os.path.join(self.dir, sh), k)
        if t is not None:
            return t
        if sh not in self._open:
            for old in list(self._open):
                del self._open[old]
                self._drop(old)
            self._open[sh] = safe_open(os.path.join(self.dir, sh), "pt")
        t = self._open[sh].get_tensor(k)
        return t.clone() if clone else t

    def _drop(self, sh):
        fastload.drop_cache(os.path.join(self.dir, sh))

    def is_quant(self, stem):
        return stem + ".trellis" in self.map

    def parts(self, stem, device="cpu"):
        return {p: fastload.to_device(self.fw.ops, self.raw(f"{stem}.{p}", clone=False), device) for p in PARTS if f"{stem}.{p}" in self.map}

    def parts_many(self, stems, device="cpu", workers=None):
        """`parts(stem, device)` for every stem, read by the core threaded reader (fastload.read_tensor_groups); same tensors, same order"""
        groups = [[f"{stem}.{p}" for p in PARTS if f"{stem}.{p}" in self.map] for stem in stems]
        res = fastload.read_tensor_groups(self.fw.ops, self.dir, self.map, groups, device, workers)
        return [{k.rsplit(".", 1)[1]: v for k, v in r.items()} for r in res]


_ST = {
    "F32": "<f4", "F16": "<f2", "BF16": "<u2", "F64": "<f8",
    "I8": "|i1", "I16": "<i2", "I32": "<i4", "I64": "<i8",
    "U8": "|u1", "U16": "|u2", "U32": "<u4", "U64": "<u8",
    "F8_E4M3": "|u1", "F8_E5M2": "|u1", "F8_E8M0": "|u1", "BOOL": "|b1",
}


class _NpT:
    """a stored tensor as numpy (no torch): the three calls the hc_hybrid loaders make on a raw tensor"""

    def __init__(self, a, dt):
        self.a, self.dt = a, dt

    def float(self):
        import numpy as np
        if self.dt == "BF16":
            return _NpT(bf16_to_f32(self.a), "F32")
        if self.dt == "F8_E4M3":
            raise TypeError("fp8 tensor has no float(): use PackSource.fp8")
        return _NpT(self.a.astype(np.float32), "F32")

    def numpy(self):
        return self.a


_NOCACHE = True  # F_NOCACHE pread; False = the memmap path


class Exl3ExpertMat:
    _census_role = "experts"
    fmt = "exl3"

    def __init__(self, W, P, w, n_in):
        self.W, self.P, self.w, self.n_in, self.cache, self.pre = W, P, w, n_in, {}, {}
        self.pre_done = False
        self.n_experts = W.cfg["n_routed_experts"]

    def get(self, e):
        if e not in self.cache:
            if len(self.cache) >= (4096 if self.W.k1 is not None else 48):
                self.cache.pop(next(iter(self.cache)))
            if self.W.k1 is not None and not self.pre and not self.pre_done and self.W.fw.DEVICE_UPLOAD and hasattr(self.W.src, "parts_many"):
                self.pre_done = True
                self._preload()
            pre = self.pre.pop(e, None)
            self.cache[e] = self.W._lin(f"{self.P}block_sparse_moe.experts.{e}.{self.w}", parts=pre)
        return self.cache[e]

    def _preload(self):
        stems = [f"{self.P}block_sparse_moe.experts.{e}.{self.w}" for e in range(self.n_experts)]
        self.pre = dict(enumerate(self.W.src.parts_many(stems, self.W.device)))

    def mm(self, e, x):
        if self.W.k1 is not None:
            return self.get(e)(x)
        return x @ self.get(e).to(x.dtype).T


class HcHybridExl3Weights(HcHybridWeights):
    def __init__(self, path, backend="torch_ref", cfg=None, dtype=None, device="cpu", linear="dequant"):
        import json
        self.backend, self.device, self.linear = backend, device, linear
        fw = self.fw = binding_of(backend)
        self.src = fw.exl3_source(path)
        self.kernel_factory = None
        self.cfg = cfg or json.load(open(os.path.join(self.src.dir, "config.json")))
        self.ratios = self.cfg["compress_ratios"]
        self.cache, self.dtype = {}, dtype
        self.mlx_experts_mm = None
        self.bound = {}
        self.k1 = None
        self.keep_native = linear == "k1" and fw.FP8_NATIVE
        if fw.NATIVE_EXL3:
            self.linear = fw.NAME
            self.kernel_factory = linear if callable(linear) else None
        elif linear == "k1":
            from ..backends import exl3_kernels as K
            self.k1 = type("K1Owner", (), {})()
            self.linear = K.bind(self.k1, device)

    def _lin(self, stem, dt="bf16", parts=None):
        fw = self.fw
        if fw.NATIVE_EXL3:
            self.bound[stem] = f"exl3-{fw.NAME}"
            return fw.exl3_linear(self.src.parts(stem), self.kernel_factory)
        if parts is None:
            parts = self.src.parts(stem, "cpu" if not callable(self.linear) else self.device)
        tdt = fw.ops.dtype(DTYPE_NAMES[self.dtype if (dt == "bf16" and self.dtype) else dt])
        if callable(self.linear):
            nout = parts["svh"].numel()
            kin = parts["suh"].numel()
            self.bound[stem] = "exl3-kernel"
            return self.linear(parts, nout, kin, tdt, stem) if self.k1 is not None else self.linear(parts, nout, kin, tdt)
        self.bound[stem] = "exl3-dequant"
        from ..ref.exl3 import dequant_parts  # torch oracle: imported on this route only
        return fw.ops.to(dequant_parts(fw.ops, parts).to(tdt), self.device)

    def _f8(self, k, dt="bf16"):
        stem = k[:-len(".weight")] if k.endswith(".weight") else k
        if self.src.is_quant(stem):
            return self._lin(stem, dt)
        try:
            return self._to_dev(super()._f8(k, dt))
        except KeyError:
            return self._t(k, dt)

    def _t(self, k, dt="bf16"):
        stem = k[:-len(".weight")] if k.endswith(".weight") else k
        if self.src.is_quant(stem):
            return self._lin(stem, dt)
        if self.fw.DEVICE_UPLOAD and str(self.device) != "cpu" and k in self.src.map:
            return self._t_dev(k, dt)
        return self._to_dev(super()._t(k, dt))

    def _t_dev(self, k, dt):
        """stored tensor -> device in its STORED width, widened there to f32 and cast to the working dtype."""
        if dt == "bf16" and self.dtype:
            dt = self.dtype
        o = self.fw.ops
        return fastload.widen(o, fastload.to_device(o, self.src.raw(k, clone=False), self.device), o.dtype(DTYPE_NAMES[dt]))

    def _to_dev(self, t):
        if not hasattr(t, "to"):
            return t
        sc = getattr(t, "fp8_scale", None)
        t = self.fw.ops.to(t, self.device)
        if sc is not None:
            t.fp8_scale = self.fw.ops.to(sc, self.device)
        return t

    def _moe_stack(self, name):
        """(layer, its pack prefix) of a routed expert stack name, else None"""
        if not name.endswith((".moe.w1", ".moe.w2", ".moe.w3")):
            return None
        L, n = int(name.split(".")[1]), len(self.ratios)
        return L, _lp(L) if L < n else f"model.mtp.{L - n}."

    def _resolve(self, name):
        name = legacy_name(name, len(self.ratios))
        if stack := self._moe_stack(name):
            (L, P), fw = stack, self.fw
            if fw.NATIVE_EXL3 and self.src.is_quant(f"{P}block_sparse_moe.experts.0.{name[-2:]}"):
                key = f"layers.{L}.moe.exl3"
                if key not in self.cache:
                    ne = self.cfg["n_routed_experts"]
                    we = [(w, e) for w in ("w1", "w3", "w2") for e in range(ne)]
                    stems = [f"{P}block_sparse_moe.experts.{e}.{w}" for w, e in we]
                    nt = fastload.MLX_READ_THREADS
                    got = self.src.parts_many(stems, nt) if hasattr(self.src, "parts_many") else [self.src.parts(s) for s in stems]
                    per = {w: {} for w in ("w1", "w3", "w2")}
                    for (w, e), pr in zip(we, got):
                        per[w][e] = pr
                    self.cache[key] = fw.exl3_experts(per, self.cfg["activation_situ_beta"], self.cfg["activation_situ_linear_beta"], self.mlx_experts_mm)
                self.bound[key] = f"exl3-{fw.NAME}"
                return self.cache[key]
            if self.src.is_quant(f"{P}block_sparse_moe.experts.0.{name[-2:]}"):
                return Exl3ExpertMat(self, P, name[-2:], self.cfg["moe_intermediate_size"])
        r = super()._resolve(name)
        return self._to_dev(r)


class HcHybridFormatProbe(HcHybridExl3Weights):
    """headers only: core weight name -> stored format ("exl3" | "bf16"), through the same name resolver as the loader."""

    def __init__(self, path, cfg=None):
        super().__init__(path, cfg=cfg, dtype="bf16", device="cpu", linear="dequant")

    def _f8(self, k, dt="bf16"):
        return "exl3" if self.src.is_quant(k[:-len(".weight")] if k.endswith(".weight") else k) else "bf16"

    _t = _f8

    def _resolve(self, name):
        name = legacy_name(name, len(self.ratios))
        if stack := self._moe_stack(name):
            return "exl3" if self.src.is_quant(f"{stack[1]}block_sparse_moe.experts.0.{name[-2:]}") else "bf16"
        try:
            r = HcHybridWeights._resolve(self, name)
        except Exception:
            return "bf16"
        return r if isinstance(r, str) else "bf16"

    def fmt_of(self, name):
        return self._resolve(name)


class NpPackSource(HcHybridSource):
    """PackSource without torch / safetensors: shard headers parsed by hand, tensors memory-mapped / F_NOCACHE pread (numpy)."""

    def __init__(self, path, o):
        self.o = o
        self.dir = os.path.expanduser(path)
        self.map, self.hdr, self._mm, self._fd, self._inv = {}, {}, {}, {}, {}
        for f in sorted(glob.glob(os.path.join(self.dir, "*.safetensors"))):
            with open(f, "rb") as fh:
                base, h = read_header(fh)
            for k, v in h.items():
                if k != "__metadata__":
                    self.map[k] = os.path.basename(f)
                    self.hdr[k] = (base, v)

    def is_quant(self, stem):
        return stem + ".trellis" in self.map

    def _arr(self, k):
        import numpy as np
        base, v = self.hdr[k]
        f = os.path.join(self.dir, self.map[k])
        a, b = v["data_offsets"]
        if _NOCACHE:                                 # one copy of the weights in RAM: pread through an F_NOCACHE fd, no page-cache residency
            fd = self._open(f)
            n = b - a
            buf = bytearray(n)
            mv, got = memoryview(buf), 0
            while got < n:
                r = os.preadv(fd, [mv[got:]], base + a + got)
                if r <= 0:
                    raise OSError("short read on %s" % f)
                got += r
            inv = self._inv.get(f)
            if inv is not None:
                inv[2](inv[1], base + a, n)
            return np.frombuffer(buf, dtype=np.uint8).view(np.dtype(_ST[v["dtype"]])).reshape(v["shape"]), v["dtype"]
        return self._open(f)[base + a:base + b].view(np.dtype(_ST[v["dtype"]])).reshape(v["shape"]), v["dtype"]

    def _open(self, f):
        """the shard's F_NOCACHE fd (or its memmap when _NOCACHE is off), opened once"""
        import numpy as np
        from .residency import open_nocache
        if _NOCACHE:
            fd = self._fd.get(f)
            if fd is None:
                fd = self._fd[f] = open_nocache(f)
                if loadcache.enabled() and os.path.getsize(f) > 0:
                    import mmap
                    mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                    self._inv[f] = (mm, np.frombuffer(mm, np.uint8, count=1).__array_interface__["data"][0], loadcache.drop)
            return fd
        if f not in self._mm:
            self._mm[f] = np.memmap(f, dtype=np.uint8, mode="r")
        return self._mm[f]

    def _read_many(self, keys, workers):
        """[self._arr(k)[0] for k in keys], the preads on `workers` threads (a generator, in order)."""
        for f in dict.fromkeys(os.path.join(self.dir, self.map[k]) for k in keys):
            self._open(f)
        yield from fastload.map_ordered(lambda k: self._arr(k)[0], keys, workers)

    def parts(self, stem, device="cpu"):
        return {p: self.o.put(self._arr(f"{stem}.{p}")[0]) for p in PARTS if f"{stem}.{p}" in self.map}

    def parts_many(self, stems, workers):
        """[self.parts(s) for s in stems] with the file reads on `workers` threads; the array copies stay on the calling thread, in order"""
        keys = [[f"{s}.{p}" for p in PARTS if f"{s}.{p}" in self.map] for s in stems]
        it = self._read_many([k for ks in keys for k in ks], workers)
        return [{k.rsplit(".", 1)[1]: self.o.put(next(it)) for k in ks} for ks in keys]

    def raw(self, k):
        return _NpT(*self._arr(k))

    def u8(self, k):
        import numpy as np
        return np.ascontiguousarray(self._arr(k)[0]).view(np.uint8)
