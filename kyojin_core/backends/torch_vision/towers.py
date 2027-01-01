# SPDX-License-Identifier: MIT
"""Torch (cuda / rocm / cpu) leaves of the vision towers of graph/vision_towers.py, and their registration."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from kyojin_core.backends import caps
from kyojin_core.graph import vision as _V
from kyojin_core.graph import vision_towers as T
from kyojin_core.graph.ops import get_ops
from kyojin_core.vision.base import drive
from kyojin_core.vision.vit_config import KINDS, VIT_MODEL_TYPES
from kyojin_core.weights.ids.traits import ids_implying

_DTYPES = {"f64": "float64", "f32": "float32", "f16": "float16", "bf16": "bfloat16", "i64": "int64", "i32": "int32", "i16": "int16",
           "i8": "int8", "u8": "uint8", "bool": "bool"}
_VISION_FLASH: list[dict[int, int] | None] = [None]


def apply_vision_flash(env=None, torch_mod=None) -> bool:
    """ROCm arches where AOTriton flash SDPA is behind TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL: turn it on for checked vision head widths only,
    keeping flash and mem-efficient off globally so text SDPA stays bit-equal and unchecked widths stay on MATH. Only '=0' opts out."""
    import os
    env = os.environ if env is None else env
    if env.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL") == "0":
        return False
    tm = torch if torch_mod is None else torch_mod
    c = caps.current(tm)
    if not c.accel or not c.vision_flash_arches:
        return False
    try:
        arch = caps.device_arch(c, tm.cuda.get_device_properties(tm.cuda.current_device()))
    except Exception:
        return False
    if arch not in c.vision_flash_arches:
        return False
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    tm.backends.cuda.enable_flash_sdp(False)
    tm.backends.cuda.enable_mem_efficient_sdp(False)
    _VISION_FLASH[0] = dict(c.vision_flash_widths)
    return True


def vision_flash_scoped() -> bool:
    return _VISION_FLASH[0] is not None


class TorchLeaf(T.VisionLeaf):
    o = get_ops("torch")
    cos, sin = staticmethod(torch.cos), staticmethod(torch.sin)
    wrap = staticmethod(torch.from_numpy)

    @staticmethod
    def from_raw(b, fmt, shape, key):
        name = _DTYPES.get(fmt)
        if name is None:
            raise ValueError(f"{key}: dtype {fmt} not supported for a vision tower")
        return torch.from_numpy(np.array(b)).view(getattr(torch, name)).reshape(shape)      # a CPU copy (the mmap is read-only)

    def device(self, name):
        return torch.device(name)

    def host(self, a):
        return torch.from_numpy(a).to(self.dev)

    def place(self, a, dtype):
        return a.to(self.dev, getattr(torch, dtype) if isinstance(dtype, str) else dtype).contiguous()

    def keep(self, a):
        return a.to(self.dev)

    def weight(self, a):
        return self.place(a, "float32")

    def bias(self, a):
        return torch.from_numpy(a).to(torch.bfloat16)                  # F.linear needs the weight's dtype

    def host_patches(self, patches):
        return torch.as_tensor(patches).to(self.dev)

    def vit_dtype(self, cfg):
        return "float16" if caps.on_accel(self.dev) and not cfg.compute.startswith("f32") else "float32"

    def merger_dtype(self):
        return "bfloat16" if caps.on_accel(self.dev) else "float32"

    def ln(self, x, w, b, eps):
        return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps)

    @staticmethod
    def _flash_width(hd):
        return _VISION_FLASH[0].get(hd) if _VISION_FLASH[0] else None

    def attn_dtype(self, hd):
        """MATH SDPA casts half-precision q/k/v back to fp32 on every query block; cast once before the blocks when flash will not serve `hd`."""
        return "float32" if _VISION_FLASH[0] is not None and not self._flash_width(hd) else self.cd

    def flash(self, q):
        return bool(self._flash_width(q.shape[-1])) and q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)

    def sdpa(self, q, k, v):
        hd = q.shape[-1]
        if self.flash(q):
            to = self._flash_width(hd)
            from torch.nn.attention import SDPBackend, sdpa_kernel
            if to > hd:
                q, k, v = (F.pad(t, (0, to - hd)) for t in (q, k, v))
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]):
                return self.o.sdpa(q, k, v, scale=hd ** -0.5)[..., :hd]
        return super().sdpa(q, k, v)

    def dense_weight(self, tbl, key):
        return tbl.get(f"{key}.weight")

    def group_kernel(self, parts, key, stats):
        """backends/exl3_kernels.Exl3Op (served kernel, dense oracle fallback)"""
        from kyojin_core.backends.exl3_kernels import Exl3Op
        parts = {k: (v.to(self.dev) if k in ("trellis", "suh", "svh") else v) for k, v in parts.items()}
        op = Exl3Op(parts, int(parts["svh"].shape[0]), int(parts["suh"].shape[0]), key, self.dev)
        return lambda x: op(x.to(torch.float16).contiguous(), stats)

    def releaser(self):
        dev = self.dev
        return lambda: torch.cuda.empty_cache() if caps.on_accel(dev) else None

    def free(self):
        self.releaser()()

    def residency(self, tree):
        return drive(self.residency_steps(tree))

    def residency_steps(self, tree):
        """every weight moved to the accelerator once when it fits there (a yield per layer copied), else host weights streamed layer by layer"""
        move = lambda a: a.to(self.dev)
        if self.dev.type == "cpu":
            return tree, lambda a: a
        try:
            free, _ = torch.cuda.mem_get_info(self.dev)
        except Exception:
            free = 0
        total = sum(a.nbytes for a in T._leaves(tree))
        if free <= total + (2 << 30):
            return tree, move

        def walk(v):
            if isinstance(v, dict):
                return {k: walk(a) for k, a in v.items()}
            return type(v)(map(walk, v)) if isinstance(v, (list, tuple)) else move(v)

        try:
            placed = {k: walk(v) for k, v in tree.items() if k != "layers"}
            placed["layers"] = []
            self.placing = total - sum(a.nbytes for a in T._leaves(placed))
            for layer in tree.get("layers", ()):
                placed["layers"].append(walk(layer))
                self.placing -= sum(a.nbytes for a in T._leaves(layer))
                yield
        finally:                                                       # also when the encode is given up half way
            self.placing = 0
        return placed, lambda a: a


class VitTower(TorchLeaf, T.VitTower):
    encode_steps = torch.inference_mode()(_V.VitTowerBase.encode_steps)      # on a generator: entered and left at each step


@T.register(*VIT_MODEL_TYPES, *ids_implying("vit_kind"), *KINDS, backend="torch")     # a vit kind name as model_type: a GGUF mmproj tower
class TorchVitTower(T.VitServe):
    TOWER = VitTower


@T.register("pixtral_mistral", backend="torch")
class PixtralTower(TorchLeaf, T.PixtralTower):
    pass


@T.register("muse_glimmer_vision", backend="torch")
class Rope2dWindowTower(TorchLeaf, T.WindowTower):
    VRAM_GIB = 1.0                              # transient: one block + activations (the weights may stay in host memory)
    DROPS = True


@T.register(*ids_implying("vision_layout"), backend="torch")
class Rope2dVitTower(TorchLeaf, T.HalfRopeTower):
    encode_steps = torch.inference_mode()(T.HalfRopeTower.encode_steps)
