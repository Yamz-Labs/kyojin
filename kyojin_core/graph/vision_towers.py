# SPDX-License-Identifier: MIT
"""The vision towers behind the contract (vision/base.py), each written ONCE: weight tables, projections, norms, load, encode, release (the
forwards are graph/vision.py). A backend subclasses VisionLeaf with its array primitives and kernels and registers
`class X(<Leaf>, <tower>)`. No framework import here."""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct

import numpy as np

from kyojin_core.graph import block_math as BM
from kyojin_core.graph import vision as V
from kyojin_core.vision import halfrope_prep as _hp
from kyojin_core.vision import pixtral_prep, pixtral_table, vit_common as _vc
from kyojin_core.vision.base import Prepared, VisionError, VisionOut, drive, pack_config, register  # noqa: F401  (register: for the leaf modules)
from kyojin_core.vision.tables import KeyTable, open_vision_set, require_readable, sidecar_files


ACTIVATION_BYTES = 3 << 28          # 0.75 GiB: the transient of one encode on top of the weights (on-demand admission floor)


def _stored_bytes(tbl, skip=()) -> int:
    """bytes of a weights table's tensors as stored (headers only)"""
    own = getattr(tbl, "stored_bytes", None)                      # a table that is not a safetensors KeyTable (mmproj)
    return own() if own else sum(i.end - i.start for k, i in tbl.where.items() if k not in skip)


def _leaves(tree):
    for v in tree.values() if isinstance(tree, dict) else tree:
        if isinstance(v, (dict, list, tuple)):
            yield from _leaves(v)
        else:
            yield v


class VisionLeaf:
    """What a backend supplies:
      o                         OpTable
      device(name)              the serving device object
      host(np) / wrap(np)       array on the serving device / in host memory
      from_raw(b, fmt, shape, key)   host array of one safetensors tensor
      place(a, dtype) / keep(a) / host_patches(p)
      cos / sin / ln(x, w, b, eps)   (fused LayerNorm in fp32)
      dense_weight(tbl, key)    the projection weight
      group_kernel(parts, key, stats)   x -> x @ W.T of one EXL3 group on the served kernel
      vit_dtype(cfg) / merger_dtype() / weight(a) / bias(a)   dtypes of the towers' operands
    The defaults below are the behaviour of a lazy unified-memory device; an accelerator overrides tick / residency / free."""
    dev = None
    placing = 0                          # bytes a residency_steps() under way has still to copy to the device

    def trig(self, ang):
        a = self.host(ang)
        return self.cos(a)[:, None, :], self.sin(a)[:, None, :]

    def attn_dtype(self, hd):
        return self.cd

    def sdpa(self, q, k, v):
        return self.o.sdpa(q, k, v, scale=q.shape[-1] ** -0.5)

    def flash(self, q):
        """True when sdpa() serves these queries without materializing a score matrix"""
        return False

    def f32(self, a):
        return self.place(a, "float32")

    def matmul(self, x, w, split=False):
        """x @ w.T in w's dtype, fp32 out (`split`: the exact-fp32 product of a backend whose matmul truncates)"""
        o = self.o
        return o.cast(o.linear(o.cast(x, o.dtype_of(w)), w), "float32")

    def group_op(self, tbl, key):
        """an EXL3 group (trellis / suh / svh) as (call, parts, stats), None for a dense projection"""
        g = lambda s: tbl.get(f"{key}.{s}")
        if g("trellis") is None:
            return None
        parts = {k: v for k in ("trellis", "suh", "svh", "mcg", "mul1") if (v := g(k)) is not None}
        stats = {"kernel": 0, "fallback": 0}
        return self.group_kernel(parts, key, stats), parts, stats

    def tick(self, *arrays):
        pass

    def releaser(self):
        """free() as a callable that keeps no reference to the tower, for after its weights are dropped"""
        return lambda: None

    def free(self):
        pass

    def residency(self, tree):
        """(weights as they stay resident, mover applied to each before use)"""
        self.tick(*_leaves(tree))
        return tree, lambda a: a

    def residency_steps(self, tree):
        """residency() as a generator: a backend that copies the weights yields between two layers"""
        return self.residency(tree)
        yield                                                          # never reached: it makes this a generator


class Lin:
    """one projection of a weights table: a quantized group on the backend's served kernel, else a dense weight; fp32 out. `bias` = an already
    sliced fallback (fused qkv bias rows), `rows` = the slice of a fused weight."""

    def __init__(self, leaf, tbl, key, cd, rows=None, bias=None):
        self.leaf, self.split = leaf, False
        b = tbl.get(f"{key}.bias")
        given = b is None and bias is not None
        if given:
            b = bias
        self.op = leaf.group_op(tbl, key)
        w = None
        if self.op is None:
            w = leaf.dense_weight(tbl, key)
            if w is None:
                raise KeyError(f"vision: no weight for {key}")
            if rows is not None:
                w = w[rows[0]:rows[1]]
                if b is not None and not given:
                    b = b[rows[0]:rows[1]]
        self.w = None if w is None else leaf.place(w, cd)
        self.b = None if b is None else leaf.place(b, "float32")

    def __call__(self, x):
        if self.op is None:
            y = self.leaf.matmul(x, self.w, self.split)
        else:
            y = self.leaf.o.cast(self.op[0](x), "float32")
        return y if self.b is None else y + self.b[: y.shape[-1]]

    @property
    def nbytes(self) -> int:
        n = 0 if self.b is None else self.b.nbytes
        if self.op is None:
            return n + self.w.nbytes
        return n + sum(v.nbytes for v in self.op[1].values() if hasattr(v, "nbytes"))

    @property
    def fallback(self) -> int:
        return 0 if self.op is None else self.op[2]["fallback"]


class Norm:
    """fp32 RMSNorm / LayerNorm of a weights table"""

    def __init__(self, leaf, tbl, key, eps, kind="layer"):
        self.leaf, self.eps, self.kind = leaf, eps, kind
        b = tbl.get(f"{key}.bias")
        self.w, self.b = leaf.f32(tbl[f"{key}.weight"]), None if b is None else leaf.f32(b)

    def __call__(self, x):
        if self.kind == "rms":
            return self.leaf.o.rms32(x, self.w, self.eps)
        return self.leaf.ln(x, self.w, self.b, self.eps)


# ---------------------------------------------------------------------------------------------------------------- config-driven ViT
class VitTower(V.VitTowerBase):
    """the config-driven tower (forward and layout: graph/vision.VitTowerBase) with its weights on `device`"""

    def __init__(self, cfg, tbl, device="cpu"):
        self.dev = self.device(device)
        self.cd = self.vit_dtype(cfg)                                   # reads self.dev: on one line with it, an accelerator got the CPU's fp32
        self.build(cfg, tbl)
        self.tick(*[l.w for l in self.all_lins()], *[a for a in (self.pos, self.cls) if a is not None])
        if cfg.compute == "f32_split":                                  # exact fp32 products on matrix units that truncate fp32
            for l in self.all_lins():
                l.split = True

    @classmethod
    def table(cls, pack_dir: str, prefix: str) -> KeyTable:
        """the tower-prefix tensors of a safetensors pack"""
        t = KeyTable(pack_dir, _vc.vit_pack_files(pack_dir, prefix), cls.from_raw, lambda k: k.startswith(prefix + "."))
        if t.unreadable:
            raise VisionError(f"vision: unreadable tower shards {', '.join(t.unreadable)}")
        return t

    def lin(self, tbl, key, rows=None, bias=None):
        return Lin(self, tbl, key, self.cd, rows=rows, bias=bias)

    def dense(self, w, b):
        return Lin(self, {"m.weight": w, "m.bias": b}, "m", self.cd)

    def norm(self, tbl, key, eps, kind="layer"):
        return Norm(self, tbl, key, eps, kind)

    def fallbacks(self) -> int:
        """dense-oracle runs of quantized projections (0 when every projection ran on the served kernels)"""
        return sum(l.fallback for l in self.all_lins())


class VitServe(V.Stepped):
    """VisionTower over TOWER (a VitTower class): generic preprocess (vision/preprocess.py from preprocessor_config.json), DeepStack rows (tap k
    is added AFTER trunk layer k, vision/graph_hook.py), mrope positions when the text config has an mrope_section. DROPS: the tower is
    built at the first image on the engine thread and release() drops it (the weights reload from the page cache)."""
    TOWER: type
    DROPS = False

    def __init__(self, vcfg, pack_dir: str, device: str, image_token_id: int, pp, mrope: bool):
        self.vcfg, self.pack_dir, self.device_name, self.pp, self.mrope = vcfg, pack_dir, device, pp, bool(mrope)
        self.image_token_id = int(image_token_id)
        self.deepstack_layers = tuple(range(len(vcfg.deepstack)))
        self.tower, self._partial = None, False             # _partial: a build started and did not finish

    def _table(self):
        if "_mmproj" in pack_config(self.pack_dir):                     # a GGUF model: the tower is in its mmproj file
            from kyojin_core.vision.mmproj import MmprojTable
            return MmprojTable(self.pack_dir, self.vcfg.prefix, self.TOWER.wrap)
        return self.TOWER.table(self.pack_dir, self.vcfg.prefix)

    @classmethod
    def from_pack(cls, pack_dir: str, device: str):
        meta = _vc.vit_contract_meta(pack_dir)
        if meta is None:
            return None
        cfg, vcfg, base, tid, pp, mrope = meta
        self = cls(vcfg, pack_dir if "_mmproj" in cfg else base, device, tid, pp, mrope)
        if not len(self._table()):                                      # headers only: does the pack hold the tower?
            return None
        if not cls.DROPS:
            self._load()
        return self

    def _load(self):
        if self.tower is None:
            self._partial = True
            self.tower = self.TOWER(self.vcfg, self._table(), self.device_name)
            self._partial = False
        return self.tower

    def prepare(self, image):
        from kyojin_core.vision.preprocess import preprocess

        return preprocess(image, self.pp)

    def positions(self, ids, spans):
        if not self.mrope:
            return None
        from kyojin_core.vision.mrope import rope_index

        return rope_index(len(ids), spans, self.vcfg.spatial_merge, newline=self.vcfg.pp_row_newline)

    def encode_steps(self, prepared):
        rows, deep = yield from self._load().encode_steps(prepared.pixels, prepared.grid_thw)
        return _vc.vision_out(rows, prepared, deep, self.deepstack_layers)

    def release(self):
        if self.tower is not None:
            if self.DROPS:
                free = self.tower.releaser()
                self.tower = None                                   # before free(): the allocator only returns what nothing holds
                free()
            else:
                self.tower.free()
        elif self.DROPS and self._partial:                          # a failed build left nothing to drop, only cached device memory
            leaf = self.TOWER.__new__(self.TOWER)
            leaf.dev = leaf.device(self.device_name)
            leaf.free()
            self._partial = False

    def weight_bytes(self) -> int:
        return 0 if self.tower is None else self.tower.weight_bytes()

    def demand_bytes(self) -> int:
        return _stored_bytes(self._table()) + ACTIVATION_BYTES


# ---------------------------------------------------------------------------------------------------------------- patch-merger tower
class PixtralTower(V.PatchMergerTower):
    """Mistral-format packs (forward and weight layout: graph/vision.PatchMergerTower); every weight is evaluated HERE: a lazy array stays bound to
    the loader thread's stream and the engine thread cannot run it"""

    DROPS = False

    def __init__(self, vc: dict, tbl, device: str = "cpu", image_token_id: int = 10, tok_rows: dict | None = None):
        meta = _vc.parse_pixtral_config(vc, image_token_id, tok_rows)
        self.dev = self.device(device)
        self.cd, self.gelu = self.merger_dtype(), "tanh" if meta["gelu_tanh"] else "none"
        self._src = (vc, meta, pixtral_prep.identity(vc), tbl, tok_rows)
        for k in ("image_token_id", "patch", "merge", "max_size"):                 # what prepare() reads before any weight is placed
            setattr(self, k, meta[k])
        self.identity, self._placed = self._src[2], False
        if not self.DROPS:
            self._place()

    def _place(self):
        if not self._placed:
            vc, meta, identity, tbl, tok_rows = self._src
            self.load(vc, meta, identity, lambda k: self.place(tbl[k], self.cd), tbl, tok_rows)
            self.tick(*self.arrays())
            self._placed = True

    def encode_steps(self, prepared):
        self._place()
        return (yield from super().encode_steps(prepared))

    def demand_bytes(self) -> int:
        return _stored_bytes(self._src[3], skip=(pixtral_table._EMBED,)) + ACTIVATION_BYTES      # only two embedding rows are placed

    @classmethod
    def from_pack(cls, pack_dir: str, device: str):
        o = pixtral_table.open_pack(pack_dir, cls.from_raw)
        return None if o is None else cls(o[0], o[1], device, o[2], o[3])

    def release(self):
        if self.DROPS:                                              # not gated on _placed: a _place() that failed halfway holds weights too
            self.blocks, self.tok_rows, self._placed = [], {}, False
            self.patch_w = self.ln_pre = self.pre_norm = self.merger = self.w_in = self.w_out = self.b_in = self.b_out = None
        self.free()


# ---------------------------------------------------------------------------------------------------------------- window / full axial-RoPE tower
class WindowTower(V.Stepped):
    """axial 2-D RoPE over the whole head dim, block-window attention on the "window_attention" layers and global attention on the
    "full_attention" layers, bilinear position table, pixel-shuffle merge, GELU adapter, projection, weightless RMSNorm
    (graph/vision.window_tower). Pixels: raster rows of (temporal, channel, ph, pw) patches. Weights (dense BF16/F32, MXFP8, NVFP4) are decoded
    to host BF16 / F32 at the first image (a server that sees none never holds them), then the backend's residency() places them.
    DROPS: release() drops the placed copies."""
    DROPS = False
    IMAGE_WRAP = ("<|image_start|>", "<|image_end|>")                  # the model's own processor writes them around each image, its template does not

    def __init__(self, pack_dir: str, device: str):
        self.dev = self.device(device)
        self.kind = "muse_glimmer_vision"
        self.base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
        self._hw = self._m = None

    @classmethod
    def from_pack(cls, pack_dir: str, device: str):
        from kyojin_core.vision.base import image_token_id
        cfg = pack_config(pack_dir)
        vc = cfg.get("vision_config")
        if not isinstance(vc, dict) or not vc:
            return None
        tid = image_token_id(pack_dir, cfg)
        if tid is None:
            raise VisionError("vision pack without an image token id (config image_token_id / processor image_token)")
        self = cls(pack_dir, device)
        infos, opened = open_vision_set(self.base)
        try:
            idx = _vc.filter_vision_infos(infos)
            require_readable(idx, _vc.window_reads)
            if "vision_tower.patch_embedder.patch_embedding.weight" not in idx:
                return None
            self._load(cfg, vc)
        finally:
            del opened
        self.image_token_id = int(tid)
        return self

    def _load(self, cfg: dict, vc: dict):
        self.cfg = _vc.parse_rope2d_window_config(cfg, vc)
        self.pp = _vc.rope2d_window_preprocess(self.base, vc)

    def _host_steps(self):
        """the decoded host weights, read from the pack when a placement needs them; a yield per layer decoded"""
        if self._hw is None:
            infos, opened = open_vision_set(self.base)
            try:
                self._hw = yield from _vc.rope2d_window_weight_steps(_vc.filter_vision_infos(infos), self.cfg)
            finally:
                del opened
        return self._hw

    def _host(self) -> dict:
        return drive(self._host_steps())

    def _weights(self) -> dict:
        """host arrays of the decoded weights (matrices: BF16 bit patterns; 1-D: norms stay fp32, projection biases in bias() dtype)"""
        hw, vec = self._host(), self.wrap
        mat = lambda a: self.o.view(self.wrap(a), "bfloat16")
        layers = [{k: mat(a) if a.ndim == 2 else (vec(a) if k[0] == "n" else self.bias(a)) for k, a in lyr.items()} for lyr in hw["layers"]]
        return dict({k: mat(hw[k]) for k in ("patch_w", "pos", "fc1", "fc2", "proj")},
                    ln_pre=tuple(map(vec, hw["ln_pre"])), ln_post=tuple(map(vec, hw["ln_post"])), layers=layers)

    def prepare(self, image) -> Prepared:
        from kyojin_core.vision.preprocess import preprocess
        p = preprocess(image, self.pp)
        exp = self.cfg["temporal"] * 3 * self.cfg["patch"] * self.cfg["patch"]
        if p.pixels.shape[1] != exp:
            raise VisionError(f"prepared patch dim {p.pixels.shape[1]} != {exp}")
        return p

    def encode_steps(self, prepared: Prepared):
        c = self.cfg
        _, gh, gw = _vc.check_still_grid(prepared.grid_thw, c["merge"])
        if prepared.pixels.shape[0] != gh * gw:
            raise VisionError(f"{prepared.pixels.shape[0]} patches for grid {(gh, gw)}")
        if self._m is None:                                             # in steps too: whole, it held every decoder for seconds
            yield from self._host_steps()
            self._m, self.to_dev = yield from self.residency_steps(self._weights())
        rows = yield from V.window_tower_steps(self, prepared.pixels, self._m, c, gh, gw, int(c["side"]))
        self.tick(rows)
        return _vc.vision_out(rows, prepared)

    def placed_bytes(self) -> int:
        """the device bytes of the decoded matrices (2 bytes a value; the vectors are noise beside them)"""
        c = self.cfg
        h, m, ph = c["hidden"], c["inter"], c["proj_hidden"]
        layers = c["n_layers"] * (4 * h * h + 2 * h * m)
        rest = h * c["temporal"] * 3 * c["patch"] ** 2 + c["side"] ** 2 * h + ph * (c["adapter_in"] + ph + c["text_hidden"])
        return 2 * (layers + rest)

    def first_encode_bytes(self, patches: int) -> int:
        """what an encode needs before one was measured: two fp32 copies of each patch at its widest, the score blocks, and the weights still
        to place. A tower that DROPS needs one layer of them: where the rest does not fit it streams them (residency), so nothing is evicted
        for it."""
        c = self.cfg
        weights = 0 if self._m is not None else self.placed_bytes() // c["n_layers"] if self.DROPS else self.placed_bytes()
        return weights + patches * (c["hidden"] + c["inter"]) * 8 + 4 * V._SCORE_ELEMS

    def release(self) -> None:
        if self.DROPS:
            self._m = None
            self.free()


# ---------------------------------------------------------------------------------------------------------------- half-split-RoPE tower
class HalfRopeTower(V.Stepped):
    """the half-split-RoPE tower with its downsample aligner (vision_config: VisionConfig of vision/halfrope_prep.py; weights found by name in
    whichever safetensors file of the pack holds them). Prepared: pixels [vit_h * vit_w, 3 * p * p] in raster patch order, grid (1, vit_h,
    vit_w), n_tokens = START, each aligner row + NEWLINE, END; encode() returns those rows. The image rows also need the trunk's image-row
    router bias (ROW_BIAS; vision/graph_hook.py). The tower loads at the first image and release() drops it."""
    ROW_BIAS = True
    DROPS = True                                   # always: loaded at the first image, dropped by release()
    _SALT = b"ds41-vision-mlx-1"                  # preprocess identity: change it when the preprocessing changes (prefix-cache key)
    EPS = 1e-6

    def __init__(self, model_dir: str, cfg, weights: str, device: str = "cpu"):
        self.model_dir, self.cfg, self.weights, self.dev = str(model_dir), cfg, weights, self.device(device)
        self.image_token_id = cfg.image_token_id
        self._tower, self._partial = None, False
        self._ident = hashlib.sha256(self._SALT + repr(cfg).encode()).digest()

    @classmethod
    def from_pack(cls, pack_dir: str, device: str = "cpu"):
        """None when the pack has no tower of this layout (config + weight names, headers only)"""
        base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
        try:
            c = _hp.VisionConfig.from_config(pack_config(base))
        except (OSError, ValueError, TypeError, KeyError):
            return None
        if c is None:
            return None
        w = _hp.find_weights(base)
        if w is None:
            return None
        self = cls(base, c, w, device)
        require_readable(self._table().where)
        return self

    def prepare(self, image) -> Prepared:
        from PIL import Image
        img = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image, dtype=np.uint8))
        img = img.convert("RGB")
        patches, vh, vw, nh, nw = _hp.patches_of(img, self.cfg)
        raw = np.asarray(img, dtype=np.uint8)
        dig = hashlib.sha256(self._ident + struct.pack("<II", *raw.shape[:2]) + raw.tobytes()).digest()
        return Prepared(np.ascontiguousarray(patches.reshape(vh * vw, -1)), (1, vh, vw), _hp.num_image_tokens(nh, nw), dig)

    def positions(self, ids, spans):
        return None                                                    # 1-D positions

    def _table(self) -> KeyTable:
        return KeyTable(os.path.dirname(self.weights), [os.path.basename(self.weights)], self.from_raw,
                        lambda k: k.startswith(("vision.", "aligner.")) or k in _hp.WEIGHT_KEYS)

    def _load(self):
        if self._tower is None:
            t = self._table()
            self._partial = True
            self._tower = {k: self.weight(t[k]) for k in t.where}
            self.tick(*self._tower.values())
            self._partial = False
        return self._tower

    def demand_bytes(self) -> int:
        return 2 * _stored_bytes(self._table()) + ACTIVATION_BYTES      # placed in fp32 (stored 16-bit)

    def release(self) -> None:
        if self._tower is not None or self._partial:
            self._tower, self._partial = None, False
            self.free()

    def patch_steps(self, patches, vh: int, vw: int):
        """ViT + final norm + aligner: patches [n, 3 * p * p] -> [ceil(vh / r) * ceil(vw / r), hidden] (one evaluation per block)"""
        t, c, o = self._load(), self.cfg, self.o
        heads, hd = c.heads, c.dim // c.heads
        lin = lambda name: (lambda a: o.linear(a, t[name + ".weight"], t.get(name + ".bias")))
        rms = lambda name: (lambda a: o.rms32(a, t[name + ".weight"], self.EPS))
        x = lin("vision.patch_embed.proj")(self.host(np.ascontiguousarray(patches).reshape(patches.shape[0], -1)))
        cos, sin = self.trig(_hp.rope_angles_np(vh, vw, hd // 2, c.rope_theta))
        raw_attn = lambda q, k, v: o.softmax((q @ k.swapaxes(-1, -2)) * q.shape[-1] ** -0.5, -1) @ v
        attn = lambda q, k, v: V.bounded_attn(o, raw_attn, q, k, v)
        for i in range(c.layers):
            p = f"vision.blocks.{i}."
            x = V.halfrope_layer(o, x, cos=cos, sin=sin, heads=heads, hd=hd, attn=attn, wqkv=lin(p + "attn.wqkv"), wo=lin(p + "attn.wo"),
                                 norm1=rms(p + "norm1"), norm2=rms(p + "norm2"), w1=lin(p + "mlp.w1"), w2=lin(p + "mlp.w2"))
            self.tick(x)
            yield
        x = V.downsample_rows(o, rms("vision.norm")(x), vh, vw, c.down)
        x = lin("aligner.w1")(x)
        x = 0.5 * x * (1.0 + o.erf(x / math.sqrt(2.0)))                 # the exact erf GELU
        return lin("aligner.w2")(x)

    def encode_steps(self, prepared: Prepared):
        """the rows of the span [n_tokens, hidden] in the markers' dtype: START, each aligner row + NEWLINE, END"""
        _, vh, vw = prepared.grid_thw
        r = self.cfg.down
        x = yield from self.patch_steps(prepared.pixels, vh, vw)
        t = self._load()
        start, newline, end = t["image_start"], t["image_newline"], t["image_end"]
        rows = self.o.cast(V.marker_rows(self.o, x, -(-vh // r), -(-vw // r), start, newline, end), self.o.dtype_of(start))
        self.tick(rows)
        return VisionOut(rows, None, ())
