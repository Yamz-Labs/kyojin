# SPDX-License-Identifier: MIT
"""The vision CONTRACT (WS-V0). Every tower (torch Qwen3-VL / GLM ViT, MLX DS4.1 / mlx-vlm) implements VisionTower; the server, the engine
and the runners only ever see the objects below, never a tower class or a model name.

Tower side: one class per (vision_config.model_type, backend), registered with @register("<model_type>", backend="torch" | "mlx") in a
module of kyojin_core/vision/; vision.load() imports every such module (a module whose backend import fails is skipped) and picks the
tower for the pack's model_type and the --device's backend (mlx -> "mlx", cuda / rocm / cpu -> "torch"):

    VisionTower.from_pack(pack_dir: str, device: str) -> VisionTower | None     None = the pack has no vision weights (no exception)
    tower.image_token_id: int                     the placeholder id the chat template writes once per image (Qwen: <|image_pad|>)
    tower.IMAGE_WRAP = (start text, end text)     optional class attribute: tokens expand() puts around each image when the model's processor adds
                                                  them itself, so no chat template of ours has to
    tower.prepare(image) -> Prepared              image = decoded RGB (PIL.Image or uint8 array [H, W, 3]); generic preprocess
                                                  (vision/preprocess.py, from preprocessor_config.json); CPU, any thread
    tower.encode(prepared) -> VisionOut           engine thread only; rows on the serving device (torch tensor / mx array / numpy)
    tower.encode_steps(prepared)                  optional (Stepped): encode() as a generator, one yield per transformer block, the VisionOut
                                                  as its return value; a serving engine runs other requests between two steps. Weights read
                                                  or placed at the first image take steps of their own, before the first block
    tower.first_encode_bytes(patches) / placing   optional: the device bytes an encode needs before one was measured (weights +
                                                  activations); the bytes a weight copy in steps has still to take
    tower.positions(ids, spans) -> (pos [3, T] int64 numpy, delta int) | None
                                                  mrope position ids of a prompt holding `spans` + the per-sequence decode delta
                                                  (next position = len(ids) + delta); None when the text config has no mrope_section
    tower.release() -> None                       optional: free transient encode memory after a chunk's images
    DROPS / demand_bytes()                        optional: with DROPS the tower is placed at the first image and release() gives it back; a
                                                  tower with demand_bytes() and no declared VRAM_GIB is served that way when VRAM is tight

A pack directory may add a tower it does not ship: model-vision.safetensors, its vision_config in vision_config.json or the file's metadata.

    Prepared(pixels, grid_thw, n_tokens, digest)  pixels: float32 numpy [n_patches, C * temporal_patch * patch * patch]; grid_thw: (t, h, w)
                                                  in patches; n_tokens: LLM rows the image takes (t * h * w // merge ** 2); digest: bytes
                                                  (sha256 of the raw image + the preprocess identity: the cache / prefix key)
    VisionOut(rows, deepstack, deepstack_layers)  rows [n_tokens, hidden] replace the placeholder embeddings; deepstack: one [n_tokens, hidden]
                                                  per trunk layer L in deepstack_layers, ADDED to the hidden AFTER trunk layer L (the
                                                  residual stream entering layer L+1) at the span (or None); V1 DeepstackEmbed / HF
                                                  _deepstack_process: tap k after layer k, so a Qwen3-VL tower gives (0, 1, ..., n-1)

Server side: Vision(tower) is the family.vision object (chat families call available(); server/app.py calls plan / expand / real_ids).
A prompt holds virtual ids (VID_BASE | digest bits) over each image span, so the prefix cache keys on the image, and the model reads the
real ids (the placeholder id) with the rows overlaid. Engine / runner side: the engine passes vl = (spans, chunk_start) to
runner.prefill_chunk; the runner calls prepare_spans, overlay on the embeddings, and deepstack_add after each listed layer."""
from __future__ import annotations

import base64
import binascii
import enum
import functools
import hashlib
import io
import json
import os
import struct
import threading
import time
import traceback
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Protocol, runtime_checkable

from kyojin_core import arrays
from kyojin_core.engine.lanes import is_oom

VID_BASE = 1 << 30                       # = server.api.VID_BASE: ids from here up are virtual image ids
ROWS_LRU = 32                            # encoded images kept (engine thread); the image cache (F12) replaces this bound
PLAN_LRU = 512                           # images known (HTTP thread): a history re-sends its images on every turn
FILE_BYTES = 256 << 20                   # ... and the bytes of their files
PIXEL_BYTES = 256 << 20                  # prepared pixels waiting for the tower (a 2880 x 1800 screenshot: 124 MB); one given up is prepared again when its rows are asked for


class VisionError(ValueError):
    """The image cannot be used: the server answers 400 with this text."""


class TowerFormatError(VisionError):
    """The pack stores the tower in a format its reader cannot decode (vision/tables.require_readable): image input stays off."""


@dataclass(frozen=True)
class Prepared:
    pixels: Any                          # float32 numpy [n_patches, C * temporal_patch * patch * patch]
    grid_thw: tuple                      # (t, h, w) in patches
    n_tokens: int                        # LLM rows of this image
    digest: bytes                        # sha256(raw image + preprocess identity)


@dataclass
class VisionOut:
    rows: Any                            # [n_tokens, hidden]
    deepstack: list | None = None        # [n_tokens, hidden] per layer of deepstack_layers
    deepstack_layers: tuple = ()


@runtime_checkable
class VisionTower(Protocol):
    image_token_id: int

    @classmethod
    def from_pack(cls, pack_dir: str, device: str) -> "VisionTower | None": ...

    def prepare(self, image) -> Prepared: ...

    def encode(self, prepared: Prepared) -> VisionOut: ...

    def positions(self, ids: list, spans: list): ...


@dataclass(eq=False)
class Plan:
    """One image, decided on the HTTP thread. Its pixels go once its rows are encoded (drop_pixels); `raw` gives them back."""
    key: bytes                           # Prepared.digest
    prepared: Prepared
    vids: tuple                          # virtual ids written over its span (cycled)
    raw: bytes | None = field(default=None, repr=False)      # the image file; None (a decoded image was given): the pixels stay

    @property
    def pixel_bytes(self) -> int:
        px = self.prepared.pixels
        return 0 if px is None or self.raw is None else int(px.nbytes)

    def drop_pixels(self) -> None:
        if self.pixel_bytes:
            self.prepared = replace(self.prepared, pixels=None)

    @property
    def n_tokens(self) -> int:
        return self.prepared.n_tokens

    @property
    def grid_thw(self) -> tuple:
        return self.prepared.grid_thw


@dataclass
class Span:
    start: int                           # prompt position of the first image row
    plan: Plan
    vision: "Vision" = field(repr=False)

    @property
    def end(self) -> int:
        return self.start + self.plan.n_tokens


# ---------------------------------------------------------------------------------------------------------------- stepped encode
def drive(steps):
    """run a stepped computation (a generator) to its end -> its return value"""
    while True:
        try:
            next(steps)
        except StopIteration as e:
            return e.value


class Stepped:
    """a tower written as encode_steps(), a yield after each transformer block: encode() is that run to its end"""

    def encode(self, *args):
        return drive(self.encode_steps(*args))


def _whole(fn, prep):
    """fn(prep) as a computation of one step, without a yield"""
    return fn(prep)
    yield                                                          # never reached: it makes this a generator


class Encoded(enum.Enum):
    """the images of a prompt piece, for the lane that is about to read it"""
    READY = "ready"                        # their rows are there
    PENDING = "pending"                    # still in the tower, or the tower is busy: the lane stays and reads nothing this time
    FAILED = "failed"                      # an image cannot be encoded: the lane ended


# ---------------------------------------------------------------------------------------------------------------- registry
_TOWERS: dict = {}                       # {(vision_config.model_type, backend): tower class}, backend in BACKENDS
BACKENDS = ("torch", "mlx")
CORE = frozenset({"__init__", "base", "preprocess", "graph_hook", "mrope", "image_cache", "params_json", "pixtral_prep", "tables", "halfrope_prep"})   # vision/ modules that hold no tower
_SKIPPED: dict = {}                      # tower module -> why it was not imported (its backend is missing)


def backend_of(device: str) -> str:
    """the tower backend serving a --device: mlx on the Mac, torch for cuda / rocm / cpu"""
    return "mlx" if str(device).lower().startswith("mlx") else "torch"


def register(*model_types: str, backend: str | tuple = BACKENDS) -> Callable:
    """@register("qwen3_vl", backend="torch") on a tower class: it serves packs whose vision_config.model_type is one of model_types, on
    that backend ("torch" = CUDA / ROCm / CPU, "mlx" = the Mac). A numpy tower may pass both (the default)."""
    bks = (backend,) if isinstance(backend, str) else tuple(backend)
    bad = [b for b in bks if b not in BACKENDS]
    if bad:
        raise ValueError(f"register: backend {bad} not in {BACKENDS}")

    def deco(cls):
        for m in model_types:
            for b in bks:
                _TOWERS[(m, b)] = cls
        return cls
    return deco


def towers() -> dict:
    return dict(_TOWERS)


def import_towers() -> dict:
    """import every tower module: each backend's (backends/<backend>_vision/towers.py) and the framework-free ones of kyojin_core/vision/.
    A backend module guards its framework import: one whose framework is missing raises ImportError and only its towers are skipped.
    -> {module: reason} of the skipped ones. No entry points."""
    import importlib
    import pkgutil
    pkg = os.path.dirname(os.path.abspath(__file__))
    mods = [f"{__package__}.{m.name}" for m in pkgutil.iter_modules([pkg]) if m.name not in CORE and not m.name.startswith("_")]
    for mod in mods + [f"kyojin_core.backends.{b}_vision.towers" for b in BACKENDS]:
        try:
            importlib.import_module(mod)
        except ImportError as exc:
            _SKIPPED[mod.removeprefix(f"{__package__}.")] = str(exc)
    return dict(_SKIPPED)


def _sidecar_config(base: str, cfg: dict) -> dict | None:
    """cfg + the vision_config of the pack's vision sidecar (model-vision.safetensors): vision_config.json (the vision_config itself, or a
    dict holding it), else the sidecar's __metadata__ "vision_config" / "config", else cfg's own. The pack's config keys win over the
    sidecar's other keys. None without a sidecar or a vision_config anywhere."""
    from kyojin_core.weights.safetensors import VISION_SIDECAR, SafetensorsError, SafetensorsFile
    side = os.path.join(base, VISION_SIDECAR)
    if not os.path.isfile(side):
        return None
    found: dict = {}
    try:
        with open(os.path.join(base, "vision_config.json"), encoding="utf-8") as fh:
            d = json.load(fh)
        found = d if "vision_config" in d else {"vision_config": d}
    except (OSError, ValueError, TypeError):
        try:
            meta = SafetensorsFile(side).metadata or {}
            if meta.get("vision_config"):
                found = {"vision_config": json.loads(meta["vision_config"])}
            elif meta.get("config"):
                found = json.loads(meta["config"])
        except (SafetensorsError, OSError, ValueError, TypeError):
            pass
    vc = found.get("vision_config") or cfg.get("vision_config")
    return {**found, **cfg, "vision_config": vc} if isinstance(vc, dict) and vc else None


def pack_config(pack_dir: str) -> dict:
    """the pack's config.json-shaped dict: with a vision sidecar, see _sidecar_config; else its config.json when that names a vision_config, else (a GGUF model with an mmproj file next to it)
    the dict vision/mmproj.py builds from the mmproj + model metadata, else (a Mistral-format pack: params.json)
    the dict vision/params_json.py builds; {} when none. `_pp` (mmproj only) = the image processor dict."""
    base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
    cfg: dict = {}
    try:
        with open(os.path.join(base, "config.json"), encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (OSError, ValueError):
        pass
    side = _sidecar_config(base, cfg)
    if side is not None:
        return side
    if isinstance(cfg.get("vision_config"), dict) and cfg["vision_config"]:
        return cfg
    from . import params_json, mmproj
    return mmproj.pack_config(pack_dir) or params_json.pack_config(pack_dir) or cfg


def vision_config(pack_dir: str) -> dict | None:
    vc = pack_config(pack_dir).get("vision_config")
    return vc if isinstance(vc, dict) and vc else None


def image_token_id(pack_dir: str, cfg: dict | None = None) -> int | None:
    """the placeholder id: config.json image_token_id (top level or text_config), else the `image_token` text the pack's processor config
    names, looked up in its tokenizer.json (added tokens, then the vocab); None when neither says"""
    cfg = pack_config(pack_dir) if cfg is None else cfg
    tid = cfg.get("image_token_id", (cfg.get("text_config") or {}).get("image_token_id"))
    if tid is not None:
        return int(tid)
    base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
    text = None
    for name in ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json"):
        try:
            with open(os.path.join(base, name), encoding="utf-8") as fh:
                text = json.load(fh).get("image_token")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(text, str) and text:
            break
        text = None
    if text is None:
        return None
    return token_ids(base, (text,))[0]


def token_ids(pack_dir: str, texts) -> list:
    """the id of each token text in the pack's tokenizer.json (added tokens, then the vocab); None for one it does not have"""
    base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
    try:
        with open(os.path.join(base, "tokenizer.json"), encoding="utf-8") as fh:
            tok = json.load(fh)
    except (OSError, ValueError):
        return [None for _ in texts]
    added = {a.get("content"): a.get("id") for a in tok.get("added_tokens") or ()}
    vocab = (tok.get("model") or {}).get("vocab") or {}
    ids = [added.get(t, vocab.get(t) if isinstance(vocab, dict) else None) for t in texts]
    return [None if i is None else int(i) for i in ids]


def tower_class(pack_dir: str, device: str):
    """the registered tower class for this pack's vision_config.model_type and the device's backend, or None"""
    vc = vision_config(pack_dir)
    if vc is None:
        return None
    import_towers()
    return _TOWERS.get((str(vc.get("model_type") or ""), backend_of(device)))


def on_demand_class(cls):
    """`cls` with DROPS on: the tower is placed at the first image and release() gives its device memory back"""
    return cls if getattr(cls, "DROPS", False) else type(cls.__name__, (cls,), {"DROPS": True})


def load(pack_dir: str, device: str, log=print, cache=None, on_demand: bool = False) -> "Vision | None":
    """the pack's tower wrapped as the family.vision object; None (with one log line saying why) when the pack has no vision_config, no
    registered tower for its model_type, or the tower finds no vision weights"""
    vc = vision_config(pack_dir)
    if vc is None:
        return None
    skipped = import_towers()
    kind, bk = str(vc.get("model_type") or ""), backend_of(device)
    cls = _TOWERS.get((kind, bk))
    if cls is None:
        known = ", ".join(sorted(f"{m}/{b}" for m, b in _TOWERS)) or "none"
        why = f"; skipped tower modules: {', '.join(f'{k} ({v})' for k, v in sorted(skipped.items()))}" if skipped else ""
        log(f"[kyojin] vision: no {bk} tower for vision_config.model_type={kind!r} (known: {known}{why}); image input off")
        return None
    try:
        tower = (on_demand_class(cls) if on_demand else cls).from_pack(pack_dir, device)
    except TowerFormatError as exc:                                   # the text model still serves; images are refused with this reason
        log(f"[kyojin] vision: {exc}; image input off")
        return None
    if tower is None:
        log(f"[kyojin] vision: {kind} pack without vision weights; image input off")
        return None
    info = cache.info() if hasattr(cache, "info") else None
    log(f"[kyojin] vision: {kind} {bk} tower ready (image token {tower.image_token_id})" + (f"; image cache {info}" if info else ""))
    v = Vision(tower, cache=cache)
    v.kind, v.backend = kind, bk
    from .markers import marker_token_ids
    wrap = getattr(tower, "IMAGE_WRAP", None)
    ids = token_ids(pack_dir, wrap) if wrap else ()
    if wrap and None not in ids:
        v.wrap = tuple(ids)
    v.marker_ids = marker_token_ids(pack_dir, extra=(tower.image_token_id, *(v.wrap or ())))
    return v


VISION_MIN_FREE_GIB = 2.5


def tower_vram_short(device, need: float = VISION_MIN_FREE_GIB) -> float | None:
    """free GiB of the accelerator when it is below what the tower needs (`need`, default the 2.5 GiB margin; a tower that keeps its
    weights in host memory declares its own floor as class attribute VRAM_GIB); None = load it"""
    from kyojin_core.backends import caps
    free = caps.free_vram_bytes(device)
    if free is None or free / 2 ** 30 >= need:
        return None
    return free / 2 ** 30


def wire(family, engine, pack_dir: str, device: str, log=print, off: bool = False, cache=None) -> str | None:
    """server start: the pack's tower becomes family.vision and the engine takes image requests (engine.vision_ok). Returns None when
    image input is on, or when the pack has no vision_config (a text model: its family's own rule for image parts applies); else the
    refusal text the server answers an image request with (the pack has vision_config but no usable tower here, or the engine has no
    image path, or --no-vision: off=True), naming why."""
    lines = []
    if vision_config(pack_dir) is None:
        return None
    if off:                                                            # --no-vision (V1 parity): no tower in memory, images refused by name
        log("[kyojin] vision: --no-vision: the vision tower is not loaded; image input off")
        engine.vision_off = "image input is off: the server was started with --no-vision"
        return engine.vision_off
    if not getattr(engine, "vision_capable", True):
        why = getattr(engine, "vision_why", None) or f"{type(engine).__name__} has no image path"
        log(f"[kyojin] vision: {why}; image input off")
        engine.vision_off = f"image input is not available on this server: {why}"
        return engine.vision_off
    cls = tower_class(pack_dir, device)
    need = float(getattr(cls, "VRAM_GIB", VISION_MIN_FREE_GIB)) if cls is not None else VISION_MIN_FREE_GIB
    free = tower_vram_short(device, need)

    def refuse(floor: float) -> str:
        log(f"[kyojin] vision: only {free:.2f} GiB of VRAM free after the weights + KV (< {floor:.1f}); the tower is not loaded, image input off")
        engine.vision_off = f"image input is off: the context window leaves only {free:.1f} GiB of VRAM free (lower -c)"
        return engine.vision_off

    # under the resident floor a tower that can size itself (demand_bytes) is placed per image instead; a declared VRAM_GIB is final
    on_demand = free is not None
    if on_demand and (hasattr(cls, "VRAM_GIB") or not hasattr(cls, "demand_bytes")):
        return refuse(need)
    v = load(pack_dir, device, log=lambda m: (lines.append(m), log(m)), cache=cache, on_demand=on_demand)
    if v is not None and on_demand:
        floor = v.tower.demand_bytes() / 2 ** 30
        if free < floor:
            return refuse(floor)
        log(f"[kyojin] vision: {free:.2f} GiB of VRAM free (< {need:.1f}): the tower is loaded on demand (needs {floor:.2f} GiB) and released after encoding")
    if v is None:
        why = lines[-1].replace("[kyojin] vision: ", "") if lines else "no tower"
        engine.vision_off = f"image input is not available for this model: {why}"
        return engine.vision_off
    v.reclaim = getattr(engine, "vision_reclaim", None)
    family.vision = v
    engine.vision_ok = True
    return None


# ---------------------------------------------------------------------------------------------------------------- image bytes
def record_bytes(record: dict) -> bytes:
    """a chat content-part record ({"data"} or {"url"}) -> image bytes. Inline only: the server fetches no URL and reads no file."""
    data = record.get("data")
    if data is None:
        url = record.get("url")
        if not isinstance(url, str) or not url:
            raise VisionError("image part without data")
        if not url.startswith("data:"):
            raise VisionError("image must be sent inline (a data: URL or base64 data); this server does not fetch URLs or read files")
        header, _, data = url.partition(",")
        if ";base64" not in header:
            raise VisionError("image data: URL must be base64")
    if isinstance(data, bytes):
        return data
    try:
        return base64.b64decode(data, validate=False)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise VisionError(f"image data is not valid base64: {exc}") from exc


MAX_PIXELS = 100_000_000                 # a 500 KB file may hold 170 million pixels, over 1 GB once decoded, and each HTTP thread decodes its own


def decode_image(data: bytes):
    """bytes -> upright RGB PIL image (EXIF orientation applied, alpha on white)"""
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:                                         # pragma: no cover
        raise VisionError("image input needs Pillow (pip install pillow)") from exc
    try:
        with Image.open(io.BytesIO(data)) as src:
            if src.width * src.height > MAX_PIXELS:                    # the header says it: nothing is decoded yet
                raise VisionError(f"image of {src.width} x {src.height} pixels: the limit is {MAX_PIXELS // 1_000_000} million pixels")
            img = ImageOps.exif_transpose(src)
            if img.mode.startswith("I;16"):                            # 16-bit gray: convert() clips at 255, so nearly all of it would be white
                import numpy as np
                img = Image.fromarray((np.asarray(img) >> 8).astype(np.uint8))
            if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
                rgba = img.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return Image.alpha_composite(bg, rgba).convert("RGB")
            return img.convert("RGB")
    except VisionError:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise VisionError(f"image cannot be decoded: {exc}") from exc


def virtual_ids(digest: bytes, n: int = 8) -> tuple:
    d = hashlib.blake2b(b"kyojin-vision-1" + digest, digest_size=4 * n).digest()
    return tuple(VID_BASE | (v & (VID_BASE - 1)) for v in struct.unpack(f"<{n}I", d))


# ---------------------------------------------------------------------------------------------------------------- family.vision
class Vision:
    """The family.vision object of a served pack. plan / expand / real_ids: any HTTP thread. rows: the engine thread only."""

    job = None                                                      # the stepped Encode in flight: the tower is its own until it ends

    def __init__(self, tower, rows_lru: int = ROWS_LRU, cache=None):
        self.tower = tower
        self._lock = threading.Lock()
        self._plans: OrderedDict = OrderedDict()
        self._rows: OrderedDict = OrderedDict()
        self.rows_lru = rows_lru
        self.marker_ids: list = [int(tower.image_token_id)]            # reserved marker ids (vision/markers.py); load() adds the pack config's
        self.wrap: tuple | None = None                                 # (start id, end id) put around each image (tower.IMAGE_WRAP); load() sets it
        self.cache = cache                                             # F12 image cache (get(key) / put(key, VisionOut)); None = the LRU here
        self.reclaim = None                                            # engine.vision_reclaim (wire): memory back after an encode ran out
        self.stats = {"encodes": 0, "row_hits": 0, "encode_s": 0.0}
        self.peak_per_patch = 0.0                                      # measured peak device transient bytes per patch of this tower
        self.kind, self.backend = "", ""                               # vision_config.model_type and tower backend (load() sets them)

    def available(self) -> bool:
        return True

    def info(self) -> dict:
        """/health and /v1/stats: which tower serves images, its placeholder id, encodes / cache hits so far"""
        c = self.cache
        return {"tower": self.kind, "backend": self.backend, "image_token_id": self.image_token_id, **self.stats,
                **({"cache": c.info()} if hasattr(c, "info") else {})}

    @property
    def image_token_id(self) -> int:
        return int(self.tower.image_token_id)

    # ---- HTTP thread
    def plan(self, record) -> Plan:
        """record = a chat content-part record ({"data"} / {"url"}), raw image bytes, or a decoded RGB image (PIL / uint8 array)"""
        if not isinstance(record, (dict, bytes)):
            prep = self.tower.prepare(record)
            return Plan(prep.digest, prep, virtual_ids(prep.digest))
        raw = record if isinstance(record, bytes) else record_bytes(record)
        sha = hashlib.sha256(raw).digest()
        with self._lock:
            p = self._plans.get(sha)
            if p is not None:
                self._plans.move_to_end(sha)
                return p
        prep = self.tower.prepare(decode_image(raw))
        p = Plan(prep.digest, prep, virtual_ids(prep.digest), raw)
        with self._lock:
            self._plans[sha] = p
            files, pixels = (sum(f(q) for q in self._plans.values()) for f in (lambda q: len(q.raw), lambda q: q.pixel_bytes))
            while len(self._plans) > 1 and (len(self._plans) > PLAN_LRU or files > FILE_BYTES):
                old = self._plans.popitem(last=False)[1]
                files, pixels = files - len(old.raw), pixels - old.pixel_bytes
                old.drop_pixels()                                      # a request may still hold it
            for q in self._plans.values():
                if pixels <= PIXEL_BYTES or q is p:                    # never the one just prepared: the engine thread would prepare it again
                    break
                pixels -= q.pixel_bytes
                q.drop_pixels()
        return p

    def expand(self, toks: list, plans: list, whole: bool = True) -> tuple:
        """each placeholder id of `toks` (one per image, in order) becomes its span of virtual ids -> (ids, spans). whole: `toks` is the
        prompt and holds every image; a cut text (a prefix of the prompt) may hold fewer."""
        tid = self.image_token_id
        out, spans, k, at = [], [], 0, 0
        while True:
            try:
                i = toks.index(tid, at)
            except ValueError:
                break
            if k >= len(plans):
                raise VisionError("more image placeholders than images")
            out.extend(toks[at:i])
            p = plans[k]
            wrap = self.wrap if self.wrap and not (out and out[-1] == self.wrap[0]) else None      # a template may already write the markers
            if wrap:
                out.append(wrap[0])
            spans.append(Span(len(out), p, self))
            out.extend(p.vids[j % len(p.vids)] for j in range(p.n_tokens))
            if wrap:
                out.append(wrap[1])
            k, at = k + 1, i + 1
        out.extend(toks[at:])
        if whole and k != len(plans):
            raise VisionError(f"{len(plans)} images but {k} placeholders in the prompt")
        if whole and self.cache is not None and hasattr(self.cache, "note_order"):
            self.cache.note_order([sp.plan.key for sp in spans])          # the tail policy weighs a picture by its place in the prompt
        return out, spans

    def real_ids(self, ids: list) -> list:
        tid = self.image_token_id
        return [tid if t >= VID_BASE else t for t in ids]

    def positions(self, ids: list, spans: list):
        """mrope ids [3, T] + decode delta of a prompt, or None (the trunk uses 1-D positions)"""
        fn = getattr(self.tower, "positions", None)
        return fn(ids, spans) if fn is not None else None

    def is_cached(self, key: bytes) -> bool:
        """True when `key` is already cached (row LRU or ImageCache) and needs no tower encode."""
        if self.cache is not None:
            if hasattr(self.cache, "has"):
                return bool(self.cache.has(key))
            return key in getattr(self.cache, "_items", ())
        return key in self._rows

    def transient_bytes(self, plan: Plan) -> int:
        """estimated device transient memory to encode `plan`: measured peak_per_patch from the largest seen image (capped by the blind 512 KiB a
        patch) + on-demand tower weights. Before any encode was measured: the tower's own first_encode_bytes(patches), else the blind bound."""
        g = plan.grid_thw
        patches = max(1, int(g[0]) * int(g[1]) * int(g[2])) if len(g) >= 3 else max(1, int(plan.n_tokens))
        tower = int(self.tower.demand_bytes()) if getattr(self.tower, "DROPS", False) and hasattr(self.tower, "demand_bytes") else 0
        blind = max(patches * (512 << 10), 256 << 20)
        if self.peak_per_patch > 0.0:
            return tower + min(blind, int(self.peak_per_patch * patches))
        first = getattr(self.tower, "first_encode_bytes", None)
        return tower + (blind if first is None else first(patches))

    def _meter(self):
        """the runtime whose allocator tells what a step of the tower takes; None: no accelerator to measure"""
        if self.backend != "torch":
            return None
        try:
            from kyojin_core.engine.runtime_iface import get_runtime
            rt = get_runtime("torch")
            return rt if rt.accel() else None
        except Exception:                                              # noqa: BLE001
            return None

    def _learn_peak(self, prep, peak: int) -> None:
        """the tower's pure transient peak per patch, from the largest image seen (loaded weights and the rows aside)"""
        g = prep.grid_thw
        patches = max(1, int(g[0]) * int(g[1]) * int(g[2])) if len(g) >= 3 else max(1, int(prep.n_tokens))
        if peak > 0 and patches >= getattr(self, "_peak_patches", 0):
            self._peak_patches = patches
            self.peak_per_patch = peak / patches

    # ---- engine thread
    def out(self, plan: Plan) -> VisionOut:
        return drive(self.out_steps(plan))

    def out_steps(self, plan: Plan, stepped: bool = False):
        """out(plan) as a generator: yields the device bytes the encode holds between two steps, returns the VisionOut.
        stepped: by the tower's encode_steps (a step per block) when it has one, else one call of tower.encode"""
        if self.cache is not None:
            hit = self.cache.get(plan.key)
            if hit is not None:
                plan.drop_pixels()
                self.stats["row_hits"] += 1
                return hit
        else:
            hit = self._rows.get(plan.key)
            if hit is not None:
                plan.drop_pixels()
                self._rows.move_to_end(plan.key)
                self.stats["row_hits"] += 1
                return hit
        t0 = time.perf_counter()
        prep = plan.prepared
        if prep.pixels is None:
            prep = self.tower.prepare(decode_image(plan.raw))
        prepared_s = time.perf_counter() - t0
        o, tower_s = yield from self._encode(prep, stepped)
        t0 = time.perf_counter()
        n = int(o.rows.shape[0])
        if n != plan.n_tokens:
            raise VisionError(f"the tower returned {n} rows for an image of {plan.n_tokens} tokens")
        if o.deepstack is not None and len(o.deepstack) != len(o.deepstack_layers):
            raise VisionError("deepstack rows and deepstack_layers differ in length")
        if self.cache is not None:
            o = self.cache.put(plan.key, o) or o                           # the stored form (cache format): first use == every later hit
        else:
            self._rows[plan.key] = o
            while len(self._rows) > self.rows_lru:
                self._rows.popitem(last=False)
        plan.drop_pixels()
        self.stats["encodes"] += 1
        self.stats["encode_s"] += prepared_s + tower_s + time.perf_counter() - t0
        return o

    def _encode(self, prep, stepped: bool = False):
        """the tower on `prep`, a yield per step of it -> (its VisionOut, the seconds inside the tower). Out of device memory with an engine
        that keeps things only for speed: they go one step at a time and the image is encoded again from its first block (no state is written), so
        the requests in flight do not end for a transient of the tower. The device peak is read around each step: what other requests allocate
        between two of them is not the tower's"""
        steps = (getattr(self.tower, "encode_steps", None) if stepped else None) or functools.partial(_whole, self.tower.encode)
        rt = self._meter()
        reclaim, spent = None, 0.0
        while True:
            gen, held, peak = steps(prep), 0, 0
            try:
                while True:
                    if rt is not None:
                        before = rt.active_bytes()
                        rt.reset_peak()
                    t0, end = time.perf_counter(), None
                    try:
                        next(gen)
                    except StopIteration as stop:
                        end = stop
                    spent += time.perf_counter() - t0
                    if rt is not None:
                        peak = max(peak, held + rt.peak_bytes() - before)    # above what stood before the step, plus what the encode held then
                        held += rt.active_bytes() - before
                    if end is not None:
                        if rt is not None:
                            self._learn_peak(prep, peak - max(0, held))
                        return end.value, spent
                    yield max(0, held)
            except Exception as exc:                                   # noqa: BLE001
                if self.reclaim is None or not is_oom(exc):
                    raise
                reclaim = reclaim or self.reclaim()
                gen.close()
                traceback.clear_frames(exc.__traceback__)              # the failed run's tensors go with its frames
                if getattr(self.tower, "DROPS", False):
                    self.release(force=stepped)                        # drop any partial tower weights before reclaim() runs
                if next(reclaim, StopIteration) is StopIteration:
                    raise
            finally:
                gen.close()

    def rows(self, plan: Plan):
        return self.out(plan).rows

    def release(self, force: bool = False) -> None:
        """the tower's transient memory goes; while a stepped encode holds the tower only that encode may (force)"""
        fn = getattr(self.tower, "release", None)
        if fn is not None and (force or self.job is None):
            fn()


class Encode:
    """the images one piece of a prompt still lacks, going through the tower a step (a transformer block) at a time. The tower is this job's until
    it ends (Vision.job: no second encode starts, release() keeps the weights). step() -> True: their rows are cached, and the tower is released by
    whoever reads them (prepare_spans, else the engine). close() on every other way out"""

    def __init__(self, vision: "Vision", plans: list):
        self.vision, self.plans, self.held = vision, plans, 0
        self.need = max(vision.transient_bytes(p) for p in plans)
        self._steps = self._run()
        vision.job = self

    def _run(self):
        for i, plan in enumerate(self.plans):
            if i:
                yield 0
            yield from self.vision.out_steps(plan, stepped=True)

    @property
    def reserved(self) -> int:
        """device bytes the job may still allocate (`placing`: of a weight copy that goes on layer by layer, not for admission to hand out)"""
        return max(0, self.need - self.held) + int(getattr(self.vision.tower, "placing", 0))

    def step(self) -> bool:
        try:
            self.held = next(self._steps)
            return False
        except StopIteration:
            self.vision.job = None
            return True
        except BaseException as exc:
            traceback.clear_frames(exc.__traceback__)                  # as in _out: close() must be able to give the memory back
            self.close()
            raise

    def close(self) -> None:
        """the generator with its activations goes, then the tower's transient (a dropping tower: its weights); nothing half made is kept"""
        if self.vision.job is not self:
            return
        self._steps.close()
        self.vision.job = None
        self.vision.release()


# ---------------------------------------------------------------------------------------------------------------- engine / runner helpers
def touches(spans: list, a: int, b: int) -> bool:
    return any(s.start < b and s.end > a for s in spans)


def uncached(spans: list, a: int, b: int, seen=()) -> list:
    """the spans touched by prompt positions [a, b) whose image is neither cached nor one of the plans `seen`"""
    return [s for s in spans if s.start < b and s.end > a and s.plan not in seen and not s.vision.is_cached(s.plan.key)]


def encode_need(spans: list, a: int, b: int) -> int:
    """peak device transient bytes needed to encode the uncached images touched by prompt positions [a, b); 0 if all are cached."""
    return max((s.vision.transient_bytes(s.plan) for s in uncached(spans, a, b)), default=0)


def prepare_spans(spans: list, a: int, b: int) -> int:
    """before a prefill chunk covering prompt positions [a, b): encode the images it touches (returns how many were new)"""
    new, used = 0, []
    try:
        for s in spans:
            if s.start < b and s.end > a:
                if s.vision not in used:
                    used.append(s.vision)
                n0 = s.vision.stats["encodes"]
                s.vision.out(s.plan)
                new += s.vision.stats["encodes"] - n0
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)                  # as in _out: release() below must be able to give the memory back
        raise
    finally:
        for v in used:
            v.release()
    return new


def _out(s) -> "VisionOut":
    """the rows of a span; a row-cache miss here encodes outside prepare_spans, so a dropping tower is released again, also when the encode
    raised. Only a row-cache hit, which never touches the device, skips it"""
    v = s.vision
    hits = v.stats.get("row_hits")
    try:
        return v.out(s.plan)
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)                  # the failed run's tensors go with its frames, before release()
        raise
    finally:
        if v.stats.get("row_hits") == hits and getattr(v.tower, "DROPS", False):
            v.release()


def _apply(h, spans: list, a: int, pick, add: bool):
    """h [L, hidden] or [1, L, hidden] = the rows of prompt positions [a, a + L); a chunk may cut a span. Returns the edited h (a copy when
    rows apply: the caller's tensor, possibly a view of the embedding table, is never written)"""
    lead = h.ndim == 3
    L = h.shape[1] if lead else h.shape[0]
    b = a + L
    owned = arrays.of(h).IMMUTABLE                                # mx arrays are values; a torch / numpy h may be a view (of the table): copy once
    for s in spans:
        i, j = max(a, s.start), min(b, s.end)
        if i >= j:
            continue
        r = pick(s)
        if r is None:
            continue
        if not owned:
            h, owned = (h.clone() if hasattr(h, "clone") else h.copy()), True
        r = arrays.of(h).like(r[i - s.start:j - s.start], h)   # h's framework, dtype, device
        if lead:
            r = r[None]
            if add:
                h[:, i - a:j - a] = h[:, i - a:j - a] + r
            else:
                h[:, i - a:j - a] = r
        elif add:
            h[i - a:j - a] = h[i - a:j - a] + r
        else:
            h[i - a:j - a] = r
    return h


def overlay(h, spans: list, a: int):
    """the image rows REPLACE the embeddings of the span positions in h (prompt positions [a, a + L)); returns the new h"""
    return _apply(h, spans, a, lambda s: _out(s).rows, add=False)


def deepstack_add(h, layer: int, spans: list, a: int):
    """after trunk layer `layer` (on its output): the DeepStack rows of that layer are ADDED at the span positions (no-op for towers without DeepStack)"""
    def pick(s):
        o = _out(s)
        if not o.deepstack or layer not in o.deepstack_layers:
            return None
        return o.deepstack[o.deepstack_layers.index(layer)]
    return _apply(h, spans, a, pick, add=True)


def deepstack_layers(spans: list) -> tuple:
    """the trunk layers a prompt's images add DeepStack rows to (empty: nothing to do per layer)"""
    out = set()
    for s in spans:
        o = _out(s)
        if o.deepstack:
            out.update(o.deepstack_layers)
    return tuple(sorted(out))
