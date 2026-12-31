"""F12 image cache: the encoded rows of the images a server has seen, so a client that re-sends its history (every turn of a chat with
pictures does) skips the vision tower for them. V1 parity (tools/*/image_cache.py + tools/glm/image_cache_disk.py):

  - one cache per server, keyed by the image's preprocess digest (Plan.key: the pixels the tower reads + the preprocess identity), bounded
    by --image-cache-items (default 32, 0 = no limit) and --image-cache-mb of host memory (default 1024, 0 = no limit);
  - the ImageCache policy picks what a full cache gives up: head (default, plain LRU) or tail (the last pictures of the remembered
    prompts first: the paged prefix only reuses up to the first picture it misses, so a prompt's head is worth the most);
  - --image-cache-format: rows held as fp32 (what the tower returns), fp16 (half the bytes) or q8 (int8 per row, scale = peak / 127);
  - --image-cache-dir DIR + --image-cache-dir-max-gb N (0 = off, the default): the pictures the memory cache evicts are written there and read
    back on a miss instead of encoding again. The file name carries a fingerprint of the pack (name, vision_config, the vision weight shards'
    size + mtime), so another model never reads them. Fail-soft: an unreadable / unwritable / full directory means no disk tier, never a
    failed request. Over the cap, the oldest files go first; --image-cache-dir-lock-s S (V1 tenure, 0 = off) keeps a file S seconds from its write
    (not refreshed by reads) out of that eviction, so conversations taking turns do not evict each other; a new picture that
    would need a tenured file's room is not written, and tenure breaks (soonest expiry first) only when the directory is already over its cap.

Rows live on the host as numpy (as in V1): get() returns them and vision.base overlay converts them to the embedding's type and device."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

from kyojin_core import arrays
from .base import VisionOut

MB_DEFAULT = 1024
ITEMS_DEFAULT = 32
FORMATS = ("fp32", "fp16", "q8")
DIR_DEFAULT = "~/.cache/kyojin/image-embeddings"
DIR_MAX_GB_DEFAULT = 0.0
POLICIES = ("head", "tail")
MAX_ORDERS = 2                               # prompts whose picture order the tail policy weighs
STALE_TMP_S = 300.0                          # a .tmp older than this is a write a dead process left behind


# ---------------------------------------------------------------------------------------------------------------- row formats
def pack(x, fmt: str) -> tuple:
    """(kind, arrays): what the cache holds for one [n, hidden] block"""
    a = arrays.of(x).host_f32(x)                 # tower output (torch / mlx / numpy) as a float32 host array
    if fmt == "fp32":
        return ("fp32", (np.ascontiguousarray(a),))
    if fmt == "fp16":
        return ("fp16", (a.astype(np.float16),))
    if fmt == "q8":
        peak = np.abs(a).max(axis=-1, keepdims=True) if a.size else np.zeros(a.shape[:-1] + (1,), np.float32)
        scale = np.where(peak > 0, peak / 127.0, 1.0).astype(np.float32)
        return ("q8", (np.clip(np.rint(a / scale), -127, 127).astype(np.int8), scale))
    raise ValueError(f"image cache format {fmt!r} is not one of {', '.join(FORMATS)}")


def unpack(p: tuple) -> np.ndarray:
    kind, arrs = p
    if kind == "q8":
        return arrs[0].astype(np.float32) * arrs[1]
    return arrs[0]


def nbytes(entry: tuple) -> int:
    rows, ds, _ = entry
    return sum(int(a.nbytes) for p in [rows, *(ds or ())] for a in p[1])


def to_entry(o: VisionOut, fmt: str) -> tuple:
    return (pack(o.rows, fmt), [pack(d, fmt) for d in o.deepstack] if o.deepstack is not None else None, tuple(o.deepstack_layers))


def to_out(entry: tuple) -> VisionOut:
    rows, ds, layers = entry
    return VisionOut(unpack(rows), [unpack(d) for d in ds] if ds is not None else None, tuple(layers))


# ---------------------------------------------------------------------------------------------------------------- disk tier
def fingerprint(pack_dir: str | None) -> str:
    """what the rows on disk were computed with: the pack's name, its vision_config, and size + mtime of the shards that hold vision weights
    (the cheap stand-in for hashing them; a miss only costs an encode). The preprocess identity is already in each key."""
    src: dict = {"model": Path(pack_dir).name if pack_dir else "?"}
    if pack_dir:
        d = Path(pack_dir)
        try:
            src["vision_config"] = json.loads((d / "config.json").read_text()).get("vision_config")
        except (OSError, ValueError):
            pass
        try:
            wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
            shards = sorted({n for k, n in wm.items() if "visual" in k or "vision" in k})
        except (OSError, KeyError, ValueError):
            shards = sorted(p.name for p in d.glob("*.safetensors"))
        from kyojin_core.weights.safetensors import VISION_SIDECAR
        for n in sorted({*shards, VISION_SIDECAR, "vision_config.json"}):      # a sidecar tower is not in the index
            if not (d / n).exists():
                continue
            try:
                st = (d / n).stat()
                src[f"shard.{n}"] = f"{st.st_size}:{int(st.st_mtime)}"
            except OSError:
                pass
    return hashlib.sha256(json.dumps(src, sort_keys=True, default=str).encode()).hexdigest()[:16]


class DiskTier:
    """evicted rows as owner-only .npz files: <fingerprint>-<key>.npz; capped at max_bytes, oldest first; every error = no disk tier"""

    def __init__(self, root: str, max_bytes: int, fp: str, log=print, lock_s: float = 0.0):
        self.root, self.max_bytes, self.fp, self.log = Path(os.path.expanduser(root)), int(max_bytes), fp, log
        self.lock_s = max(0.0, float(lock_s))
        self._locked: dict = {}                                      # file name -> time its tenure ends
        self.ok, self._ready, self.errors = True, False, 0

    def _setup(self) -> bool:
        if self._ready or not self.ok:
            return self.ok
        try:
            self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.chmod(self.root, 0o700)
            now = time.time()
            for t in self.root.glob("*.tmp"):
                if now - t.stat().st_mtime > STALE_TMP_S:
                    t.unlink(missing_ok=True)
            self._ready = True
            self.trim()
        except OSError as e:
            self._fail("setup", e)
        return self.ok

    def _fail(self, what, e):
        self.errors += 1
        if self.ok:
            self.log(f"[kyojin] image cache: disk tier off ({what}: {e})")
        self.ok = False

    def path(self, key: bytes) -> Path:
        return self.root / f"{self.fp}-{key.hex()}.npz"

    def files(self) -> list:
        out = []
        for p in self.root.glob("*.npz"):
            try:
                st = p.stat()
                out.append((st.st_mtime, st.st_size, p))
            except OSError:
                pass
        return sorted(out)

    def _tenured(self, p: Path) -> bool:
        return self.lock_s > 0 and self._locked.get(p.name, 0.0) > time.time()

    def trim(self, keep: int = 0, brk: bool = True) -> bool:
        """oldest untenured files first until the directory holds at most max_bytes - keep; True = it does.
        Tenure breaks (soonest expiry first) only when the directory is over the cap without `keep`."""
        fs = self.files()
        total = sum(s for _, s, _ in fs)
        left = []
        for _, s, p in fs:
            if total + keep <= self.max_bytes:
                return True
            if self._tenured(p):
                left.append((s, p))
                continue
            try:
                p.unlink()
                total -= s
                self._locked.pop(p.name, None)
            except OSError:
                pass
        if total <= self.max_bytes or not brk:
            return total + keep <= self.max_bytes
        for s, p in sorted(left, key=lambda x: self._locked.get(x[1].name, 0.0)):
            if total <= self.max_bytes:
                break
            try:
                p.unlink()
                total -= s
                self._locked.pop(p.name, None)
            except OSError:
                pass
        return total + keep <= self.max_bytes

    def put(self, key: bytes, entry: tuple) -> bool:
        if not self._setup():
            return False
        rows, ds, layers = entry
        arrs = {"layers": np.asarray(layers, dtype=np.int64), "kind": np.asarray([rows[0]]), "nds": np.asarray([-1 if ds is None else len(ds)])}
        for name, p in [("r", rows), *((f"d{i}", d) for i, d in enumerate(ds or ()))]:
            for j, a in enumerate(p[1]):
                arrs[f"{name}_{j}"] = a
        size = sum(int(a.nbytes) for a in arrs.values())
        if size > self.max_bytes:
            return False
        dst = self.path(key)
        tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
        try:
            if not self.trim(keep=size):                            # the room belongs to tenured files: wait for their tenure
                return False
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                np.savez(f, **arrs)
            os.replace(tmp, dst)
            if self.lock_s:
                self._locked[dst.name] = time.time() + self.lock_s
            if not self.trim(brk=False):                            # real sizes (npz overhead) do not fit beside the tenured files: this one waits
                dst.unlink(missing_ok=True)
                self._locked.pop(dst.name, None)
                return False
            self.trim()                                             # on the real file sizes (npz overhead included): the cap holds
            return dst.exists()
        except OSError as e:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            self._fail("write", e)
            return False

    def get(self, key: bytes):
        if not self._setup():
            return None
        p = self.path(key)
        try:
            with np.load(p, allow_pickle=False) as z:
                kind = str(z["kind"][0])
                n = 2 if kind == "q8" else 1
                rows = (kind, tuple(z[f"r_{j}"] for j in range(n)))
                nds = int(z["nds"][0])
                ds = None if nds < 0 else [(kind, tuple(z[f"d{i}_{j}"] for j in range(n))) for i in range(nds)]
                entry = (rows, ds, tuple(int(x) for x in z["layers"]))
            os.utime(p)                                             # read = recently used: the trim keeps it
            return entry
        except FileNotFoundError:
            return None
        except (OSError, KeyError, ValueError) as e:                 # a corrupt file: drop it, encode again
            self.log(f"[kyojin] image cache: dropped unreadable {p.name} ({type(e).__name__})")
            try:
                p.unlink()
            except OSError:
                pass
            return None


# ---------------------------------------------------------------------------------------------------------------- the cache
class ImageCache:
    """get(key) -> VisionOut | None, put(key, VisionOut): the vision.base.Vision(cache=) interface; note_order(keys) for the tail policy"""

    def __init__(self, max_items: int = ITEMS_DEFAULT, max_bytes: int = MB_DEFAULT << 20, fmt: str = "fp32", policy: str | None = None,
                 disk: DiskTier | None = None, max_orders: int = MAX_ORDERS):
        if fmt not in FORMATS:
            raise ValueError(f"image cache format {fmt!r} is not one of {', '.join(FORMATS)}")
        self.max_items, self.max_bytes, self.fmt = max(0, int(max_items)), max(0, int(max_bytes)), fmt
        self.policy = (policy or "head").strip().lower()
        if self.policy not in POLICIES:
            raise ValueError(f"image cache policy {self.policy!r} is not one of {', '.join(POLICIES)}")
        self.disk, self.max_orders = disk, max(1, int(max_orders))
        self._items: OrderedDict = OrderedDict()                   # key -> (entry, nbytes), least recently used first
        self._orders: OrderedDict = OrderedDict()                  # serial -> [key, ...] in prompt order
        self._seq, self.nbytes = 0, 0
        self._lock = threading.RLock()
        self.stats = Counter()

    def __len__(self) -> int:
        return len(self._items)

    def has(self, key: bytes) -> bool:
        """True when `key` is already in RAM or on the disk tier (no tower encode needed)."""
        with self._lock:
            if key in self._items:
                return True
        return bool(self.disk is not None and self.disk.ok and self.disk.path(key).is_file())

    def note_order(self, keys: list) -> None:
        """the image keys of a prompt, in order (Vision.expand of a whole prompt)"""
        if not keys:
            return
        with self._lock:
            self._seq += 1
            self._orders[self._seq] = list(keys)
            while len(self._orders) > self.max_orders:
                self._orders.popitem(last=False)

    def get(self, key: bytes):
        with self._lock:
            it = self._items.get(key)
            if it is not None:
                self._items.move_to_end(key)
                self.stats["hits"] += 1
                return to_out(it[0])
        entry = self.disk.get(key) if self.disk is not None else None
        if entry is None:
            self.stats["misses"] += 1
            return None
        self.stats["disk_hits"] += 1
        self._insert(key, entry)
        return to_out(entry)

    def put(self, key: bytes, o: VisionOut) -> VisionOut:
        """stores o in the cache format and returns the stored rows: the request that encoded the image reads exactly what a later hit
        reads (fp16 / q8 change the values), so a re-sent image gives the same tokens"""
        e = to_entry(o, self.fmt)
        self._insert(key, e)
        return to_out(e)

    def _insert(self, key, entry) -> None:
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self.nbytes -= old[1]
            n = nbytes(entry)
            self._items[key] = (entry, n)
            self.nbytes += n
            gone = self._trim(keep=key)
        for k, e in gone:                                          # outside the lock: a file write never stalls a lookup
            self.stats["evicted"] += 1
            if self.disk is not None and self.disk.put(k, e):
                self.stats["disk_writes"] += 1

    def _over(self) -> bool:
        return bool((self.max_items and len(self._items) > self.max_items) or (self.max_bytes and self.nbytes > self.max_bytes))

    def _victims(self) -> list:
        if self.policy == "head":
            return list(self._items)
        pos: dict = {}
        for age, keys in enumerate(self._orders.values()):
            for i, k in enumerate(keys):
                if k not in pos or i < pos[k][0]:
                    pos[k] = (i, age)
        stale = [k for k in self._items if k not in pos]
        live = sorted((k for k in self._items if k in pos), key=lambda k: (-pos[k][0], pos[k][1]))
        return stale + live

    def _trim(self, keep) -> list:
        gone = []
        if not self._over():
            return gone
        for k in self._victims():
            if not self._over():
                break
            if k == keep and len(self._items) > 1:                 # the entry just stored is the one the caller is about to use
                continue
            e, n = self._items.pop(k)
            self.nbytes -= n
            gone.append((k, e))
        return gone

    def info(self) -> dict:
        d = {"items": len(self._items), "mb": round(self.nbytes / 2 ** 20, 1), "format": self.fmt, "policy": self.policy, **self.stats}
        if self.disk is not None:
            d["disk"] = "on" if self.disk.ok else "off"
        return d


# ---------------------------------------------------------------------------------------------------------------- server flags
def add_args(ap) -> None:
    g = ap.add_argument_group("image cache (F12)")
    g.add_argument("--image-cache-mb", type=int, default=MB_DEFAULT, help=f"host memory for encoded images, MiB; 0 = no byte limit (default {MB_DEFAULT})")
    g.add_argument("--image-cache-items", type=int, default=ITEMS_DEFAULT, help=f"images held at once; 0 = no limit (default {ITEMS_DEFAULT})")
    g.add_argument("--image-cache-format", choices=FORMATS, default="fp32", help="rows held as fp32 (default), fp16 or q8 (int8 per row)")
    g.add_argument("--image-cache-dir", default=DIR_DEFAULT, help=f"disk tier for evicted images (default {DIR_DEFAULT}); used only with --image-cache-dir-max-gb")
    g.add_argument("--image-cache-dir-lock-s", type=float, default=0.0, help="seconds a file written to that directory is kept from eviction (V1 tenure; 0 = off, the default)")
    g.add_argument("--image-cache-dir-max-gb", type=float, default=DIR_MAX_GB_DEFAULT, help="cap on that directory, GiB; 0 = disk tier off (default)")


def from_args(a, pack_dir: str | None, log=print) -> ImageCache:
    gb = float(getattr(a, "image_cache_dir_max_gb", 0) or 0)
    disk = DiskTier(a.image_cache_dir, int(gb * 2 ** 30), fingerprint(pack_dir), log=log, lock_s=float(getattr(a, "image_cache_dir_lock_s", 0) or 0)) if gb > 0 else None
    return ImageCache(max_items=a.image_cache_items, max_bytes=int(a.image_cache_mb) << 20, fmt=a.image_cache_format, disk=disk,
                      max_orders=max(MAX_ORDERS, int(getattr(a, "slots", None) or 1) + 1))
