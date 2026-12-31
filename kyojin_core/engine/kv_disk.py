# SPDX-License-Identifier: MIT
"""Disk KV tier (F10) and slot files (F8): one store for every backend (torch CUDA / ROCm / CPU and MLX).

A prompt prefix that was prefilled once is reloaded from the SSD instead of recomputed, also after a restart of the server.

Files (one per checkpoint, safetensors layout, readable by any safetensors reader):
  root/<namespace hash>/namespace.json          what the namespace holds (human readable)
  root/<namespace hash>/<n:09d>-<digest>.kv.safetensors
      tensors   raw bytes of every array of the snapshot (U8), in their own dtype (bf16 included): a reload is bit exact
      metadata  "kyojin_kv": JSON head = version, namespace, n, digest (blake2b-16 of the int32 token prefix, the PrefixCache key),
                the tree skeleton (dicts / lists / scalars / state objects; dtype + shape of every array), crc32 of the data
Key = (namespace, n, digest). The namespace hashes everything that changes the cached values besides the tokens: backend kind, model
identity (config bytes + name / size / mtime of every weight file), KV format (KYOJIN_KV_BITS, TurboQuant / kvwin), CED setting,
prefill chunk, framework version, format version, plus the engine's own extras. A cache built another way is never read.

Safety (V1 parity, kmlx kvdisk.py + exllamav3 util/disk_store.py):
  - written under a temporary name in the same directory, fsynced, then renamed: a crash leaves only `.*.partial`, removed at start
  - a file that does not read back (truncated, bad header, crc mismatch, other namespace) is deleted with one log line and the lookup
    falls back to a shorter checkpoint; nothing in this module raises into a request (the engines catch and count)
  - byte cap over the whole root (all namespaces: old builds never pile up), least recently used first (a hit touches the file);
    a free-space floor; a single file over the cap is not written
  - KYOJIN_KV_DISK_OFF=1: the tier neither answers nor writes; KYOJIN_KV_DISK_RO=1: it answers and writes nothing (read per call)
Restore rule (the @thebigen01 fix of V1 prefix_disk): the engines compare the disk depth with the prefix RAM actually REACHED (after
its own reuse attempt), never with the shared token count it might reach; an unreachable RAM prefix never hides a deeper disk checkpoint.

Adapters: `torch_dump` / `torch_restore` (graph SessionPool states: static / append / packed KV, GDN / KDA recurrent, conv rings, SWA
ring + pool, MLA latent, hook kinds, through state_iface's prompt-end snapshot) and `mlx_dump` / `mlx_restore` (the MLX Stepper
snapshot: dict states and state objects such as MlaDsaCache, rebuilt over a template of the same class)."""
from __future__ import annotations

from kyojin_core import settings
import collections
import copy
import ctypes
import functools
import hashlib
import importlib
import json
import os
import threading
import time
import uuid

import numpy as np
from kyojin_core._env import env_float
from kyojin_core.engine.kv_budget import GIB, MIB
from kyojin_core.engine.restore_cost import RestoreCost
from kyojin_core.kv.disk import TMP, _fsync_dir, _mtime, _touch, _unlink, read_file, read_header, write_file  # noqa: F401  (re-exports)

VERSION = 2                                          # 2: RowMap (engram token history) is state; v1 files dropped it
SUFFIX = ".kv.safetensors"
PAGE = 256 * 1024                                     # bytes per content-addressed page
PIN_SHORT = 16                                        # newest short roots (n < block) kept out of eviction (V1 kvdisk pins.auto.json)
SKIP_ATTRS = ("attn", "w", "spec")                   # object members that reference weights / kernels / config, never state: taken from the template
FULL_STATE = ("RowMap",)                             # objects written whole, SKIP_ATTRS included (engram_rows.RowMap: `history` is the token history)
_MISSING = object()                                  # "no template here" (a template member that is None is a lazy member: decoded as None)
NS_ENV = ("KYOJIN_KV_BITS", "KYOJIN_TQ", "KYOJIN_KVWIN", "KYOJIN_CED", "KYOJIN_CED_TAIL",
          "KYOJIN_MLA_KV",
          "KYOJIN_ABLATION_SIG")


class Unsupported(TypeError):
    """a state leaf the codec cannot write (the checkpoint is skipped, the request is not affected)"""


def digest(ids, n: int) -> bytes:
    """blake2b-16 of the first n token ids as int32 (= the chained digest of engine.prefix_cache.prefix_digests at n)"""
    return hashlib.blake2b(np.asarray(list(ids[:n]), dtype=np.int32).tobytes(), digest_size=16).digest()


def prefix_digests(ids, lens) -> list:
    from kyojin_core.engine.prefix_cache import prefix_digests as pd
    return pd(ids, lens)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "0") not in ("0", "")


WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin", ".npz")
NUMERIC_JSON = ("config.json", "params.json", "model.safetensors.index.json", "engram_token_map.json")   # the jsons the weight loaders read (weights/source, params_json, safetensors, hc_hybrid_hf, backends/mlx_pack_backend)


def pack_fingerprint(path: str) -> str:
    """identity of what the cached KV values depend on: an explicit allow-list, so a re-quantized or re-converted pack never reads old
    checkpoints while a sampling / tokenizer edit does not cold-start the tier.
    In: config.json bytes; (name, size, mtime) of the weight files (WEIGHT_SUFFIXES) and of the loader-read jsons (NUMERIC_JSON: params.json,
    the weight index, engram_token_map.json).
    Out (never hashed): generation_config.json, tokenizer*.json, tokenizer_config.json, special_tokens_map.json, chat templates,
    preprocessor / processor configs, README / LICENSE / assets."""
    h = hashlib.blake2b(digest_size=12)
    path = os.path.realpath(os.path.expanduser(str(path)))
    if os.path.isfile(path):
        st = os.stat(path)
        h.update(f"{os.path.basename(path)}:{st.st_size}:{st.st_mtime_ns};".encode())
        path = os.path.dirname(path)
    cfg = os.path.join(path, "config.json")
    if os.path.exists(cfg):
        with open(cfg, "rb") as f:
            h.update(f.read())
    try:
        names = sorted(os.listdir(path))
    except OSError:
        names = []
    for f in names:
        if (f.endswith(WEIGHT_SUFFIXES) or f in NUMERIC_JSON) and f != "config.json":
            st = os.stat(os.path.join(path, f))
            h.update(f"{f}:{st.st_size}:{st.st_mtime_ns};".encode())
    return h.hexdigest()


# the disk tier defaults of the torch engines; a framework with its own serving engine overrides them in its env table
# (backends/registry.ENGINE_ENV -> KV_DISK, e.g. backends/mlx_env.py)
KV_DISK_DEFAULTS = dict(on_by_default=False, gib=30.0, floor_gib=60.0, min_tokens=256)


def _engine_table(backend: str):
    """the env table of `backend`'s own serving engine (backends/registry.ENGINE_ENV), None for the torch engines"""
    from kyojin_core.backends import registry
    return registry.engine_env(backend) if backend in registry.ENGINE_ENV else None


def disk_defaults(backend: str) -> dict:
    """the disk tier defaults of `backend`'s serving engine (KV_DISK_DEFAULTS + its engine table's KV_DISK)"""
    return {**KV_DISK_DEFAULTS, **getattr(_engine_table(backend), "KV_DISK", {})}


def defaults_note() -> str:
    """the disk tier defaults of every serving engine, for --help: 'on by default: MLX; cap GiB: MLX 100, torch 30'"""
    from kyojin_core.backends import registry
    eng = [(registry.engine_env(fw).ENGINE, disk_defaults(fw)) for fw in sorted(registry.ENGINE_ENV)] + [("torch", KV_DISK_DEFAULTS)]
    on = ", ".join(n for n, d in eng if d["on_by_default"]) or "none"
    return f"on by default: {on}; cap GiB: " + ", ".join(f"{n} {d['gib']:g}" for n, d in eng)


def engine_identity() -> str:
    """the code that computed the cached values: identity.build_sha() (git HEAD / package version, what /health reports).
    When it names no exact code (an unknown build, or a dirty tree) a hash of the kyojin_core sources is added, so two edits never share KV."""
    from kyojin_core.identity import build_sha
    sha = build_sha()
    if sha == "unknown" or sha.endswith("+dirty"):
        return f"{sha}+src-{_sources_hash()}"
    return sha


_SRC_SUFFIXES = (".py", ".json", ".metal", ".h", ".c", ".cc", ".cpp", ".cu", ".cuh")


@functools.lru_cache(maxsize=4)
def _sources_hash(root: str | None = None) -> str:
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the kyojin_core package
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(files):
            if f.endswith(_SRC_SUFFIXES):
                p = os.path.join(d, f)
                h.update(os.path.relpath(p, root).encode() + b"\0")
                with open(p, "rb") as fh:
                    h.update(fh.read())
    return h.hexdigest()[:16]


def namespace(backend: str, pack: str | None, chunk: int | None = None, **extra) -> dict:
    """everything that changes the cached values besides the tokens (the directory name is its hash), the engine code included: KV written by
    another engine build (an older numerics, a since-fixed kernel) is never replayed; it simply misses"""
    ns = {"backend": backend, "model": pack_fingerprint(pack) if pack else None, "chunk": chunk, "engine": engine_identity(),
          "env": {k: os.environ[k] for k in NS_ENV if os.environ.get(k)}}
    try:                                                               # the framework version, read without importing it (no mlx on the HTTP thread)
        from importlib.metadata import version
        fw = getattr(_engine_table(backend), "PACKAGE", "torch")
        ns[fw] = version(fw).split("+")[0]
    except Exception:                                                  # noqa: BLE001
        pass
    ns.update({k: v for k, v in extra.items() if v is not None})
    return ns


# ------------------------------------------------------------------------------------------------------------------ codec
# a framework array's tag / byte codec is the backend capability registry.array_tag / array_codec (backends/registry.ARRAY_CODECS); the tier's
# own arrays are numpy. The skeleton stores the tag (the file format), so the codec is looked up by tag on the way back.
def _array_kind(x):
    from kyojin_core.backends import registry
    tag = registry.array_tag(x)
    if tag is not None:
        return tag
    if isinstance(x, np.ndarray):
        return "np"
    return None


def _trim_host() -> None:
    """freed host memory goes back to the system (glibc keeps it in its arenas: after a restore and a write of 131 K tokens, 1.3 GB of
    nothing). Other C libraries have no such call: nothing."""
    if (trim := getattr(ctypes.CDLL(None), "malloc_trim", None)) is not None:
        trim(0)


def _host_leaf(size: int):
    """(write(off, page), close() -> uint8 array) over a host blob"""
    out = np.empty(size, np.uint8)

    def put(off, raw):
        out[off:off + len(raw)] = np.frombuffer(raw, np.uint8)

    return put, lambda: out


def _codec(kind):
    from kyojin_core.backends import registry
    return registry.array_codec(kind)


def _to_bytes(kind, x):
    """(flat uint8 numpy view of the array bytes, dtype name, shape)"""
    c = _codec(kind)
    if c is not None:
        return c.to_bytes(x)
    a = np.ascontiguousarray(x)
    return a.reshape(-1).view(np.uint8), a.dtype.str, list(a.shape)


def _from_bytes(kind, raw, dt, shape, device=None):
    c = _codec(kind)
    if c is not None:
        return c.from_bytes(raw, dt, shape, device)
    return raw.copy().view(np.dtype(dt)).reshape(shape)


def _collect_leaf_meta(sk, out):
    """walk a skeleton -> {blob name: (kind, dtype name, shape)} for array leaves (the keys of head['leaves'] use the same names)"""
    if not isinstance(sk, dict):
        return
    if "a" in sk:
        out.setdefault(sk["a"], (sk.get("k"), sk.get("dt"), sk.get("sh")))
        return
    if "d" in sk:
        for ks, vs in sk["d"]:
            _collect_leaf_meta(ks, out)
            _collect_leaf_meta(vs, out)
    elif "l" in sk:
        for v in sk["l"]:
            _collect_leaf_meta(v, out)
    elif "o" in sk:
        for _, vs in sk.get("v", []):
            _collect_leaf_meta(vs, out)
    elif "set" in sk:
        for v in sk["set"]:
            _collect_leaf_meta(v, out)


class _Enc:
    """state tree -> JSON skeleton + list of (name, bytes); identity is kept (an array / object / container seen twice is written once)"""

    def __init__(self):
        self.blobs: list = []
        self.memo: dict = {}
        self.refs: list = []                                           # keep the encoded objects alive while their id() is a memo key
        self.held: dict = {}                                           # kind -> [(blob index, array)] of a codec that reads them together

    def resolve(self) -> list:
        """the held arrays as bytes, all of one kind materialized at once (codec.settle) -> the blobs"""
        for kind, items in self.held.items():
            c = _codec(kind)
            for (i, _), raw in zip(items, c.settle([x for _, x in items])):
                self.blobs[i] = (self.blobs[i][0], raw)
        self.held = {}
        return self.blobs

    def enc(self, x):
        if x is None:
            return None
        if isinstance(x, bool):
            return {"b": x}
        if isinstance(x, (int, float, str)) and not isinstance(x, np.generic):
            return {"s": x}
        if isinstance(x, np.generic):
            return {"s": x.item()}
        oid = id(x)
        if oid in self.memo:
            return {"r": self.memo[oid]}
        kind = _array_kind(x)
        if kind is not None:
            name = f"t{len(self.blobs)}"
            if getattr(_codec(kind), "settle", None) is not None:       # read in resolve(); dtype and shape are known now
                self.held.setdefault(kind, []).append((len(self.blobs), x))
                from kyojin_core.backends.common import dtype_name
                raw, dt, shape = None, dtype_name(x), list(x.shape)
            else:
                raw, dt, shape = _to_bytes(kind, x)
            self.blobs.append((name, raw))
            return self._memo(x, {"a": name, "k": kind, "dt": dt, "sh": shape})
        if isinstance(x, dict):
            node = {"d": []}
            self._memo(x, node)
            node["d"] = [[self.enc(k), self.enc(v)] for k, v in x.items()]
            return node
        if isinstance(x, (list, tuple)):
            node = {"l": [], "t": isinstance(x, tuple)}
            self._memo(x, node)
            node["l"] = [self.enc(v) for v in x]
            return node
        if isinstance(x, (set, frozenset)):
            return {"set": [self.enc(v) for v in sorted(x, key=repr)], "f": isinstance(x, frozenset)}
        if (callable(x) and type(x).__name__ not in FULL_STATE) or isinstance(x, type) or type(x).__name__ == "module":   # RowMap is callable state
            return {"keep": 1}
        if hasattr(x, "__dict__") and not hasattr(type(x), "__slots__"):
            node = {"o": f"{type(x).__module__}:{type(x).__qualname__}", "v": []}
            self._memo(x, node)
            skip = () if type(x).__name__ in FULL_STATE else SKIP_ATTRS
            for k, v in vars(x).items():
                node["v"].append([k, {"keep": 1} if k in skip else self.enc(v)])
            return node
        raise Unsupported(f"state leaf of type {type(x).__module__}.{type(x).__name__}")

    def _memo(self, x, node):
        i = len(self.memo)
        self.memo[id(x)] = i
        self.refs.append(x)
        node["id"] = i
        return node


class _Dec:
    def __init__(self, blobs: dict, device=None, prebuilt: dict | None = None):
        self.blobs, self.device, self.memo, self.prebuilt = blobs, device, {}, prebuilt or {}

    def dec(self, sk, tpl=_MISSING):
        if sk is None:
            return None
        if "s" in sk:
            return sk["s"]
        if "b" in sk:
            return bool(sk["b"])
        if "r" in sk:
            return self.memo[sk["r"]]
        if "keep" in sk:
            if tpl is _MISSING:
                raise ValueError("a kept (non-state) member has no template to come from")
            return tpl                                                 # None too: a lazy member (MlaDsaState.attn) the next run rebuilds from the weights
        if "a" in sk:
            if sk["a"] in self.prebuilt:
                out = self.prebuilt[sk["a"]]
            else:
                out = _from_bytes(sk["k"], self.blobs[sk["a"]], sk["dt"], sk["sh"], self.device)
            self.memo[sk["id"]] = out
            return out
        if "d" in sk:
            out = {}
            self.memo[sk["id"]] = out
            for ks, vs in sk["d"]:
                k = self.dec(ks)
                out[k] = self.dec(vs, tpl.get(k, _MISSING) if isinstance(tpl, dict) else _MISSING)
            return out
        if "l" in sk:
            items = []
            if not sk["t"]:
                self.memo[sk["id"]] = items
            for i, vs in enumerate(sk["l"]):
                t = tpl[i] if isinstance(tpl, (list, tuple)) and i < len(tpl) else _MISSING
                items.append(self.dec(vs, t))
            if sk["t"]:
                items = tuple(items)
                self.memo[sk["id"]] = items
            return items
        if "set" in sk:
            vals = [self.dec(v) for v in sk["set"]]
            return frozenset(vals) if sk["f"] else set(vals)
        if "o" in sk:
            mod, qual = sk["o"].split(":", 1)
            if tpl is not _MISSING and tpl is not None and f"{type(tpl).__module__}:{type(tpl).__qualname__}" == sk["o"]:
                obj = copy.copy(tpl)                                  # the template supplies the kept members (weights / kernels); state is overwritten
            else:
                cls = importlib.import_module(mod)
                for part in qual.split("."):
                    cls = getattr(cls, part)
                obj = cls.__new__(cls)
                tpl = _MISSING
            self.memo[sk["id"]] = obj
            for k, vs in sk["v"]:
                try:
                    v = self.dec(vs, getattr(tpl, k, _MISSING) if tpl is not _MISSING else _MISSING)
                except ValueError as e:
                    raise ValueError(f"{qual.split('.')[-1]}.{k}: {e}") from None    # the path of the member that failed, in the drop notice
                object.__setattr__(obj, k, v)                          # frozen dataclasses too
            return obj
        raise ValueError(f"bad skeleton node {sorted(sk)}")


def _tree_bytes(tree) -> int:
    """array bytes a tree holds, read from the shapes (no device sync, no copy)"""
    if isinstance(tree, dict):
        return sum(_tree_bytes(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(_tree_bytes(v) for v in tree)
    return int(getattr(tree, "nbytes", 0) or 0)


def encode(tree):
    e = _Enc()
    return e.enc(tree), e.resolve()


def decode(skel, blobs: dict, template=None, device=None, prebuilt=None):
    return _Dec(blobs, device, prebuilt).dec(skel, _MISSING if template is None else template)


# ------------------------------------------------------------------------------------------------------------------ file format
# ------------------------------------------------------------------------------------------------------------------ store
def default_root() -> str:
    """V1 Mac default: <user cache>/kyojin/kvdisk (macOS ~/Library/Caches, else XDG_CACHE_HOME or ~/.cache)"""
    if os.uname().sysname == "Darwin":
        base = os.path.expanduser("~/Library/Caches")
    else:
        base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "kyojin", "kvdisk")


CLOSE_S = 900.0
QUEUE_BYTES = 4 * GIB           # host copies waiting for the writer beyond two checkpoints
PRE_MIN = 16                    # prefetched checkpoints held for queued requests (more with more slots: 2 a slot)
PRE_BYTES = 8 * GIB             # their host bytes, past the first PRE_ALWAYS of them
PRE_ALWAYS = 6
PRE_STALE_S = 60.0              # with no place left, a read unclaimed for this long gives its place up (a later claim reads the file again)


class KvDisk(RestoreCost):
    """Checkpoints under root/<namespace hash>/, stored as content-addressed pages (V1 CUDA page dedupe, V1 Mac delta chain): every array of a
    checkpoint is cut into `page`-byte pages named by their blake2b; a new checkpoint file holds only the pages no live file of its namespace
    holds yet and lists the files it reads the others from (deps). A chat that grows turn after turn writes only its new rows plus the pages of
    the states that changed (recurrent / ring); the unused tail of a fixed-capacity buffer is one shared zero page. No layout knowledge needed.

    cap_bytes: byte cap of the whole root (0 = none), least recently used first; a file other live files read pages from goes only after them
    (loads and writes touch their deps), the newest PIN_SHORT short roots (n < block: a system preamble) are kept out of eviction (V1
    pins.auto.json). floor_bytes: free space that must remain on the volume. block: a chain is checkpointed again only once it grew by `block`
    tokens. writer: files are written on a background thread (the engine pays the device -> host copy); flush() waits for it."""

    def __init__(self, root: str, ns: dict, cap_bytes: int = 0, floor_bytes: int = 0, block: int = 8192, min_tokens: int = 1,
                 writer: bool = True, log=None, page: int | None = None):
        self.root = os.path.abspath(os.path.expanduser(root))
        self.cap, self.floor, self.block, self.min_tokens = int(cap_bytes), int(floor_bytes), int(block), int(min_tokens)
        self.page = int(page or PAGE)
        self.tail = max(1, min(self.block, 256))   # growth (tokens) that re-checkpoints a prompt end
        self.log = log or (lambda *_: None)
        self.ns_info = {**ns, "version": VERSION}
        self.ns = hashlib.blake2b(json.dumps(self.ns_info, sort_keys=True, default=str).encode(), digest_size=8).hexdigest()
        self.dir = os.path.join(self.root, self.ns)
        os.makedirs(self.dir, exist_ok=True, mode=0o700)
        try:
            os.chmod(self.dir, 0o700)               # conversations: also the files an older version left readable by all
        except OSError:
            pass                                    # a folder of another owner
        info = os.path.join(self.dir, "namespace.json")
        if not os.path.exists(info):
            tmp = os.path.join(self.dir, f".{uuid.uuid4().hex}.json{TMP}")
            with open(tmp, "w") as f:
                json.dump(self.ns_info, f, indent=1, sort_keys=True, default=str)
            os.replace(tmp, info)
        self.lock = threading.RLock()
        self.index: dict = {}                       # (n, digest hex) -> {path, size, deps (file paths), n}
        self.pages: dict = {}                       # page hash -> (path, offset in file, length)
        self._index_gen = 0                         # monotonic counter bumped whenever index changes
        self._peek_cache: collections.OrderedDict = collections.OrderedDict()
        self.stats = dict(saved=0, bytes_saved=0, save_s=0.0, loaded=0, bytes_loaded=0, load_s=0.0, hits=0, misses=0, evicted=0, bad=0,
                          skipped_cap=0, skipped_floor=0, skipped_busy=0, skipped_unsupported=0, skipped_block=0, skipped_slow=0, pages_shared=0, coalesced=0, errors=0)
        self._pre: dict = {}                        # (n, digest hex) -> Future of load(): the restore of a queued request, read while others decode
        self._pool = None
        self._pre_cost: dict = {}                   # key of _pre -> (bytes, time asked)
        self.pre_max = PRE_MIN
        self._pending: collections.deque | None = None
        self._writing: dict | None = None
        self._closing = False
        self._qcv = threading.Condition(self.lock)
        self._qbytes = 0                            # host bytes of the checkpoints handed to the writer and not written yet
        self._thread = None
        if writer:
            self._pending = collections.deque()     # bounded by save(): 2 checkpoints, more while they are small together; same-chain entries coalesce
            self._thread = threading.Thread(target=self._run, name="kyojin-kv-disk", daemon=True)
            self._thread.start()
        self._scan()

    # -- modes
    @staticmethod
    def off() -> bool:
        return env_flag("KYOJIN_KV_DISK_OFF")

    @staticmethod
    def read_only() -> bool:
        return env_flag("KYOJIN_KV_DISK_RO")

    # -- index
    def _scan(self) -> None:
        found: list = []
        skip: set = set()
        for f in sorted(os.listdir(self.dir)):
            p = os.path.join(self.dir, f)
            if f.endswith(TMP):
                _unlink(p)                                            # a write a crash interrupted
            elif f.endswith(SUFFIX):
                try:
                    head, tens, base = read_header(p)
                    if head.get("version") != VERSION or head.get("ns") != self.ns or head.get("kind") != "pages":
                        raise ValueError("other version / namespace")
                    size = os.path.getsize(p)
                    if size != base + int(head["data_bytes"]):
                        raise ValueError(f"size {size} != header {base + int(head['data_bytes'])} (truncated?)")
                    found.append((p, head, tens, base, size))
                except PermissionError:                                # another account wrote it (files are 0600): not ours to delete
                    self.log(f"kv-disk: {f} belongs to another account: left alone, not used")
                    skip.add(p)
                except Exception as e:                                 # noqa: BLE001
                    self._bad(p, f"unreadable at start ({type(e).__name__})")
        while more := {a[0] for a in found if a[0] not in skip and any(os.path.join(self.dir, d) in skip for d in a[1].get("deps", []))}:
            skip |= more                                              # what reads pages from such a file is not used either, and stays
        for a in found:                                               # after the choice: a page is credited to a file that is used
            if a[0] not in skip:
                self._add(*a)
        with self.lock:                                               # a file whose deps are gone cannot load: drop it now
            for k, e in list(self.index.items()):
                if any(not os.path.exists(d) for d in e["deps"]):
                    self._bad(e["path"], "a file it reads pages from is gone")

    def _add(self, path, head, tens, base, size) -> None:
        with self.lock:
            for name, ent in tens.items():
                a, b = ent["data_offsets"]
                self.pages.setdefault(name[1:], (path, base + a, b - a))
            self.index[(int(head["n"]), head["digest"])] = dict(path=path, size=size, n=int(head["n"]),
                                                                deps=[os.path.join(self.dir, d) for d in head.get("deps", [])],
                                                                end=bool((head.get("meta") or {}).get("end")))
            self._index_gen += 1
            self._peek_cache.clear()

    def _drop_path(self, path) -> list:
        """forget a file (index + its pages); returns the files that read pages from it"""
        with self.lock:
            for k, e in list(self.index.items()):
                if e["path"] == path:
                    del self.index[k]
            for h, loc in list(self.pages.items()):
                if loc[0] == path:
                    del self.pages[h]
            self._index_gen += 1
            self._peek_cache.clear()
            return [e["path"] for e in self.index.values() if path in e["deps"]]

    def _bad(self, path: str, why: str) -> None:
        self.stats["bad"] += 1
        self.log(f"kv-disk: dropping {os.path.basename(path)}: {why}")
        _unlink(path)
        for child in self._drop_path(path):                            # their pages are gone with it
            self._bad(child, f"reads pages from {os.path.basename(path)}")

    def clear(self) -> int:
        """delete every checkpoint of this namespace (queued writes first, so none lands after); returns the number of files removed"""
        self.flush()
        with self.lock:
            paths = [e["path"] for e in self.index.values()]
            self.index.clear()
            self.pages.clear()
            self._index_gen += 1
            self._peek_cache.clear()
        for p in paths:
            _unlink(p)
        self.log(f"kv-disk: cleared {len(paths)} file(s) of {self.dir}")
        return len(paths)

    def bytes(self) -> int:
        with self.lock:
            return sum(e["size"] for e in self.index.values())

    def __len__(self) -> int:
        return len(self.index)

    # -- lookup
    def peek(self, ids, above: int = 0, below: int | None = None) -> int:
        """length of the longest checkpoint that is a proper prefix of ids (n < len(ids): one token is left to prefill) and longer than
        `above`, from the index only (no file read); 0 = none"""
        if self.off():
            return 0
        top = len(ids) if below is None else min(len(ids), below)
        if top <= max(0, above):
            return 0
        with self.lock:
            if not any(above < k[0] < top for k in self.index):
                return 0
            gen = self._index_gen
        id_sig = digest(ids, top)
        ck = (gen, int(above), top, id_sig)
        with self.lock:
            if self._index_gen == gen:
                hit = self._peek_cache.get(ck)
                if hit is not None:
                    self._peek_cache.move_to_end(ck)
                    return hit
            gen = self._index_gen
            lens = sorted({k[0] for k in self.index if above < k[0] < top})
            keys = set(self.index)
        ans = 0
        for n, dg in reversed(prefix_digests(ids, lens) if lens else []):
            if (n, dg.hex()) in keys:
                ans = n
                break
        with self.lock:
            if self._index_gen == gen:
                ck = (gen, int(above), top, id_sig)
                self._peek_cache[ck] = ans
                self._peek_cache.move_to_end(ck)
                while len(self._peek_cache) > 256:
                    self._peek_cache.popitem(last=False)
        return ans

    # -- is a restore worth its time
    def _faster(self, ids, n: int, above: int = 0) -> bool:
        """is restoring the checkpoint of ids[:n] faster than reading its rows past `above` (RestoreCost)? A state read whole weighs the same
        after a few hundred rows as after thousands"""
        with self.lock:
            e = self.index.get((n, digest(ids, n).hex()))
        return e is None or self._pays(e["size"], n - above)

    def worth(self, ids, n: int, above: int = 0) -> bool:
        """at admission: False = the request reads its prompt, and what was read ahead for it (prefetch) goes"""
        if self._faster(ids, n, above):
            return True
        self.stats["skipped_slow"] += 1
        with self.lock:
            fut = self._pre.pop((n, digest(ids, n).hex()), None)
        if fut is not None:
            fut.stop.set()
            fut.cancel()
        return False

    def _pending_keys_locked(self) -> list:
        out = [(e["n"], e["dg"]) for e in self._pending] if self._pending else []
        if self._writing is not None:
            out.append((self._writing["n"], self._writing["dg"]))
        return out

    def depth(self, ids, upto: int) -> int:
        """the longest checkpoint of this chain with n <= upto (0 = none), including queued/in-flight writes"""
        with self.lock:
            keys = set(self.index)
            keys.update(self._pending_keys_locked())
            lens = sorted({k[0] for k in keys if 0 < k[0] <= upto})
        for n, dg in reversed(prefix_digests(ids, lens) if lens else []):
            if (n, dg.hex()) in keys:
                return n
        return 0

    def prefetch_room(self, slots: int) -> None:
        """size the prefetch queue for an engine of `slots` lanes"""
        self.pre_max = max(PRE_MIN, 2 * int(slots or 0))

    def _pre_admit(self, key) -> bool:
        """(under the lock) a place for one more read. Full: the oldest unclaimed reads older than PRE_STALE_S go, oldest first, until it fits;
        else the NEW one is refused, the earlier reads belong to requests served first"""
        now = time.time()
        for k in [k for k in self._pre_cost if k not in self._pre]:
            del self._pre_cost[k]
        e = self.index.get(key) or {}
        size = sum(int((x or {}).get("size", 0)) for x in [e, *(self._by_path(p) for p in e.get("deps", ()))])
        held = sum(s for s, _ in self._pre_cost.values())
        while len(self._pre) >= self.pre_max or (len(self._pre) >= PRE_ALWAYS and held + size > PRE_BYTES):
            old = next((k for k, (_, t) in self._pre_cost.items() if now - t > PRE_STALE_S), None)   # insertion order: oldest first
            if old is None:
                return False
            held -= self._pre_cost[old][0]
            self._drop_read(old)
        self._pre_cost[key] = (size, now)
        return True

    def _drop_read(self, key) -> bool:
        """(under the lock) the read ahead of `key` is not wanted: a queued one never starts, a running one stops at its next page and
        gives its memory back itself. True: it had ended, the caller has its pages to give back."""
        fut = self._pre.pop(key, None)
        self._pre_cost.pop(key, None)
        if fut is None:
            return False
        done = fut.done()
        fut.stop.set()
        fut.cancel()
        return done

    def forget(self, ids) -> None:
        """the request of `ids` is over: a read of its checkpoint that no restore took (the session still held those rows) goes, raw pages
        and all. Kept, it held a whole checkpoint in host RAM until a later read needed the place (163 K tokens: 1.7 GB)."""
        with self.lock:
            keys = [k for k in self._pre if k[0] <= len(ids)]
        if not keys:
            return
        mine = {n: d.hex() for n, d in prefix_digests(ids, sorted({n for n, _ in keys}))}
        with self.lock:
            ended = [self._drop_read(k) for k in keys if mine.get(k[0]) == k[1]]
        if any(ended):
            _trim_host()

    def _by_path(self, path):
        return next((e for e in self.index.values() if e.get("path") == path), None)

    def prefetch(self, ids, template=None, device=None) -> int:
        """at submit (any thread): read the pages of the deepest checkpoint of ids on a background thread (raw bytes only: framework arrays are
        built by the caller's thread, an MLX stream is per thread), so the restore at admission is a decode, not an SSD read, and the restores of
        several queued requests overlap each other and the running lanes. Returns n (0 = nothing)."""
        if self.off():
            return 0
        n = self.peek(ids)
        if not n or not self._faster(ids, n):
            return 0
        key = (n, digest(ids, n).hex())
        with self.lock:
            if key in self._pre:
                return n
            if self._pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="kyojin-kv-pre")
            if not self._pre_admit(key):                               # bounded RAM
                return 0
            stop = threading.Event()
            fut = self._pre[key] = self._pool.submit(self._warm, key, stop)
            fut.stop = stop
        return n

    def _warm(self, key, stop) -> dict:
        """{page hash: verified raw bytes} of the checkpoint `key`; {} on any problem (the load then reads and judges the file itself) and
        once `stop` is set (the read is not wanted any more)"""
        out, files = {}, {}
        try:
            with self.lock:
                e = self.index.get(key)
                pages = dict(self.pages) if e is not None else {}
            if e is None:
                return out
            head, _, _ = read_header(e["path"])
            for leaf in head["leaves"].values():
                for h in _unrle(leaf["pages"]):
                    if stop.is_set():
                        out.clear()
                        _trim_host()
                        return out
                    if h in out:
                        continue
                    loc = pages.get(h)
                    if loc is None:
                        return {}
                    path, at, ln = loc
                    f = files.get(path) or files.setdefault(path, open(path, "rb"))
                    f.seek(at)
                    raw = f.read(ln)
                    if len(raw) != ln or hashlib.blake2b(raw, digest_size=16).hexdigest() != h:
                        return {}
                    out[h] = raw
            return out
        except Exception:                                              # noqa: BLE001
            return {}
        finally:
            for f in files.values():
                f.close()

    def load(self, ids, n: int, template=None, device=None):
        """(tree, extras tree) of the checkpoint of ids[:n]; None when it is missing or unreadable (a bad file is deleted)"""
        with self.lock:
            fut = self._pre.pop((n, digest(ids, n).hex()), None)
        warm = None
        if fut is not None and not fut.cancelled():
            try:
                warm = fut.result()
            except Exception:                                          # noqa: BLE001
                warm = None
        out = self._load(ids, n, template, device, warm)
        warm = fut = None                                             # the raw pages and the host arrays are all on the card now
        _trim_host()
        return out

    def _load(self, ids, n: int, template=None, device=None, warm=None):
        key = (n, digest(ids, n).hex())
        with self.lock:
            e = self.index.get(key)
            pages = dict(self.pages) if e is not None else {}
        if e is None:
            return None
        t0 = time.time()
        culprit = e["path"]
        try:
            head, _, _ = read_header(e["path"])
            if head.get("ns") != self.ns or head.get("digest") != key[1] or int(head.get("n", -1)) != n:
                raise ValueError("head does not match its key")
            blobs, prebuilt, files = {}, {}, {}
            leaf_meta = {}
            _collect_leaf_meta(head["skel"], leaf_meta)
            if head.get("extras") is not None:
                _collect_leaf_meta(head["extras"], leaf_meta)

            def page_reader(h):
                nonlocal culprit
                if warm and h in warm:
                    return warm[h]
                loc = pages.get(h)
                if loc is None:
                    raise ValueError(f"page {h[:8]} has no file")
                path, at, ln = loc
                culprit = path
                f = files.get(path) or files.setdefault(path, open(path, "rb"))
                f.seek(at)
                raw = f.read(ln)
                if len(raw) != ln or hashlib.blake2b(raw, digest_size=16).hexdigest() != h:
                    raise ValueError(f"page {h[:8]} of {os.path.basename(path)} does not match its hash")
                return raw

            loaded_bytes = 0
            try:
                for name, leaf in head["leaves"].items():
                    size = int(leaf["size"])
                    meta = leaf_meta.get(name)
                    open_leaf = getattr(_codec(meta[0]), "open_leaf", None) if meta is not None else None
                    if open_leaf is not None:                         # the codec fills its own (device) buffer page by page
                        put, done, into = *open_leaf(meta[1], meta[2], size), prebuilt
                    else:
                        put, done, into = *_host_leaf(size), blobs
                    off = 0
                    for h in _unrle(leaf["pages"]):
                        raw = page_reader(h)
                        if off + len(raw) > size:
                            raise ValueError("pages do not fill the array")
                        put(off, raw)
                        off += len(raw)
                    if off != size:
                        raise ValueError("pages do not fill the array")
                    into[name] = done()
                    loaded_bytes += size
                    culprit = e["path"]
            finally:
                for f in files.values():
                    f.close()
            tpl, xtpl = template if isinstance(template, tuple) else (template, None)
            tree = decode(head["skel"], blobs, tpl, device, prebuilt=prebuilt)
            extras = decode(head["extras"], blobs, xtpl, device, prebuilt=prebuilt) if head.get("extras") is not None else None
        except FileNotFoundError:
            for child in self._drop_path(culprit):
                self._bad(child, f"reads pages from the missing {os.path.basename(culprit)}")
            self._drop_path(e["path"])
            return None
        except Exception as ex:                                       # noqa: BLE001  (a bad file costs a prefill, never the request)
            self._bad(culprit, f"not usable ({type(ex).__name__}: {str(ex)[:80]})")
            if culprit != e["path"] and os.path.exists(e["path"]):
                self._bad(e["path"], "a page it reads is bad")
            return None
        for p in [e["path"], *e["deps"]]:
            _touch(p)                                                  # LRU: a hit uses the whole set of files it reads
        self.stats["hits"] += 1
        self.stats["loaded"] += 1
        self.stats["bytes_loaded"] += loaded_bytes
        self.stats["load_s"] += time.time() - t0
        return tree, extras

    def lookup(self, ids, above: int = 0, below: int | None = None, template=None, device=None):
        """(n, tree, extras) of the longest usable checkpoint (a bad one falls back to the next shorter), or (0, None, None)"""
        top = below
        while True:
            n = self.peek(ids, above=above, below=top)
            if not n:
                self.stats["misses"] += 1
                return 0, None, None
            got = self.load(ids, n, template=template, device=device)
            if got is not None:
                return n, got[0], got[1]
            top = n

    # -- save
    def has(self, ids, n: int) -> bool:
        key = (n, digest(ids, n).hex())
        with self.lock:
            if key in self.index:
                return True
            return key in self._pending_keys_locked()

    def is_end(self, ids, n: int) -> bool:
        """the checkpoint of ids[:n] is a prompt-end mark (written by end_of_request at whatever length the prompt had, not on the chunk grid)"""
        with self.lock:
            e = self.index.get((n, digest(ids, n).hex()))
        return bool(e and e.get("end"))

    def wants(self, ids, n: int, end: bool = False, force_tail: bool = False) -> bool:
        """a checkpoint of ids[:n] would be written: tier writable, n long enough, and the chain grew by `block` since its deepest checkpoint
        (a chat turn of a few hundred tokens does not rewrite its state; the RAM prefix cache serves the live conversation).
        end: marks an off-grid prompt-end checkpoint (restorable at its own length).
        force_tail: allow short growth >= `tail` (used on eviction, idle, and shutdown leaf flushes)."""
        if self.off() or self.read_only() or n < self.min_tokens or n > len(ids):
            return False
        d = self.depth(ids, n)
        if d == n:
            return False
        if d and n - d < (self.tail if force_tail else self.block):
            self.stats["skipped_block"] += 1
            return False
        return True

    def save(self, ids, n: int, tree, extras=None, meta: dict | None = None, end: bool = False, force_tail: bool = False) -> bool:
        """checkpoint of the first n tokens (the tree is the state after exactly ids[:n]). The tree is encoded now (device -> host copy on the
        caller's thread: the live state may change right after), pages are hashed and written by the writer thread. False = not written."""
        if not self.wants(ids, n, end=end, force_tail=force_tail):
            return False
        if end:
            meta = {**(meta or {}), "end": True}
        if _has_key(tree, "_ring"):                                    # SWA ring KV (row = position % cap): not a positional prefix, never checkpointed
            self.stats["skipped_unsupported"] += 1
            return False
        if self._pending is not None:                                  # refuse BEFORE encode: a long context's state is GiB to copy to the host
            size = _tree_bytes(tree) + _tree_bytes(extras)
            with self.lock:
                if self._closing:
                    return False
                kept, freed, dropped = self._coalesce_plan_locked(ids, n)
                full = self._full_after_coalesce(size, kept, freed, dropped)
            if full:
                return self._skip_busy(n)
        dg = digest(ids, n).hex()
        try:
            e = _Enc()
            skel, xskel = e.enc(tree), None
            if extras is not None:
                xe = _Enc()
                xe.blobs, xe.held = e.blobs, e.held                    # one blob namespace (and one read) for both trees
                xskel = xe.enc(extras)
                e = xe
            blobs = e.resolve()
        except Unsupported as ex:
            self.stats["skipped_unsupported"] += 1
            if self.stats["skipped_unsupported"] == 1:
                self.log(f"kv-disk: this state cannot be checkpointed ({ex}); the disk tier stays idle")
            return False
        head = dict(version=VERSION, kind="pages", ns=self.ns, n=int(n), digest=dg, skel=skel, extras=xskel, meta=meta or {}, created=time.time())
        job = (n, dg, blobs, head)
        if self._pending is None:
            return self._write(job)
        size = sum(memoryview(raw).nbytes for _, raw in blobs)
        with self.lock:
            if self._closing:
                return False
            kept, freed, dropped = self._coalesce_plan_locked(ids, n)
            full = self._full_after_coalesce(size, kept, freed, dropped)
            if not full:
                if dropped:
                    self._pending = kept
                    self._qbytes -= freed
                    self.stats["coalesced"] += dropped
                self._pending.append({"n": int(n), "dg": dg, "job": job, "size": size})
                self._qbytes += size
                self._qcv.notify()
        if full:
            return self._skip_busy(n)
        return True

    def _coalesce_plan_locked(self, ids, n: int) -> tuple:
        """compute (remaining deque, bytes freed, dropped count) for same-chain pending entries with length <= n without mutating state (under self.lock)"""
        if not self._pending:
            return self._pending, 0, 0
        lens = sorted({e["n"] for e in self._pending if 0 < e["n"] <= n})
        if not lens:
            return self._pending, 0, 0
        pds = {ln: dg.hex() for ln, dg in prefix_digests(ids, lens)}
        freed, dropped = 0, 0
        kept = collections.deque()
        for e in self._pending:
            if e["n"] in pds and pds[e["n"]] == e["dg"]:
                freed += e["size"]
                dropped += 1
            else:
                kept.append(e)
        return kept, freed, dropped

    def _full_after_coalesce(self, size: int, kept, freed: int, dropped: int) -> bool:
        """check queue capacity using post-coalesce pending/qbytes (falls back to 1-arg _full if monkeypatched in tests)"""
        if not dropped:
            return self._full(size)
        try:
            return self._full(size, pending=len(kept), qbytes=self._qbytes - freed)
        except TypeError:
            return self._full(size)

    def _full(self, size: int, *, pending: int | None = None, qbytes: int | None = None) -> bool:
        """the writer takes no more (call under the lock). A wave's lanes end together: every one of them is a conversation"""
        n_pend = len(self._pending) if pending is None else pending
        qb = self._qbytes if qbytes is None else qbytes
        unfinished = n_pend + (1 if self._writing is not None else 0)
        return unfinished >= 3 and qb + size > QUEUE_BYTES

    def _skip_busy(self, n: int) -> bool:
        self._skip("busy", f"checkpoint n={n} dropped: the writer is still busy with earlier ones (the SSD is behind)")   # never stall the engine
        return False

    def _run(self) -> None:
        while True:
            with self.lock:
                while not self._pending and not self._closing:
                    self._qcv.wait()
                if not self._pending and self._closing:
                    return
                entry = self._pending.popleft()
                self._writing = entry
            try:
                self._write(entry["job"])
            except Exception as ex:                                    # noqa: BLE001
                self.stats["errors"] += 1
                self.log(f"kv-disk: write failed ({type(ex).__name__}: {str(ex)[:100]})")
            finally:
                # the job holds the host copy of the whole state: freed and given back BEFORE anyone who waits for the writer is told it is idle.
                # A caller of flush() may end the process next, and a tensor freed by this daemon thread then aborts it (terminate called ...)
                entry.pop("job")
                _trim_host()
                with self.lock:
                    self._qbytes -= entry["size"]
                    self._writing = None
                    if not self._pending:
                        self._qcv.notify_all()

    def _skip(self, why: str, msg: str) -> None:
        """a checkpoint that is not written is counted, and said: the first time per reason, then every 100th (a silent tier looked like a broken one)"""
        k = "skipped_" + why
        self.stats[k] = self.stats.get(k, 0) + 1
        if self.stats[k] == 1 or self.stats[k] % 100 == 0:
            self.log(f"kv-disk: {msg} [{k}={self.stats[k]}]")

    def free_note(self) -> str | None:
        """a startup line when the volume is already under the free-space floor (no checkpoint would be written)"""
        if not self.floor:
            return None
        try:
            st = os.statvfs(self.dir)
        except OSError:
            return None
        free = st.f_bavail * st.f_frsize
        if free >= self.floor:
            return None
        return (f"kv-disk: WARNING {free / GIB:.0f} GiB free on the volume of {self.root}, under the {self.floor / GIB:.0f} GiB floor: no checkpoint "
                "is written until space is freed (KYOJIN_KV_DISK_FLOOR_GIB=0 or a lower value moves the floor)")

    def flush(self) -> None:
        if self._pending is None:
            return
        with self.lock:
            while self._pending or self._writing is not None:
                self._qcv.wait()

    def close(self) -> None:
        """a clean stop writes every queued checkpoint before returning (the writer is a daemon thread: whatever is still queued when the process
        exits is lost). Bounded by CLOSE_S (900 s: a large state on an external disk); a writer still busy then is named."""
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        if self._pending is None or self._thread is None or not self._thread.is_alive():
            return
        with self.lock:
            pending = len(self._pending) + (1 if self._writing is not None else 0)
            self._closing = True
            self._qcv.notify_all()
        if pending:
            self.log(f"kv-disk: writing {pending} pending checkpoint(s) before exit")
        self._thread.join(timeout=CLOSE_S)
        if self._thread.is_alive():
            self.log("kv-disk: the writer is still busy at exit; its file stays a .partial (removed at the next start)")
        elif pending:
            self.log(f"kv-disk: {self.describe()}")

    def _write(self, job) -> bool:
        n, dg, blobs, head = job
        t0 = time.time()
        P = self.page
        leaves, own, deps, seen = {}, [], set(), set()
        with self.lock:
            known = dict(self.pages)
        for name, raw in blobs:
            hs = []
            for a in range(0, int(raw.size), P):
                pg = raw[a:a + P]
                h = hashlib.blake2b(memoryview(pg), digest_size=16).hexdigest()
                hs.append(h)
                if h in seen:
                    continue
                seen.add(h)
                loc = known.get(h)
                if loc is not None and os.path.exists(loc[0]):
                    deps.add(loc[0])
                    self.stats["pages_shared"] += 1
                else:
                    own.append(("p" + h, pg))
            leaves[name] = {"size": int(raw.size), "pages": _rle(hs)}      # runs of one page (the zero tail of a capacity buffer) are one entry
        size = sum(int(r.size) for _, r in own) + 4096
        if self.cap and size > self.cap:
            self._skip("cap", f"checkpoint n={n} needs {size / GIB:.2f} GiB, over the cap of {self.cap / GIB:.1f} GiB (KYOJIN_KV_DISK_GIB / --kv-disk-gib)")
            return False
        for d in deps:
            _touch(d)                                                  # now read by a new file: younger than anything LRU removes first
        self._evict(need=size, keep=deps)
        if any(not os.path.exists(d) for d in deps):
            self._skip("cap", f"checkpoint n={n}: the cap of {self.cap / GIB:.1f} GiB cannot keep the pages it shares (KYOJIN_KV_DISK_GIB)")
            return False
        if self.floor:
            try:
                st = os.statvfs(self.dir)
                if st.f_bavail * st.f_frsize - size < self.floor:
                    self._skip("floor", f"checkpoint n={n} not written: {st.f_bavail * st.f_frsize / GIB:.0f} GiB free on the volume, the floor keeps "
                                        f"{self.floor / GIB:.0f} GiB (KYOJIN_KV_DISK_FLOOR_GIB; 0 = no floor)")
                    return False
            except OSError: pass
        path = os.path.join(self.dir, f"{n:09d}-{dg}{SUFFIX}")
        head = {**head, "leaves": leaves, "deps": sorted(os.path.basename(d) for d in deps)}
        size = write_file(path, own, head)
        h2, tens, base = read_header(path)
        self._add(path, h2, tens, base, size)
        self._evict(keep={path, *deps})
        self.stats["saved"] += 1
        self.stats["bytes_saved"] += size
        self.stats["save_s"] += time.time() - t0
        self.log(f"kv-disk: wrote n={n} {size} bytes in {(time.time() - t0) * 1e3:.0f} ms ({os.path.basename(path)})")   # one line per checkpoint
        return True

    def _all_files(self) -> list:
        """(mtime, path, size) of every checkpoint under the root (all namespaces share the cap)"""
        out = []
        try:
            subs = os.listdir(self.root)
        except OSError:
            return out
        for d in subs:
            p = os.path.join(self.root, d)
            if not os.path.isdir(p):
                continue
            try:
                names = os.listdir(p)
            except OSError:                                           # the folder of another account
                continue
            for f in names:
                if f.endswith(SUFFIX):
                    fp = os.path.join(p, f)
                    try:
                        st = os.stat(fp)
                    except OSError:
                        continue
                    out.append((st.st_mtime, fp, st.st_size))
        return out

    def pinned(self) -> set:
        """the newest PIN_SHORT short roots (n < block) and the files they read: kept out of eviction (V1 pins.auto.json)"""
        with self.lock:
            short = [e for e in self.index.values() if e["n"] < self.block]
        short.sort(key=lambda e: _mtime(e["path"]), reverse=True)
        out = set()
        for e in short[:PIN_SHORT]:
            out.add(e["path"])
            out.update(e["deps"])
        return out

    def _evict(self, need: int = 0, keep=()) -> None:
        if not self.cap:
            return
        files = self._all_files()
        tot = sum(f[2] for f in files)
        if tot + need <= self.cap:
            return
        safe = set(keep) | self.pinned()
        with self.lock:
            readers = {}
            for e in self.index.values():
                for d in e["deps"]:
                    readers.setdefault(d, set()).add(e["path"])
        gone = set()
        for _, fp, sz in sorted(files):
            if tot + need <= self.cap:
                break
            if fp in safe or fp in gone or readers.get(fp, set()) - gone:
                continue                                               # a file live files read pages from goes after them
            _unlink(fp)
            gone.add(fp)
            tot -= sz
            self.stats["evicted"] += 1
            self._drop_path(fp)

    def describe(self) -> str:
        s = self.stats
        return (f"kv-disk {self.dir}: {len(self.index)} files {self.bytes() / MIB:.0f} MiB (cap {self.cap / GIB:.0f} GiB), saved {s['saved']} "
                f"({s['bytes_saved'] / MIB:.0f} MiB), hits {s['hits']} misses {s['misses']}, evicted {s['evicted']} bad {s['bad']}")

    def status(self) -> dict:
        return {"kv_disk_files": len(self.index), "kv_disk_bytes": self.bytes(), "kv_disk_hits": self.stats["hits"],
                "kv_disk_written": self.stats["saved"], "kv_disk_bytes_written": self.stats["bytes_saved"], "kv_disk_evicted": self.stats["evicted"],
                "kv_disk_bad": self.stats["bad"]}


def _rle(hs: list) -> list:
    out = []
    for h in hs:
        if out and out[-1][0] == h:
            out[-1][1] += 1
        else:
            out.append([h, 1])
    return out


def _unrle(runs: list):
    for h, k in runs:
        for _ in range(int(k)):
            yield h


# ------------------------------------------------------------------------------------------------------------------ open from the env
def from_env(backend: str, pack: str | None, chunk: int | None = None, log=print, **extra):
    """the tier of a served engine, or None. KYOJIN_KV_DISK=DIR (--kv-disk) turns it on; on MLX it is on by default under default_root()
    (V1 Mac parity), on torch only with a directory (V1 CUDA / ROCm parity: EXL3_PREFIX_DISK_DIR). KYOJIN_KV_DISK_OFF=1 (--no-kv-disk) wins.
    KYOJIN_KV_DISK_GIB (--kv-disk-gib): cap, default 100 on MLX, 30 on torch; KYOJIN_KV_DISK_BLOCK (--kv-disk-block): tokens between MLX
    checkpoints (default 8192, rounded up to the chunk); KYOJIN_KV_DISK_FLOOR_GIB: free space kept (default 60 on torch, 0 on MLX)."""
    if env_flag("KYOJIN_KV_DISK_OFF"):
        return None
    root = settings.get("KYOJIN_KV_DISK")
    d = disk_defaults(backend)
    if not root:
        if not d["on_by_default"]:
            return None
        root = default_root()
    gib = env_float("KYOJIN_KV_DISK_GIB", d["gib"])
    floor = env_float("KYOJIN_KV_DISK_FLOOR_GIB", d["floor_gib"])
    block = int(env_float("KYOJIN_KV_DISK_BLOCK", 8192))
    if chunk:
        block = max(chunk, -(-block // chunk) * chunk)
    min_tokens = int(env_float("KYOJIN_KV_DISK_MIN", d["min_tokens"]))
    try:
        disk = KvDisk(root, namespace(backend, pack, chunk, **extra), cap_bytes=int(gib * GIB), floor_bytes=int(floor * GIB), block=block,
                      min_tokens=min_tokens, log=log)
    except OSError as e:
        log(f"kv-disk: {root} not usable ({e}); running without the disk tier")
        return None
    log(f"kv-disk: {disk.describe()} (block {disk.block})")
    if (note := disk.free_note()):
        log(note)
    return disk


# ------------------------------------------------------------------------------------------------------------------ adapters (re-exports)
from kyojin_core.engine.kv_disk_adapters import (  # noqa: E402, F401
    _DROP,
    _ROWS,
    _count,
    _has_key,
    _norm,
    _plain,
    _rows_in_place,
    _session_device,
    _session_drafter,
    _to_device,
    drafter_dump,
    drafter_restore,
    end_of_request,
    mlx_dump,
    mlx_restore,
    mlx_template,
    pool_restore,
    pool_written,
    restore_checkpoint,
    restore_deeper,
    save_checkpoint,
    torch_dump,
    torch_restore,
)


def pool_end_of_request(disk, pool, sid: int, stats=None, log=None, force_tail: bool = False) -> bool:
    """end_of_request of a torch SessionPool session: its prompt mark (sess["psnap"] = (ids[:n], snapshot)), dumped by torch_dump"""
    sess = pool.sess.get(sid) if disk is not None else None
    ps = sess.get("psnap") if sess else None
    if not ps:
        return False
    ids = list(ps[0])
    return end_of_request(disk, ids, lambda: (torch_dump(sess, len(ids)), None), stats, log, force_tail=force_tail)


def open_kv_disk(eng, args: tuple, kw: dict, on: bool = True):
    """the disk KV tier every engine opens (from_env): records the namespace on eng.ns_args (a re-open and the stats read it) and
    sets eng.disk, None when the tier is off"""
    eng.ns_args = (args, kw)
    eng.disk = from_env(*args, log=eng.log, **kw) if on else None
    return eng.disk
