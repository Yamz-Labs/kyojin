# SPDX-License-Identifier: MIT
"""llama.cpp-compatible slot persistence (F8, V1 tools/{qwen,glm}/serve.py --slot-save-path + exllamav3 generator/slot_store.py):
  GET  /slots                                   [{id: 0, n_ctx, is_processing, n_past}] (one slot: the engine's kept session)
  POST /slots/0?action=save     {"filename"}    the kept state (prompt mark on torch, the live state on MLX) -> <slot dir>/<filename>
  POST /slots/0?action=restore  {"filename"}    the file -> the kept state: the next request sharing that prefix is a prefix hit
  POST /slots/0?action=erase                    the kept state is dropped
On only with --slot-save-path DIR (KYOJIN_SLOT_SAVE_PATH). The file is the disk tier's format (engine/kv_disk.py: safetensors + JSON head, written
to a temporary name, fsynced, renamed) plus the token ids; restore refuses a file of another namespace (model, KV format, CED, chunk, backend)
naming both, like V1 refused another model_id. A filename is a plain name in the slot directory (no path, no leading dot: V1 rule).
The engine runs the action on its own thread between two requests (engine.run_exclusive): never while a request reads or writes the state."""
from __future__ import annotations

from kyojin_core import settings
import os
import time

GIB = 2 ** 30


def slot_dir() -> str | None:
    d = settings.get("KYOJIN_SLOT_SAVE_PATH")
    return os.path.abspath(os.path.expanduser(d)) if d else None


def _path(filename) -> str:
    d = slot_dir()
    if d is None:
        raise ValueError("slot save path not set (--slot-save-path DIR)")
    if not isinstance(filename, str) or not filename or os.path.basename(filename) != filename or filename.startswith("."):
        raise ValueError(f"invalid filename: {filename!r} (a plain file name inside the slot directory)")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, filename)


def save(engine, filename) -> dict:
    """runs on the engine thread: engine.slot_dump() -> (ids, tree, extras) of the kept state, or None (empty slot)"""
    from kyojin_core.engine import kv_disk as K
    path = _path(filename)
    t0 = time.perf_counter()
    got = engine.slot_dump()
    if got is None:
        raise ValueError("slot is empty (no finished request holds a reusable state)")
    ids, tree, extras = got
    ns, info = slot_namespace(engine)
    skel, blobs = K.encode(tree)
    xskel = None
    if extras is not None:
        xe = K._Enc()
        xe.blobs = blobs
        xskel = xe.enc(extras)
    head = dict(version=K.VERSION, kind="slot", ns=ns, ns_info=info, n=len(ids), ids=[int(t) for t in ids], skel=skel, extras=xskel, created=time.time())
    size = K.write_file(path, blobs, head)
    return {"id_slot": 0, "filename": filename, "n_saved": len(ids), "n_written": size, "timings": {"save_ms": (time.perf_counter() - t0) * 1e3}}


def restore(engine, filename) -> dict:
    from kyojin_core.engine import kv_disk as K
    path = _path(filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"no slot file {filename!r}")
    t0 = time.perf_counter()
    head, blobs = K.read_file(path)
    ns, info = slot_namespace(engine)
    if head.get("kind") != "slot" or head.get("version") != K.VERSION:
        raise ValueError(f"{filename!r} is not a V2 slot file")
    if head.get("ns") != ns:
        diff = sorted(k for k in set(info) | set(head.get("ns_info") or {}) if info.get(k) != (head.get("ns_info") or {}).get(k))
        raise ValueError(f"slot file {filename!r} was saved with another setup (differs in {', '.join(diff) or 'namespace'}): refused")
    tpl = engine.slot_template()
    tree = K.decode(head["skel"], blobs, tpl[0])
    extras = K.decode(head["extras"], blobs, tpl[1]) if head.get("extras") is not None else None
    n = engine.slot_load(list(head["ids"]), tree, extras)
    return {"id_slot": 0, "filename": filename, "n_restored": n, "n_read": os.path.getsize(path), "timings": {"restore_ms": (time.perf_counter() - t0) * 1e3}}


def erase(engine) -> dict:
    return {"id_slot": 0, "n_erased": int(engine.slot_erase())}


def slot_namespace(engine):
    """(hash, dict) of the engine's cache namespace: its disk tier's when it has one, else the same fields computed now"""
    from kyojin_core.engine import kv_disk as K
    d = engine.disk
    if d is not None:
        return d.ns, d.ns_info
    args = engine.ns_args
    if args is None:                                                   # an engine built without from_pack (tests): framework + chunk only
        pool = engine.pool                           # the torch engines serve from a session pool, the MLX engine has none
        args = ((("torch", None, pool.chunk) if pool is not None else ("mlx", None, engine.chunk_override)), {})
    info = {**K.namespace(*args[0], **args[1]), "version": K.VERSION}
    import hashlib
    import json
    return hashlib.blake2b(json.dumps(info, sort_keys=True, default=str).encode(), digest_size=8).hexdigest(), info


def action(engine, action_name: str, body: dict) -> dict:
    """the POST /slots/0 handler body (runs the action on the engine thread). ValueError / FileNotFoundError -> HTTP 400"""
    if slot_dir() is None:
        raise ValueError("slot save / restore is off: start the server with --slot-save-path DIR")
    if action_name not in ("save", "restore", "erase"):
        raise ValueError("action must be save, restore or erase")
    if action_name == "erase":
        fn = lambda: erase(engine)                                     # noqa: E731
    else:
        name = (body or {}).get("filename", "")
        _path(name)                                                    # a bad name is refused before the engine is stopped
        fn = (lambda: save(engine, name)) if action_name == "save" else (lambda: restore(engine, name))
    return engine.run_exclusive(fn)


def listing(engine) -> list:
    st = engine.status()
    return [{"id": 0, "n_ctx": int(engine.ctx or 0), "is_processing": bool(st.get("prefilling") or st.get("decoding")),
             "n_past": int(engine.slot_tokens())}]


class Exclusive:
    """a control item an engine queue carries: run on the engine thread between two requests, result / error handed back to the HTTP thread"""

    def __init__(self, fn):
        import threading
        self.fn, self.done, self.out, self.err = fn, threading.Event(), None, None
        self.handle = None

    def run(self):
        try:
            self.out = self.fn()
        except BaseException as e:                                     # noqa: BLE001  (re-raised on the HTTP thread)
            self.err = e
        finally:
            self.done.set()

    def wait(self, timeout: float = 600.0):
        if not self.done.wait(timeout):
            raise TimeoutError("the engine did not run the slot action in time")
        if self.err is not None:
            raise self.err
        return self.out
