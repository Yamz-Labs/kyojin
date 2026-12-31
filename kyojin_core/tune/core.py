"""Backend-agnostic self-tuner: an op declares its variants, a shape key and a validity rule; the tuner times the valid variants on the real
shapes (inline on first use, or deferred to idle time) and persists the winner per machine, keyed by validators (backend, arch, runtime
versions, op version) the way torch TunableOp keys its results file: a file written by another machine, driver or op version is ignored.

    op = Op("dense_gemm", version=1, variants={"tn": tn, "nn": nn}, reference="tn", check=Close(1e-2, 1e-2), make_inputs=inputs)
    tuner = Tuner(torch_backend())      # or mlx_backend(), CpuBackend()
    name = tuner.pick(op, key)          # the stored winner; unknown key -> the reference now, the key queued (idle mode) or timed now (first)
    y = op.variants[name](*args)
    tuner.idle(budget_s)                # the serving loop, between requests: time queued keys until the budget is spent

Store: <dir>/<op>.json = {"validators": {...}, "entries": {key: {"pick", "ms": {variant: ms}, "invalid": {variant: why}}}}. Entries =
the package seed (kyojin_core/tune/seed/<op>_<arch>.json, measured on that arch by tools/tune_seed.py) updated with the user store
($XDG_CACHE_HOME/kyojin/tune, default ~/.cache/kyojin/tune); each file counts only when its validators equal this machine's. Writes go
to the user store only (atomic, merged with entries another process wrote meanwhile). A run that must start from the seed alone (an
A/B gate arm) points XDG_CACHE_HOME at a fresh directory."""
from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

SEED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed")


def user_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "kyojin", "tune")


def seed_file(seed_dir: str, op_name: str, arch: str) -> str:
    return os.path.join(seed_dir, f"{op_name}_{arch}.json")


# ------------------------------------------------------------------------------------------------ validity
class Exact:
    """outputs equal element for element (a variant that only reorders independent work)"""
    def __call__(self, be, ref, out) -> bool:
        return be.equal(ref, out)

    def __repr__(self):
        return "exact"


@dataclass(frozen=True)
class Close:
    """|out - ref| <= atol + rtol * |ref| everywhere, ref scaled to its max magnitude (a variant that changes the accumulation order)"""
    atol: float
    rtol: float

    def __call__(self, be, ref, out) -> bool:
        return be.close(ref, out, self.atol, self.rtol)


# ------------------------------------------------------------------------------------------------ op
@dataclass
class Op:
    """name + version (bump when a variant's code changes: old winners are dropped), variants {name: fn(*inputs) -> output},
    reference = the variant that defines correct output (and runs while a key is untuned), check = Exact() / Close(atol, rtol),
    make_inputs(key) -> inputs for timing (synthetic operands of the key's shape), supports(variant, key) -> bool (optional),
    scope(key) -> context manager the timing runs in (optional: the state the op runs under when served, e.g. a library lookup table),
    margin = the fraction by which another variant must beat the reference to be picked (timing noise must not flip a route)"""
    name: str
    version: int
    variants: dict
    reference: str
    check: Callable
    make_inputs: Callable
    supports: Callable | None = None
    scope: Callable | None = None
    margin: float = 0.0

    def __post_init__(self):
        if self.reference not in self.variants:
            raise ValueError(f"op {self.name}: reference {self.reference!r} is not a variant")

    def applicable(self, key) -> list:
        return [v for v in self.variants if self.supports is None or v == self.reference or self.supports(v, key)]


def key_str(key) -> str:
    return "|".join(str(k) for k in key) if isinstance(key, (tuple, list)) else str(key)


# ------------------------------------------------------------------------------------------------ backends
class ArrayBackend:
    """the output comparisons of an array framework, over its OpTable; an adapter adds validators() and sync()"""
    framework: str

    def equal(self, a, b) -> bool:
        from kyojin_core.graph.ops import get_ops
        return bool(get_ops(self.framework).same(a, b))

    def close(self, a, b, atol, rtol) -> bool:
        from kyojin_core.graph.ops import close_scaled, get_ops
        return close_scaled(get_ops(self.framework), a, b, atol, rtol)


class CpuBackend:
    """pure-Python outputs (numbers / nested lists): tests and host-side ops"""
    name = "cpu"

    def validators(self) -> dict:
        import platform
        return {"backend": "cpu", "arch": platform.machine(), "runtime": platform.python_version()}

    def sync(self):
        pass

    def _flat(self, x):
        if isinstance(x, (list, tuple)):
            for y in x:
                yield from self._flat(y)
        else:
            yield float(x)

    def equal(self, a, b) -> bool:
        return list(self._flat(a)) == list(self._flat(b))

    def close(self, a, b, atol, rtol) -> bool:
        fa, fb = list(self._flat(a)), list(self._flat(b))
        if len(fa) != len(fb):
            return False
        scale = max((abs(v) for v in fa), default=0.0)
        return all(abs(x - y) <= atol + rtol * scale for x, y in zip(fa, fb))


# ------------------------------------------------------------------------------------------------ timing
def measure(be, fn, inputs, reps: int = 5, warm: int = 2) -> float:
    """median wall ms of fn(*inputs) between device syncs"""
    for _ in range(warm):
        fn(*inputs)
    be.sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn(*inputs)
        be.sync()
        ts.append((time.perf_counter() - t) * 1e3)
    return sorted(ts)[len(ts) // 2]


# ------------------------------------------------------------------------------------------------ store
@dataclass
class Store:
    """one JSON file per op per machine; see the module doc"""
    validators: dict
    dir: str = field(default_factory=user_dir)
    seed_dir: str = SEED_DIR

    def _files(self, op: Op) -> list:
        """[user file, seed file or None]"""
        arch = self.validators.get("arch")
        return [os.path.join(self.dir, f"{op.name}.json"), seed_file(self.seed_dir, op.name, arch) if arch and self.seed_dir else None]

    def want(self, op: Op) -> dict:
        return {**self.validators, "op": op.name, "op_version": str(op.version)}

    def _read(self, path) -> dict | None:
        try:
            d = json.load(open(path))
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) and isinstance(d.get("entries"), dict) else None

    def load(self, op: Op) -> dict:
        """seed entries updated with the user store's, each file only when its validators match this machine + op version"""
        want, out = self.want(op), {}
        user, seed = self._files(op)
        for f in (seed, user):
            d = self._read(f) if f else None
            if d is not None and d.get("validators") == want:
                out.update(d["entries"])
        return out

    def save(self, op: Op, entries: dict):
        """merge `entries` into the user file (re-read first: another process may have added keys) and replace it atomically"""
        os.makedirs(self.dir, exist_ok=True)
        path = self._files(op)[0]
        want = self.want(op)
        d = self._read(path)
        cur = dict(d["entries"]) if d is not None and d.get("validators") == want else {}
        cur.update(entries)
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump({"validators": want, "entries": cur}, f, indent=1, sort_keys=True)
        os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ tuner
class Tuner:
    """mode 'idle' = an unknown key runs the reference and is queued for idle(); 'first' = timed inline on first use; 'off' = reference only"""
    last = None                                 # (op, key, seconds, pick) of the last key measured (None: none yet)

    def __init__(self, backend, store: Store | None = None, mode: str = "idle", reps: int = 5, warm: int = 2, timer: Callable | None = None,
                 rounds: int = 3):
        if mode not in ("idle", "first", "off"):
            raise ValueError(f"mode {mode!r}")
        self.be, self.mode, self.reps, self.warm, self.rounds = backend, mode, reps, warm, max(1, int(rounds))
        self.store = store or Store(backend.validators())
        self.timer = timer or (lambda fn, inputs: measure(self.be, fn, inputs, self.reps, self.warm))
        self._lock = threading.RLock()
        self._loaded: dict = {}                     # op name -> entries
        self._ops: dict = {}
        self._queue: list = []                      # (op name, key) in arrival order

    def entries(self, op: Op) -> dict:
        with self._lock:
            if op.name not in self._loaded:
                self._loaded[op.name] = self.store.load(op)
                self._ops[op.name] = op
            return self._loaded[op.name]

    def lookup(self, op: Op, key, queue: bool = True) -> str | None:
        """the stored winner of key, or None (then queued for idle() when queue and mode 'idle'; tuned now in mode 'first')"""
        e = self.entries(op).get(key_str(key))
        if e is not None:
            return e["pick"]
        if self.mode == "first" and queue:
            return self.tune(op, key)["pick"]
        if self.mode == "idle" and queue:
            with self._lock:
                if (op.name, key) not in self._queue:
                    self._queue.append((op.name, key))
        return None

    def pick(self, op: Op, key) -> str:
        e = self.entries(op).get(key_str(key))
        if e is not None:
            return e["pick"]
        if self.mode == "first":
            return self.tune(op, key)["pick"]
        if self.mode == "idle":
            with self._lock:
                if (op.name, key) not in self._queue:
                    self._queue.append((op.name, key))
        return op.reference

    def pending(self) -> int:
        return len(self._queue)

    def tune(self, op: Op, key) -> dict:
        """time every applicable variant whose output passes op.check against the reference; persist and return the entry"""
        self.entries(op)
        with (op.scope(key) if op.scope else contextlib.nullcontext()):
            ms, invalid = self._time(op, key)
        if op.reference not in ms:                                   # never tune away from a reference that itself fails
            ent = {"pick": op.reference, "ms": ms, "invalid": invalid}
        else:
            best = min(ms, key=lambda v: (ms[v], v != op.reference))
            if best != op.reference and ms[best] > ms[op.reference] * (1.0 - op.margin):
                best = op.reference
            ent = {"pick": best, "ms": ms, "invalid": invalid}
        k = key_str(key)
        with self._lock:
            self._loaded[op.name][k] = ent
        self.store.save(op, {k: ent})
        return ent

    def _time(self, op: Op, key) -> tuple:
        """validity of every applicable variant first, then `rounds` interleaved rounds over the valid ones, min per variant: a load spike
        on a shared device (another process, a clock change) lands on one variant's timing in one round only, so it cannot decide the pick"""
        inputs = op.make_inputs(key)
        ref = op.variants[op.reference](*inputs)
        self.be.sync()
        valid, invalid = [], {}
        for v in op.applicable(key):
            try:
                if v != op.reference and not op.check(self.be, ref, op.variants[v](*inputs)):
                    invalid[v] = "check"
                    continue
                valid.append(v)
            except Exception as exc:                                 # noqa: BLE001 (a variant that cannot run this key is not a candidate)
                invalid[v] = f"{type(exc).__name__}: {exc}"[:160]
        ms: dict = {}
        for _ in range(self.rounds):
            for v in valid:
                if v in invalid:
                    continue
                try:
                    t = float(self.timer(op.variants[v], inputs))
                except Exception as exc:                             # noqa: BLE001
                    invalid[v] = f"{type(exc).__name__}: {exc}"[:160]
                    ms.pop(v, None)
                    continue
                ms[v] = round(min(t, ms.get(v, t)), 5)
        return ms, invalid

    def idle(self, budget_s: float) -> int:
        """tune queued keys until the budget is spent (at least one when any is queued); -> keys tuned"""
        t0, n = time.perf_counter(), 0
        while self._queue and (n == 0 or time.perf_counter() - t0 < budget_s):
            with self._lock:
                name, key = self._queue.pop(0)
                op = self._ops[name]
            if key_str(key) not in self.entries(op):
                t1 = time.perf_counter()
                ent = self.tune(op, key)
                self.last = (name, key_str(key), time.perf_counter() - t1, (ent or {}).get("pick"))
                n += 1
        return n


def torch_backend(device="cuda"):
    from kyojin_core.backends.torch_tune_hooks import TorchBackend
    return TorchBackend(device)


def mlx_backend():
    from kyojin_core.backends.mlx_tune_hooks import MlxBackend
    return MlxBackend()
