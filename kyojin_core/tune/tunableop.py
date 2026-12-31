"""TunableOp results files as a kyojin_core.tune client (the library times its own GEMM solutions; this module owns which file is used,
how files merge, and the idle-time tuning of the keys a served prefill missed).

  file_validators(path)            the Validator,NAME,VALUE lines of a results file
  usable(path, runtime)            the file exists, has results, and its validators equal the running stack's (torch get_validators())
  choose(paths, runtime)           the first usable file of an ordered list (user tune, then the shipped one): a stale user file written
                                   by another torch / ROCm / arch no longer hides a valid shipped file
  merge(base, extra, out)          base results + the extra file's keys (extra wins), validators of base; never writes base
  IdleTuner(results, untuned)      queued untuned keys (torch record_untuned output) tuned at idle time in a child process, results merged
                                   into the user file: process exit = checkpoint (torch writes results at exit only)"""
from __future__ import annotations

import os
import subprocess
import sys


def _iter_lines(path: str):
    """the lines of `path` without their newline; nothing when it cannot be opened"""
    try:
        f = open(path)
    except OSError:
        return
    with f:
        for ln in f:
            yield ln.rstrip("\n")


def read_lines(path: str) -> tuple:
    """-> (validators {name: value}, results {key: line}) where key = 'op_sig,params' (the first two fields)"""
    vals, res = {}, {}
    for ln in _iter_lines(path):
        if not ln:
            continue
        p = ln.split(",")
        if p[0] == "Validator" and len(p) >= 3:
            vals[p[1]] = ",".join(p[2:])
        elif len(p) >= 3:
            res[p[0] + "," + p[1]] = ln
    return vals, res


def file_validators(path: str) -> dict:
    return read_lines(path)[0]


def runtime_validators() -> dict | None:
    """the running stack's validators as torch writes them, None when TunableOp is not available"""
    try:
        from kyojin_core.backends import torch_tune_hooks
        return torch_tune_hooks.tunableop_runtime_validators()
    except Exception:
        return None


def usable(path: str, runtime: dict | None) -> bool:
    vals, res = read_lines(path)
    if not res:
        return False
    return runtime is None or all(vals.get(k) == v for k, v in runtime.items())


def choose(paths: list, runtime: dict | None) -> str | None:
    for p in paths:
        if p and os.path.isfile(p) and usable(p, runtime):
            return p
    return None


def write(path: str, vals: dict, res: dict):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        for k, v in vals.items():
            f.write(f"Validator,{k},{v}\n")
        for ln in res.values():
            f.write(ln + "\n")
    os.replace(tmp, path)


def merge(base: str, extra: str, out: str) -> int:
    """out = base results updated with extra's (same validators required); -> keys in out"""
    if os.path.abspath(out) == os.path.abspath(base):
        raise ValueError("merge never writes its base file")
    bv, br = read_lines(base)
    ev, er = read_lines(extra)
    if er and ev != bv:
        raise ValueError(f"validators differ: {sorted(set(bv.items()) ^ set(ev.items()))[:4]}")
    br.update(er)
    write(out, bv, br)
    return len(br)


def untuned_keys(path: str, have: dict) -> list:
    """lines of a record_untuned file whose key the results lack (dedup, order kept)"""
    out, seen = [], set(have)
    for ln in _iter_lines(path):
        p = ln.split(",")
        if len(p) >= 2 and not p[0].startswith("Validator"):
            k = p[0] + "," + p[1]
            if k not in seen:
                seen.add(k)
                out.append(k)
    return out


class IdleTuner:
    """results = the user results file (created from `base` on the first merge), untuned = the record_untuned file the server writes.
    step(max_keys) tunes up to max_keys missing keys in a child process (TunableOp writes its results at process exit only), merges
    them into `results`; -> keys added. A child that dies tunes nothing and its keys are skipped for this process' lifetime."""
    def __init__(self, results: str, untuned: str, base: str | None = None, python: str = sys.executable, timeout_s: float = 600.0):
        self.results, self.untuned, self.base, self.python, self.timeout_s = results, untuned, base, python, timeout_s
        self.skip: set = set()

    def pending(self) -> list:
        have = read_lines(self.results)[1] or (read_lines(self.base)[1] if self.base else {})
        return [k for k in untuned_keys(self.untuned, have) if k not in self.skip]

    def step(self, max_keys: int = 8) -> int:
        keys = self.pending()[:max_keys]
        if not keys:
            return 0
        os.makedirs(os.path.dirname(os.path.abspath(self.results)) or ".", exist_ok=True)
        src = f"{self.results}.{os.getpid()}.todo.csv"
        part = f"{self.results}.{os.getpid()}.part.csv"
        open(src, "w").write("".join(k + "\n" for k in keys))
        try:
            from kyojin_core.backends import torch_tune_hooks
            torch_tune_hooks.tunableop_tune_subprocess(self.python, src, part, self.timeout_s)
            _, got = read_lines(part)
        except (subprocess.SubprocessError, OSError):
            got = {}
        finally:
            for p in (src,):
                if os.path.exists(p):
                    os.remove(p)
        new = {k: ln for k, ln in got.items() if k in keys}
        self.skip.update(k for k in keys if k not in new)
        if new:
            first = self.results if os.path.isfile(self.results) else self.base
            vals, res = read_lines(first) if first else (read_lines(part)[0], {})
            pv = read_lines(part)[0]
            if vals and pv != vals:                              # tuned under another stack than the results file: not merged
                new = {}
            else:
                res.update(new)
                write(self.results, vals or pv, res)
        if os.path.exists(part):
            os.remove(part)
        return len(new)


def resolve_tunable_path(arch: str, shipped_dir: str, runtime: dict | None = None) -> str:
    """User tune (~/.cache/kyojin) wins; else validated file in `shipped_dir`, if any.
    With `runtime` validators, a file whose validators differ is passed over."""
    user = os.path.join(os.path.expanduser("~/.cache/kyojin"), f"tunableop_{arch}.csv")
    shipped = os.path.join(shipped_dir, f"tunableop_{arch}.csv")
    if runtime is not None:
        return choose([user, shipped], runtime) or user
    if os.path.isfile(user):
        return user
    return shipped if os.path.isfile(shipped) else user


def tuned_half_tn_shapes(path: str) -> frozenset:
    """(n, m, k) of the fp16 TN GEMMs the file holds a selection for (`GemmTunableOp_Half_TN,tn_<n>_<m>_<k>_ld_...`)."""
    out = set()
    try:
        with open(path) as f:
            for line in f:
                if line.startswith("GemmTunableOp_Half_TN,tn_"):
                    p = line.split(",", 2)[1].split("_")
                    out.add((int(p[1]), int(p[2]), int(p[3])))
    except (OSError, ValueError, IndexError):
        return frozenset()
    return frozenset(out)
