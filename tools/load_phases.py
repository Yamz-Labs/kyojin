"""Load phases behind `python tools/profile_load.py PACK out.json --phases`: wall time and bytes per phase, page-cache state, cold vs warm.

Phases (in this order, each timed alone, device-synchronised):
  open_index     read_config + open the weight source + list names (header scan / index; bytes = stored bytes indexed)
  graph_build    builder config + builders.build (the graph the backend will run)
  read           every graph weight's stored bytes (and EXL3 parts) copied out of the pack: page-cache faults / pread (bytes = stored)
  upload         those stored bytes host -> device (skipped on a CPU device)
  materialize    graph_engine.load_pack + every graph weight resolved through the backend's weights (dequant / widen / repack / backend wiring);
                 the page cache is warm here (read paid the I/O), so this is CPU / device work. dequant_repack_s = the instrumented
                 weights.dequant + weights.widen calls inside it (tools/profile_load.instrument hooks)
  warmup         the first Executor pass over --probe-tokens tokens (first-call kernels, Triton compiles, allocator growth); steady = the second pass.
                 Graph capture belongs to the engine: the default profile_load mode (engine.warmup) times it
Cold vs warm: --runs 2 runs the phases in 2 fresh processes; the first one evicts the pack from the page cache when it can (Linux
posix_fadvise DONTNEED; macOS cannot without `sudo purge`: run it before, the report states the page-cache fraction seen at start)."""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time


def pack_files(pack):
    if os.path.isfile(pack):
        return [pack]
    out = {}
    for root, _, fs in os.walk(pack, followlinks=True):              # symlinked shard dirs too; one entry per real file
        for f in fs:
            if f.endswith((".safetensors", ".gguf")):
                out.setdefault(os.path.realpath(os.path.join(root, f)), os.path.join(root, f))
    return sorted(out.values())


EVICTED = "posix_fadvise DONTNEED"


def evict(files) -> str:
    if not hasattr(os, "posix_fadvise"):
        return "unsupported on this OS (macOS: sudo purge before the run)"
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return EVICTED


def cache_frac(files):
    try:
        from kyojin_core.weights.residency import file_resident_bytes
        tot = sum(os.path.getsize(f) for f in files)
        return round(file_resident_bytes(files) / max(tot, 1), 4)
    except Exception:                                            # noqa: BLE001
        return None


def _sync(device):
    try:
        import torch
        if not str(device).startswith("cpu") and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:                                            # noqa: BLE001
        pass


def _ph(name, s, nbytes=0, **kw):
    return {"name": name, "s": round(s, 4), "bytes": int(nbytes), "MBps": round(nbytes / 2 ** 20 / s, 1) if s > 0 and nbytes else None, **kw}


def graph_weights(g, ws) -> list:
    """the graph's weight names the pack holds, one per stored tensor. A GGUF graph is built on the file's own names (blk.N.*), which
    ws.names() lists under their canonical names: `n in ws` resolves both (WeightSource._native)"""
    seen, out = set(), []
    for n in sorted(g.weight_names(optional=True)):
        if n in ws:
            t = ws.get(n)
            if id(t) not in seen:
                seen.add(id(t))
                out.append(n)
    return out


def read_mode(ws) -> str:
    """how the read phase gets the bytes: macOS F_NOCACHE pread (owned copies, the page cache stays cold) or mmap page faults + a copy"""
    from kyojin_core.weights.residency import nocache_default
    return "pread F_NOCACHE (weights.residency)" if nocache_default() else "mmap page faults + copy (page cache warm after)"


def read_weights(ws, names):
    """stored bytes of every named weight (EXL3 parts too) copied out of the pack -> (arrays, bytes)"""
    import numpy as np
    raws, nb = [], 0
    for n in names:
        t = ws.get(n)
        for p in ([t] if not t.parts else list(t.parts.values())):
            if p.ssd or p._view is None:
                continue
            r = np.array(p.view(), copy=True)
            raws.append(r)
            nb += r.nbytes
    return raws, nb


def resident_bytes(objs) -> tuple:
    """(bytes, tensors, objects) of every torch tensor reachable from the resolved weights: plain tensors and the tensors held by
    weight objects (ModelOpt experts, quantized / raw linears: attributes, dicts, lists), each storage counted once"""
    import torch
    seen, nb, nt, no = set(), 0, 0, 0

    def walk(x, depth):
        nonlocal nb, nt
        if torch.is_tensor(x):
            st = x.untyped_storage()
            k = (st.data_ptr(), x.device.type, x.device.index) if st.data_ptr() else ("id", id(st))
            if k not in seen:
                seen.add(k)
                nb += st.nbytes()
                nt += 1
            return
        if depth > 4 or isinstance(x, (str, bytes, int, float, bool, type(None))):
            return
        if isinstance(x, dict):
            vals = x.values()
        elif isinstance(x, (list, tuple, set)):
            vals = x
        elif hasattr(x, "__dict__"):
            vals = vars(x).values()
        else:
            return
        for v in vals:
            walk(v, depth + 1)
    for o in objs:
        if not torch.is_tensor(o) and o is not None:
            no += 1
        walk(o, 0)
    return nb, nt, no


def run_phases(a, groups) -> dict:
    """groups: profile_load.G (label -> [n, s, bytes]), filled by the instrument() hooks"""
    import torch
    from kyojin_core.add import source, wire
    from kyojin_core.graph import builders
    for m in getattr(a, "imports", None) or ():
        mod = importlib.import_module(m)
        if hasattr(mod, "register"):
            mod.register()
    pack, dev = os.path.expanduser(a.pack), a.device
    files = pack_files(pack)
    ev = evict(files) if getattr(a, "evict", False) else None
    frac0 = cache_frac(files)
    out = []

    t0 = time.perf_counter()
    config = source.read_config(pack, source.detect_format(pack))
    ws = wire.open_ws(pack, config)
    names = set(ws.names())
    stored = sum(ws.get(n).nbytes for n in names)
    out.append(_ph("open_index", time.perf_counter() - t0, stored, tensors=len(names), format=config["format"]))

    t0 = time.perf_counter()
    bc = wire.builder_config(config) if config["format"] == "gguf" else dict(wire.flatten_config(config["raw"]), model_type=config["model_type"])
    bnames = set(names)
    if config["format"] == "gguf":
        bnames |= {nt for nt in (getattr(ws.get(n), "native", None) for n in list(names)) if nt}
    g = builders.build(bc, bnames)
    gw = graph_weights(g, ws)
    out.append(_ph("graph_build", time.perf_counter() - t0, 0, nodes=len(g.nodes), graph_weights=len(gw)))

    t0 = time.perf_counter()
    raws, nb = read_weights(ws, gw)
    note = None
    if nb < 0.5 * stored:                                      # the cold disk cost would land in materialize / warm-up first_call instead
        note = f"read covers {nb / max(stored, 1):.0%} of the stored bytes: the rest is paid later (materialize / warmup)"
    out.append(_ph("read", time.perf_counter() - t0, nb, page_cache_frac_before=frac0, mode=read_mode(ws), **({"note": note} if note else {})))

    if str(dev).startswith("cpu"):
        out.append(_ph("upload", 0.0, 0, skipped="cpu device"))
    else:
        _sync(dev)
        t0 = time.perf_counter()
        ups = [torch.from_numpy(r.reshape(-1)).to(dev) for r in raws]
        _sync(dev)
        out.append(_ph("upload", time.perf_counter() - t0, sum(u.numel() * u.element_size() for u in ups)))
        del ups
    del raws

    from kyojin_core.server.graph_engine import load_pack
    snap = {k: list(v) for k, v in groups.items()}
    t0 = time.perf_counter()
    pk = load_pack(pack, dev)
    _sync(dev)
    s_pack = time.perf_counter() - t0
    mat = [pk.weights(n) for n in sorted(pk.graph.weight_names(optional=True))]
    _sync(dev)
    s_mat = time.perf_counter() - t0
    dq = sum(v[1] - snap.get(k, [0, 0.0, 0])[1] for k, v in groups.items() if k.startswith(("weights.dequant", "weights.widen")))
    dqb = sum(v[2] - snap.get(k, [0, 0.0, 0])[2] for k, v in groups.items() if k.startswith(("weights.dequant", "weights.widen")))
    rb, n_t, n_obj = resident_bytes(mat)                      # every resolved weight: plain tensors AND weight objects (experts, quant linears)
    plain = sum(x.numel() * x.element_size() for x in mat if torch.is_tensor(x))
    out.append(_ph("materialize", s_mat, rb, load_pack_s=round(s_pack, 4), resolve_s=round(s_mat - s_pack, 4), plain_tensor_bytes=int(plain),
                   weight_objects=n_obj, tensors=n_t, dequant_repack_s=round(dq, 4), dequant_repack_bytes=int(dqb), backend=type(pk.backend).__name__))

    n_probe = int(getattr(a, "probe_tokens", 16) or 0)
    if n_probe > 0:
        from kyojin_core.graph.exec import Executor
        ex = Executor(pk.graph, pk.backend, pk.weights, pk.new_state)
        d = getattr(pk.backend, "dev", None) or dev
        ids = (pk.tokenizer.encode("The quick brown fox jumps over the lazy dog. ") * (n_probe // 8 + 1))[:n_probe]
        times = []
        for i in range(2):
            ex.state = {s: pk.new_state(s, sp) for s, sp in pk.graph.states.items()}
            _sync(dev)
            t0 = time.perf_counter()
            with torch.no_grad():
                ex.run(tokens=torch.tensor(ids, device=d), pos=torch.arange(len(ids), device=d))
            _sync(dev)
            times.append(time.perf_counter() - t0)
        out.append(_ph("warmup", times[0], 0, tokens=len(ids), steady_s=round(times[1], 4), first_call_s=round(times[0] - times[1], 4)))
    else:
        out.append(_ph("warmup", 0.0, 0, skipped="--probe-tokens 0"))
    total = sum(p["s"] for p in out)
    return {"phases": out, "phases_total_s": round(total, 4), "evict": ev, "page_cache_frac_start": frac0,
            "cold": (frac0 is not None and frac0 < 0.05), "pack_bytes": sum(os.path.getsize(f) for f in files)}


def child_argv(a) -> list:
    """[PACK, options...] of one --phases child, rebuilt from the parsed namespace (not spliced out of sys.argv: option order, --runs=N)"""
    out = [a.pack, "--phases", "--device", str(a.device), "--probe-tokens", str(a.probe_tokens), "--slots", str(a.slots), "--ctx", str(a.ctx)]
    for m in a.imports:
        out += ["--import", m]
    return out


def run_children(argv_child, runs, out_path):
    """`runs` fresh processes of profile_load --phases --child; the first evicts. Returns the combined report. The first run is labelled
    "cold" only when its eviction ran (Linux posix_fadvise) AND the child then saw < 5 % of the pack in the page cache: DONTNEED keeps the
    pages another process maps (a server on the same pack) and ignores what it cannot drop, so a run that called it is not cold by itself.
    Else "warm0" (macOS without `sudo purge`, or the pack still cached), with `first_note` saying why."""
    reps = []
    tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile_load.py")
    for i in range(runs):
        o = f"{out_path}.run{i}.json"
        cmd = [sys.executable, tool] + argv_child[:1] + [o] + argv_child[1:] + ["--child"] + (["--evict"] if i == 0 else [])
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"profile_load child {i} failed ({p.returncode}):\n{p.stderr[-3000:]}")
        reps.append(json.load(open(o)))
        os.remove(o)
    ph = [r["extra"] for r in reps]
    evicted, verified = ph[0].get("evict") == EVICTED, bool(ph[0].get("cold"))
    first = "cold" if (evicted and verified) else "warm0"
    note = None
    if evicted and not verified:
        note = (f"eviction ran but {ph[0].get('page_cache_frac_start')} of the pack was still in the page cache at start "
                "(pages mapped by another process?): not a cold run")
    elif not evicted:
        note = f"no eviction: {ph[0].get('evict')}"
    return {"runs": reps, "first": first, "first_note": note, first: ph[0], "warm": ph[-1] if len(ph) > 1 else None,
            f"{first}_vs_warm_s": {p["name"]: [p["s"], w["s"]] for p, w in zip(ph[0]["phases"], ph[-1]["phases"])} if len(ph) > 1 else None}
