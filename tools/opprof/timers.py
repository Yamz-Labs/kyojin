"""Per-node timers plugged into the Executor's `hook` (called after each node; numerics untouched: the timers only read clocks, fence MLX, or open
profiler ranges). One interface per backend:
  CpuTimer        perf_counter between consecutive hooks (torch_ref on CPU; what the tests run)
  MlxTimer        mx.eval fence on the node outputs + perf_counter, minus the measured fence floor (graph-node granularity)
  TorchProfTimer  CUDA / HIP: torch.profiler (CPU + CUDA activities), one record_function range `opprof:<node id>` per node opened / closed from the hook
                  chain; kernels are mapped to nodes through the correlation id of their launch (chrome trace), plus the device idle between
                  consecutive kernels (launch gaps) and the host syncs (cuda/hip *Synchronize, blocking memcpy)
stop() returns {node_s: {id: s}, node_calls: {id: n}, node_kernels: {id: n} | None, device_ms, gpu_idle_ms, host_sync_count, host_sync_ms, kernels, region_s}."""
from __future__ import annotations

import bisect, collections, contextlib, json, os, re, time

PREFIX = "opprof:"


class CpuTimer:
    kind = "cpu_perf_counter"

    def __init__(self):
        self.node_s, self.calls, self.region_s = {}, {}, {}

    def start(self):
        self.node_s, self.calls, self.region_s = collections.defaultdict(float), collections.Counter(), collections.defaultdict(float)
        self._last = time.perf_counter()

    def _fence(self, n, vals):
        pass

    def _floor(self):
        return 0.0

    def hook(self, n, vals):
        self._fence(n, vals)
        now = time.perf_counter()
        self.node_s[n.id] += max(0.0, now - self._last - self._floor())
        self.calls[n.id] += 1
        self._last = now

    @contextlib.contextmanager
    def region(self, name):
        t0 = time.perf_counter()
        yield
        self.region_s[name] += time.perf_counter() - t0
        self._last = time.perf_counter()

    def stop(self):
        return {"node_s": dict(self.node_s), "node_calls": dict(self.calls), "node_kernels": None, "device_ms": None, "gpu_idle_ms": None,
                "host_sync_count": None, "host_sync_ms": None, "kernels": None, "region_s": dict(self.region_s)}


class MlxTimer(CpuTimer):
    kind = "mlx_eval_fence"

    def __init__(self, mx, floor_s=None):
        super().__init__()
        self.mx = mx
        if floor_s is None:
            import mac_ceiling_profile as cp
            floor_s = cp.fence_floor(mx)
        self.floor_s = floor_s

    def _fence(self, n, vals):
        arrs = [vals[o] for o in n.outs if isinstance(vals.get(o), self.mx.array)]
        if arrs:
            self.mx.eval(arrs)

    def _floor(self):
        return self.floor_s


# ---------------------------------------------------------------------------------------------------------------------------- CUDA / HIP
_SYNC = re.compile(r"(?:cuda|hip)(?:Device|Stream|Event)Synchronize|^(?:cuda|hip)Memcpy(?:2D)?$|^(?:cuda|hip)MemcpyDtoH$|^cuMemcpyDtoH|^cuStreamSynchronize|^cuCtxSynchronize")
_KERNEL_CATS = ("kernel", "gpu_memcpy", "gpu_memset")
_RUNTIME_CATS = ("cuda_runtime", "cuda_driver", "hip_runtime")


def map_trace(events: list, nodes: list | None = None) -> dict:
    """chrome-trace events (torch.profiler export) -> per-node device time. Pure function (tested on CPU with fake traces).
    user_annotation `opprof:<id>` ranges (CPU side) own the kernels whose launch (runtime event with the same correlation id) falls inside them;
    a kernel launched outside every range is `__unmapped__`. gpu_idle_ms = idle time between the first and the last kernel of the trace.
    host_syncs counts only blocking sync calls inside a graph-node range (excluding end-of-pass waits after the last node or inside sampler)."""
    ranges = sorted((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), e["name"][len(PREFIX):]) for e in events
                    if e.get("cat") == "user_annotation" and str(e.get("name", "")).startswith(PREFIX))
    starts = [r[0] for r in ranges]
    node_ids = {getattr(n, "id", n) for n in nodes} if nodes is not None else None

    def owner(ts):
        i = bisect.bisect_right(starts, ts) - 1
        return ranges[i][2] if i >= 0 and ts <= ranges[i][1] else "__unmapped__"

    def in_node(ts):
        own = owner(ts)
        if node_ids is not None:
            return own in node_ids
        return own not in ("__unmapped__", "sampler")

    launch, syncs = {}, []
    for e in events:
        if e.get("cat") in _RUNTIME_CATS:
            c = (e.get("args") or {}).get("correlation")
            if c is not None:
                launch[c] = float(e["ts"])
            if _SYNC.search(str(e.get("name", ""))) and in_node(float(e["ts"])):
                syncs.append(float(e.get("dur", 0)))
    kernels = sorted((e for e in events if e.get("cat") in _KERNEL_CATS), key=lambda e: float(e["ts"]))

    node_us, node_k, by_name = collections.defaultdict(float), collections.Counter(), {}
    idle, end = 0.0, None
    for k in kernels:
        ts, dur = float(k["ts"]), float(k.get("dur", 0))
        c = (k.get("args") or {}).get("correlation")
        nid = owner(launch[c]) if c in launch else "__unmapped__"
        node_us[nid] += dur
        node_k[nid] += 1
        d = by_name.setdefault(k.get("name", "?"), {"name": k.get("name", "?"), "count": 0, "total_ms": 0.0})
        d["count"] += 1
        d["total_ms"] += dur / 1e3
        if end is not None and ts > end:
            idle += ts - end
        end = ts + dur if end is None else max(end, ts + dur)
    return {"node_s": {k: v / 1e6 for k, v in node_us.items()}, "node_kernels": dict(node_k), "device_ms": sum(node_us.values()) / 1e3,
            "gpu_idle_ms": idle / 1e3, "host_sync_count": len(syncs), "host_sync_ms": sum(syncs) / 1e3,
            "kernels": sorted(by_name.values(), key=lambda d: -d["total_ms"])}


class SyncTimer(CpuTimer):
    """torch GPU without kineto (ROCm builds whose profiler trace is empty): one device synchronize per node boundary, node time = wall between
    two synchronized hooks. No kernel counts / launch gaps (device_ms stays None): the table's 'executor between nodes' row is the remainder."""
    kind = "torch_sync_per_node"

    def __init__(self, torch_mod):
        super().__init__()
        self.torch = torch_mod

    def _calibrate(self, n=200):
        """o = fixed cost one synced node boundary adds: launch one tiny kernel, synchronize, perf_counter (median of n)"""
        t, x, v = self.torch, self.torch.zeros(1, device="cuda"), []
        for _ in range(n + 20):
            t.cuda.synchronize(); a = time.perf_counter()
            x.add_(1); t.cuda.synchronize(); v.append(time.perf_counter() - a)
        return sorted(v[20:])[n // 2]

    def start(self):
        if not hasattr(self, "overhead_s"):
            self.overhead_s = self._calibrate()
        self.torch.cuda.synchronize()
        super().start()

    def stop(self):
        r = super().stop()
        o = self.overhead_s                                           # ms_corrected = ms - calls * o (per node); raw sum kept in sync_raw_node_s
        r["sync_raw_node_s"] = sum(r["node_s"].values())
        r["node_s"] = {k: max(0.0, v - o * r["node_calls"].get(k, 0)) for k, v in r["node_s"].items()}
        r["sync_overhead_s"] = o
        return r

    def _fence(self, n, vals):
        self.torch.cuda.synchronize()

    @contextlib.contextmanager
    def region(self, name):
        self.torch.cuda.synchronize()
        self._last = time.perf_counter()
        t0 = self._last
        yield
        self.torch.cuda.synchronize()
        self.region_s[name] += time.perf_counter() - t0
        self._last = time.perf_counter()


class TorchProfTimer:
    kind = "torch_profiler"

    def __init__(self, nodes, trace_dir, torch_mod=None):
        import torch
        self.torch = torch_mod or torch
        self.nodes, self.trace_dir, self.n = list(nodes), trace_dir, 0
        os.makedirs(trace_dir, exist_ok=True)

    def _open(self, i):
        self.rf = None
        if i < len(self.nodes):
            self.rf = self.torch.profiler.record_function(PREFIX + self.nodes[i].id)
            self.rf.__enter__()

    def _close(self):
        if self.rf is not None:
            self.rf.__exit__(None, None, None)
            self.rf = None

    def start(self):
        P = self.torch.profiler
        self.region_s, self.calls = collections.defaultdict(float), collections.Counter()
        self.prof = P.profile(activities=[P.ProfilerActivity.CPU, P.ProfilerActivity.CUDA])
        self.prof.__enter__()
        self.i = 0
        self._open(0)

    def hook(self, n, vals):
        self._close()
        self.calls[n.id] += 1
        self.i += 1
        self._open(self.i)

    @contextlib.contextmanager
    def region(self, name):
        self._close()
        t0 = time.perf_counter()
        with self.torch.profiler.record_function(PREFIX + name):
            yield
        self.region_s[name] += time.perf_counter() - t0

    def stop(self):
        self._close()
        self.torch.cuda.synchronize()
        self.prof.__exit__(None, None, None)
        self.n += 1
        path = os.path.join(self.trace_dir, f"trace_{os.getpid()}_{self.n}.json")
        self.prof.export_chrome_trace(path)
        with open(path) as f:
            ev = json.load(f)
        ev = ev.get("traceEvents", ev) if isinstance(ev, dict) else ev
        if not os.environ.get("KYOJIN_OPPROF_KEEP_TRACE"):
            os.remove(path)
        r = map_trace(ev, self.nodes)
        r["node_calls"] = dict(self.calls)
        r["region_s"] = {}
        for k in list(r["node_s"]):                               # sampler and other named regions are ranges too: move them out of the node table
            if k not in {n.id for n in self.nodes} and k != "__unmapped__":
                r["region_s"][k] = r["node_s"].pop(k)
        return r
