"""Torch primitives of the captured rounds (shared by every torch backend). The feeds, staging and state growth written over them are
engine/graph_decode_inputs.DecodeInputs; the rounds are engine/graph_decode_ops."""
import sys
import weakref

import torch

from kyojin_core.backends import caps
from kyojin_core.backends.torch_side_queue import unwind
from kyojin_core.engine.gc_gate import no_gc
from kyojin_core.engine.graph_decode_inputs import DecodeInputs, StageRows as StageMixin  # noqa: F401
from kyojin_core.graph.linear_merge_run import StackGroup
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.stored_linear import SharedInput

_RP = []                                                              # [glue_triton.reserve_positions or None], resolved once
MEMO_HOLDERS = weakref.WeakSet()                                      # every backend object that keeps per-pass memos (_hm, _anm)


def reserve_positions(need):
    """the host knows every step's positions: make the rope tables cover positions < need BEFORE the step (eager or captured; a T = 1
    device-side rope never syncs to grow its table). Also raises the floor for tables created later (the first forward of a warm-up)."""
    if not _RP:
        try:
            from kyojin_core.backends.cuda import glue_triton as mod
            _RP.append(mod.reserve_positions)
        except ImportError:                                           # no triton (CPU tests, torch-ref): no rope table either
            _RP.append(None)
    if _RP[0] is not None:
        _RP[0](int(need))


def drain_stream():
    """every kernel queued on the current stream is ordered before what follows (a capture starts from a settled stream)"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        pass
    torch.cuda.current_stream().wait_stream(s)


def reset_generator_capture():
    """capture_end raised before the CUDA generator's capture epilogue, so the default generator is still in capture mode and the next eager
    random op dies ('Offset increment outside graph capture encountered unexpectedly'), poisoning the whole process. torch exposes no reset:
    an empty capture that succeeds runs prologue + epilogue on the registered generator and leaves it out of capture mode (torch 2.10 sm_86)."""
    try:
        g = torch.cuda.CUDAGraph()
        with no_gc(), torch.cuda.graph(g):
            pass
        del g
    except Exception as e:                                            # noqa: BLE001 - reported; random ops may then fail in this process
        print(f"graph capture fallback: generator capture reset failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


class CutGraph(torch.cuda.CUDAGraph):
    """the CUDA graphs of one captured step, replayed one after the other. `cut` ends the graph being recorded, runs a host action and records on:
    the replay runs that action at the same place, so what the host has to wait for there is hidden behind the graphs already under way.
    One pool: what is alive across a cut stays allocated, and nothing else replays between two parts. The first part is this graph itself: a step
    nobody cuts is a plain CUDAGraph, with whatever arguments and hooks torch.cuda.graph has for one."""
    rest = ()                                                         # [(host action before it, CUDAGraph)] behind the first part

    def capture_begin(self, *pool, **how):
        self.rest, self._how = [], {k: v for k, v in how.items() if k != "pool"}
        super().capture_begin(*pool, **how)

    def cut(self, action) -> None:
        unwind()                                                      # a side branch forked by the capture ends with its graph
        self.capture_end()
        try:
            action()
            torch.cuda.current_stream().synchronize()                 # its copies went to the capture's stream, the first replay runs on the caller's
        finally:                                                      # the capture that called stays open whatever the action did
            g = torch.cuda.CUDAGraph()
            g.capture_begin(self.pool(), **self._how)
            self.rest.append((action, g))

    def capture_end(self) -> None:
        if self.rest:
            self.rest[-1][1].capture_end()
        else:
            super().capture_end()

    def replay(self) -> None:
        super().replay()
        for action, g in self.rest:
            action()
            g.replay()


def _leaves(x):
    """every tensor of a step's outputs (dicts, lists, tuples)"""
    if torch.is_tensor(x):
        yield x
    elif isinstance(x, (dict, list, tuple)):
        for v in (x.values() if isinstance(x, dict) else x):
            yield from _leaves(v)


def _swap(x, f):
    """x with every tensor t replaced by f(t)"""
    if torch.is_tensor(x):
        return f(x)
    if isinstance(x, dict):
        return {k: _swap(v, f) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        kids = [_swap(v, f) for v in x]
        return type(x)(*kids) if hasattr(x, "_fields") else type(x)(kids)
    return x


class ScratchPool:
    """the graph memory pool of the captured rounds of one stream. Its graphs replay one after the other there, so the intermediates of one round sit
    in the memory of the one before instead of each graph holding its own. Nothing that outlives a replay may stay in it: a later graph's tensor
    could lie on an earlier graph's intermediates, and that graph's next replay would write over it. So every graph copies its outputs out, as its
    own last kernels, and a capture that leaves anything else in the pool is not one of its graphs (`capture` says so)."""

    def __init__(self):
        self.pool, self.graphs = None, weakref.WeakSet()

    def handle(self):
        """a new one when none of its graphs is live: torch has released the pool behind the old one"""
        if self.pool is None or not len(self.graphs):
            self.pool = torch.cuda.graph_pool_handle()
        return self.pool

    @staticmethod
    def _segments(pool):
        return [s for s in torch.cuda.memory_snapshot() if tuple(s["segment_pool_id"]) == tuple(pool)]

    def live(self, pool) -> set:
        """the addresses of the allocations the pool holds now"""
        return {b["address"] for s in self._segments(pool) for b in s["blocks"] if b["state"] != "inactive"}

    def _copy_out(self, pool, g, out):
        """inside the capture of g: -> `out` over memory outside the pool, filled by the graph itself"""
        leaves, moved, made = [t for t in _leaves(out) if t.is_cuda], {}, []
        if not leaves:
            return out

        def alloc():                                       # between two parts of the graph, so not from its pool; every replay calls it again
            if made:
                return
            made.append(True)
            spans = [(s["address"], s["address"] + s["total_size"]) for s in self._segments(pool)]
            for t in leaves:
                store = t.untyped_storage()
                if store.data_ptr() not in moved and any(a <= store.data_ptr() < b for a, b in spans):      # a view of a buffer of the caller stays one
                    src = torch.empty(0, dtype=torch.uint8, device=t.device).set_(store, 0, (store.nbytes(),), (1,))
                    moved[store.data_ptr()] = (src, torch.empty_like(src))

        g.cut(alloc)
        for src, dst in moved.values():
            dst.copy_(src)

        def stable(t):
            got = moved.get(t.untyped_storage().data_ptr()) if t.is_cuda else None
            if got is None:
                return t
            return torch.empty(0, dtype=t.dtype, device=t.device).set_(got[1].untyped_storage(), t.storage_offset(), t.size(), t.stride())

        out = _swap(out, stable)
        leaves.clear()                                     # `alloc` lives as long as the graph: it must not keep the pool's tensors alive
        moved.clear()
        return out

    def capture(self, g, fn, into):
        """into(body, pool) captures body() into g and returns its outputs (None: it failed). -> (outputs, False when the capture left something
        besides them in the pool: that graph must not be replayed beside the others)"""
        alive = list(self.graphs)                          # held until g is in the pool: a gc pass in between could free its last graph, and torch refuses
        pool = self.handle()                               # to begin a capture in a pool no graph is left in (use_count > 0)
        before = self.live(pool)
        try:
            out = into(lambda: self._copy_out(pool, g, fn()), pool)
        except Exception as e:                             # noqa: BLE001 - the capture did not begin: nothing ran, the caller takes another pool
            self.pool, self.graphs = None, weakref.WeakSet()
            print(f"graph pool: no capture could begin in it ({type(e).__name__}: {str(e)[:120]}): captured in a pool of its own", file=sys.stderr, flush=True)
            return None, False
        finally:
            alive.clear()
        if out is None:
            # torch takes no further capture into the pool of a failed one. Its graphs live on, but say nothing about the next pool
            self.pool, self.graphs = None, weakref.WeakSet()
            return None, True
        kept = self.live(pool) - before
        if kept:
            print(f"graph pool: a captured step left {len(kept)} allocation(s) there besides its outputs: captured again in a pool of its own", file=sys.stderr, flush=True)
            return out, False
        self.graphs.add(g)
        return out, True


_SCRATCH = {}                                              # (device, stream) -> ScratchPool: what is queued on one stream runs in order


def scratch_pool():
    """the pool shared by the graphs captured from the current stream; None = no accelerator"""
    if not torch.cuda.is_available():
        return None
    key = (torch.cuda.current_device(), torch.cuda.current_stream().stream_id)
    return _SCRATCH.get(key) or _SCRATCH.setdefault(key, ScratchPool())


class TorchDecodeOps(DecodeInputs):
    """the op table of the captured rounds: static buffers, host tensors, graph capture and the row-staging kernels"""
    dev = "cuda"
    scratch_pool = staticmethod(scratch_pool)

    @staticmethod
    def drop_memos():
        """what a pass keeps for the next block to reuse (a backend's fp16 twin of its last output, the derived forms of a linear's input) is of no
        use after it, and in a shared graph pool it must not stay. Every backend's: a drafter's pass runs on one that no lane's executor names"""
        SharedInput.drop_all()
        StackGroup.drop_all()
        for be in MEMO_HOLDERS:
            for name in ("_hm", "_anm"):
                if getattr(be, name, None) is not None:
                    setattr(be, name, None)

    long = torch.long
    device = staticmethod(torch.device)
    zeros = staticmethod(lambda n, dev: torch.zeros(n, dtype=torch.long, device=dev))
    arange = staticmethod(lambda n, dev: torch.arange(n, dtype=torch.long, device=dev))
    tensor = staticmethod(lambda v, dev: torch.tensor(v, dtype=torch.long, device=dev))
    pinned = staticmethod(lambda shape, pin=True: torch.zeros(shape, dtype=torch.long, pin_memory=pin))
    pinned_i32 = staticmethod(lambda n: torch.zeros(n, dtype=torch.int32, pin_memory=True))
    slots = staticmethod(lambda n, fill: torch.full((n,), fill, dtype=torch.int32, device="cuda"))
    host_long = staticmethod(lambda v: torch.as_tensor(v, dtype=torch.long))
    host_i32 = staticmethod(lambda v: torch.as_tensor(v, dtype=torch.int32))
    arrays = get_ops("torch")
    offset_into = staticmethod(lambda base, p, out: torch.add(base, p, out=out))
    is_tensor = staticmethod(torch.is_tensor)
    is_dev = staticmethod(lambda v: torch.is_tensor(v) and v.is_cuda)
    reserve_positions = staticmethod(reserve_positions)
    drain_stream = staticmethod(drain_stream)
    tensor_type = torch.Tensor
    new_graph = staticmethod(CutGraph)
    in_capture = staticmethod(caps.capturing)
    graph_scope = staticmethod(lambda g, pool: torch.cuda.graph(g, pool=pool))
    unwind_queues = staticmethod(unwind)
    synchronize = staticmethod(lambda: torch.cuda.synchronize())
    empty_cache = staticmethod(lambda: torch.cuda.empty_cache())
    rng_state = staticmethod(lambda: torch.cuda.get_rng_state())
    set_rng_state = staticmethod(lambda s: torch.cuda.set_rng_state(s))
    end_pool_routing = staticmethod(lambda g: torch._C._cuda_endAllocateToPool(torch.cuda.current_device(), g.pool()))
    clear_blas_workspaces = staticmethod(getattr(torch._C, "_cuda_clearCublasWorkspaces", lambda: None))
    reset_generator_capture = staticmethod(reset_generator_capture)

    @staticmethod
    def tree_buffers(pos, rows: int) -> tuple:
        """static (depths, ancestors) a captured verify of a draft tree reads (graph/tree_rows.TreeRows)"""
        return torch.zeros(rows, dtype=pos.dtype, device=pos.device), torch.zeros((rows, rows), dtype=torch.bool, device=pos.device)

    @staticmethod
    def feed_tree(bufs, tree, pos) -> None:
        from kyojin_core.graph.tree_rows import TreeRows
        for buf, x in zip(bufs, (tree.depth, tree.anc) if hasattr(tree, "anc") else TreeRows.inputs(tree, pos)):       # built on the device, or on the host
            buf.copy_(x)

    @staticmethod
    def ple_ops(dev):
        from kyojin_core.backends.torch_ref_ple import TorchPleOps
        return TorchPleOps(dev)

    @staticmethod
    def grow_tokidx(st, need):
        from kyojin_core.backends import tokidx_static
        tokidx_static.ensure(st, need, int(st["ikbuf"].shape[1]), st["ikbuf"].device)
