"""Tensor-core split kernels of the packed-KV decode attention, one host body for both vendors: cu/qdec.cu + cu/qdec_rows.cu (many rows: verify steps)
built with NVRTC on sm_80+, qdec.hip (gfx11.5, wave32 WMMA) built with hipcc. Compiled at first use, cached on disk. They write split-K partials of
both K and V packed, full (non-windowed) attention, no softcap; `route` is their entry in kv/paged.decode, None = the Triton kernels run the call.

What a vendor keeps: its sources and flags (_compile), its config / split tables (kv/packed_plan: qdec_cfg, wmma_cfg), the residency query of its driver.
Switches: EXL3_QDEC=0 (CUDA), EXL3_QDEC_HIP=0 (ROCm).
"""
import ctypes
import os
import sys
from types import SimpleNamespace

import torch

from kyojin_core.backends import caps
from kyojin_core.kv import packed_plan as PP, paged as PG
from .. import jit

HIP = bool(torch.version.hip)
VENDOR = "hip" if HIP else "cuda"
_DIR = os.path.dirname(os.path.abspath(__file__))
_CU_DIR = os.path.join(_DIR, "cu")
_FORMAT = os.path.join(_CU_DIR, "qdec_format.cuh")
_COMMON = os.path.join(_CU_DIR, "qdec_common.cuh")
SOURCES = {"split": os.path.join(_CU_DIR, "qdec.cu"), "rows": os.path.join(_CU_DIR, "qdec_rows.cu"), "hip": os.path.join(_DIR, "qdec.hip")}
ROWS_MODE = os.environ.get("EXL3_QDEC_ROWS", "1")          # cu/qdec_rows.cu. 0: never, 1: only where qdec.cu cannot, 2: always
_CACHE = os.path.expanduser(os.environ.get("EXL3_QDEC_CACHE", "~/.cache/kyojin" if HIP else "~/.cache/exl3_qdec"))
_kernels = {}
_bufs, _retired = {}, []
STATS = {"built": 0, "failed": 0, "capture_miss": 0}
_said = set()


def _off(reason):
    """ONE stderr line per distinct reason: the kernels are off for some calls, the Triton split kernel runs them"""
    if reason not in _said:
        _said.add(reason)
        print(f"qdec off: {reason}, Triton split", file=sys.stderr, flush=True)


def _bindings():
    """'' when cuda-python's cuda.bindings (nvrtc + driver: the compile and the launch) imports, else the reason. Not a hard dependency
    (pyproject extra 'cuda'): without it every call stays on the Triton split kernel."""
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
        return ""
    except Exception as e:
        return f"cuda-python missing ({type(e).__name__}: {str(e)[:80]})"


_NO_BINDINGS = "" if HIP else _bindings()
NATIVE_OK = not HIP and not _NO_BINDINGS                   # the CUDA kernels can launch here (the TurboQuant pool pass asks this)
ENABLED = (os.environ.get("EXL3_QDEC_HIP") if HIP else os.environ.get("EXL3_QDEC")) != "0" and not _NO_BINDINGS
if _NO_BINDINGS and os.environ.get("EXL3_QDEC") != "0":
    _off(_NO_BINDINGS)


def runs_on(device=None) -> bool:
    """the sources fit this card: qdec.hip uses gfx11.5-only WMMA (gfx1150..1153), asked per device"""
    if not HIP:
        return True
    try:
        return bool(jit.device_supported(device))
    except Exception:                                      # noqa: BLE001
        return False


# ------------------------------------------------------------------ build
def _compile(cfg, arch=None):
    """the binary of a cfg: an hsaco path for `arch`, else a cubin for the current CUDA device"""
    if arch is not None:
        extra = PP.qdec_defines(cfg, DW=cfg["dw"], HAS_SINKS=int(cfg["sinks"]), VPF=int(cfg.get("vpf", False)), SMM1=int(cfg.get("smm", 0)))
        extra += os.environ.get("EXL3_QDEC_HIP_FLAGS", "").split()
        return jit.hipcc(SOURCES["hip"], ["-ffp-contract=off", "--no-gpu-bundle-output", f"-I{_CU_DIR}", *extra], "qdec_hip", arch, cache=_CACHE,
                         deps=(_FORMAT,))
    defs = dict(ST=cfg["st"], BLOCK_ROWS=cfg["block_rows"], HD_PAD=PP.pow2_ceil(cfg["hd"]))
    if cfg.get("tqhm"):                                    # TurboQuant head-major pool: sink / window / rows per block
        defs.update(TQHM=1, SINKN=int(cfg["sinkn"]), WIN=int(cfg["win"]), RB=int(cfg["rb"]))
    defs["L2HINT"] = int(os.environ.get("EXL3_QDEC_L2HINT") or 1)       # L2 evict_first on K/V, evict_last on the scales
    defs["FASTDQ"] = 1 if cfg.get("tq") else int(os.environ.get("EXL3_QDEC_FASTDQ") or 1)        # permuted-order PRMT/LOP3 bit-plane unpack
    if os.environ.get("EXL3_QDEC_ABL"):
        defs["ABL"] = int(os.environ.get("EXL3_QDEC_ABL"))
    src = "#define INFINITY __int_as_float(0x7f800000)\n" + open(_COMMON).read() + "\n" + open(SOURCES["rows" if cfg.get("rows_kernel") else "split"]).read()
    major, minor = torch.cuda.get_device_capability()
    opts = [f"--gpu-architecture=sm_{major}{minor}", f"-I{_CU_DIR}", *PP.qdec_defines(cfg, **defs)]
    return jit.nvrtc(src, "qdec.cu", opts, open(_FORMAT).read(), _CACHE)


def _build_knobs():
    """the switches _compile bakes into the binary: part of the kernel cache key, so a run-time flip picks (or builds) the other kernel"""
    return (os.environ.get("EXL3_QDEC_L2HINT", "1"), os.environ.get("EXL3_QDEC_FASTDQ", "1"), os.environ.get("EXL3_QDEC_ABL"),
            os.environ.get("EXL3_QDEC_HIP_FLAGS", ""))


class _Kernel:
    """a loaded split kernel: fn, shared (its dynamic shared memory), rows (per program in the partials), combine (its own reduce, or None)"""

    def __init__(self, cfg, device=None):
        self.cfg, self.device, self.combine = cfg, device, None
        if HIP:
            _, self.rows, self.shared = PP.wmma_geometry(cfg["hd"], cfg["nqh"], cfg["nkv"], cfg["qlen"], cfg["nw"], cfg["dw"], cfg.get("smm", 0), cfg.get("sxmul", 0))
            self.fn, self.combine = jit.load("hip", _compile(cfg, jit.device_arch(device)), "qdec_split", "qdec_combine")
            return
        from cuda.bindings import driver
        self.rows, self.shared = cfg["block_rows"], PP.qdec_geometry(cfg)["shared"]
        image = _compile(cfg)
        torch.cuda.current_stream()                        # context
        self.fn, = jit.load("cuda", image, "qdec_split_rows" if cfg.get("rows_kernel") else "qdec_split")
        if self.shared + PP.qdec_static_smem(cfg) > 48 * 1024:       # the opt-in covers static + dynamic
            r, = driver.cuFuncSetAttribute(self.fn, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, self.shared)
            assert r == driver.CUresult.CUDA_SUCCESS, r

    def blocks_per_sm(self):
        """resident blocks per multiprocessor. CUDA: the driver's count for this block size / shared memory / registers. HIP: dynamic LDS only; torch
        counts a gfx11.5 WGP (2 CUs of 64 KiB) as one multiprocessor, so 128 KiB each (matches the measured residency steps: 3 blocks of 36 KiB)"""
        if not hasattr(self, "_bps"):
            if HIP:
                n = 2 * int(getattr(torch.cuda.get_device_properties(jit.device_index(self.device)), "shared_memory_per_multiprocessor", 65536)) // max(self.shared, 1)
            else:
                from cuda.bindings import driver
                r, n = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(self.fn, 32 * self.cfg["nw"], self.shared)
                assert r == driver.CUresult.CUDA_SUCCESS, r
            self._bps = max(1, n)
        return self._bps

    def launch(self, grid, ptrs, ints, tq=None, sess=None):
        """ptrs: q, k, v, block table, seqlens, (CUDA: out,) sums, maxs, k / v scales, h32; ints: split_len, pages per sequence, partials;
        tq: the codebooks (TurboQuant pool); sess: kv/paged.entry's address table"""
        books = [tq.cbk16, tq.cbv16] if tq is not None else [None, None]
        tail = [*books, sess] if HIP else [sess, *books]
        jit.launch(VENDOR, self.fn, grid, jit.DEVICES[VENDOR]["wave"] * self.cfg["nw"], _ptrs(ptrs) + [ctypes.c_int(i) for i in ints] + _ptrs(tail), shared=self.shared)


def _ptrs(xs):
    return [ctypes.c_void_p(x.data_ptr() if hasattr(x, "data_ptr") else x) for x in xs]


def get_kernel(cfg, device=None):
    """the built kernel for a cfg, or None when the Triton split kernel must run this call: the compile / module load failed (cached per cfg: never
    retried), or on CUDA the cfg is first seen inside a graph capture (a compile + cuModuleLoadData must not run in a capture; the served shapes are
    built by the eager warm-up pass that precedes every capture; a HIP graph takes the module load)"""
    key = (getattr(device, "index", None) if HIP else None, tuple(sorted(cfg.items())), _build_knobs())
    if key in _kernels:
        return _kernels[key]
    what = f"cfg qlen={cfg['qlen']} hd={cfg['hd']} bits={cfg['kb']}/{cfg['vb']}"
    if not HIP and torch.cuda.is_current_stream_capturing():
        STATS["capture_miss"] += 1
        _off(f"{what} first seen inside a CUDA-graph capture")
        return None
    try:
        k = _Kernel(cfg, device)
        STATS["built"] += 1
    except Exception as e:                                 # compiler / driver error: this cfg stays on Triton
        k = None
        STATS["failed"] += 1
        _off(f"{what} build failed ({type(e).__name__}: {str(e)[-300:]})")
    _kernels[key] = k
    return k


# ------------------------------------------------------------------ plan
def make_cfg(q_len, n_q_heads, n_kv_heads, head_dim, k_bits, v_bits, page_size, sm_scale, *, block_rows=16, key_lo=0, bsz=1, device=None):
    """Kernel config for a call, or None when the Triton kernels must run it. key_lo: KVWIN, positions below it are not attended"""
    if not ENABLED or not runs_on(device):
        return None
    shape = q_len, n_q_heads, n_kv_heads, head_dim, k_bits, v_bits, page_size, True, sm_scale
    if HIP:
        return PP.wmma_cfg(*shape, False, key_lo, False, bsz, knob=os.environ.get)
    return PP.qdec_cfg(*shape, block_rows, key_lo, False, rows_mode=ROWS_MODE, knob=os.environ.get)


def tq_cfg(*shape):
    """the TurboQuant pool pass (kv/packed_plan.qdec_tq_cfg), None without the CUDA driver API"""
    return PP.qdec_tq_cfg(*shape, os.environ.get) if NATIVE_OK else None


def _buf(ref, name, n):
    """a partial buffer kept per device: a captured graph still holds the pointer of a retired one, so it is never freed"""
    key = (ref.device.index, name)
    b = _bufs.get(key)
    if b is None or b.numel() < n:
        if b is not None:
            _retired.append(b)
        b = _bufs[key] = torch.empty(max(n, 2 * b.numel() if b is not None else 0), dtype=torch.float32, device=ref.device)   # x2: the kept ones sum below the last
    return b


def _packed_call(c) -> bool:
    """raw pointers: contiguous int32 words and tables, fp16 scales"""
    ks, vs = c.qc[:2]
    words = c.k_cache, c.v_cache, c.block_table, c.cache_seqlens
    return c.qc[2] > 0 and c.qc[3] > 0 and all(t.is_contiguous() and t.dtype == torch.int32 for t in words) and all(
        t.is_contiguous() and t.dtype == torch.float16 for t in (ks, vs))


def route(kit, c, max_k_len):
    """the tensor-core kernels as a route of kv/paged.decode; None: the Triton kernels; a row predicate when fewer rows per pass fit (HIP: the Triton
    fallback of a long verify step costs 15-20x). KVWIN (key_lo = S): the split kernel attends [S, q - W], the fp16 ring partial the rest"""
    if not ENABLED or not _packed_call(c) or not runs_on(c.q.device):
        return None
    (bsz, q_len, nqh, hd), dev, nkv = c.q.shape, c.q.device, c.n_kv_heads
    stride, rows, h_blocks = kit.row_layout(q_len, nqh // nkv, c.hd_pad)

    def make(n, bsz=1):
        return make_cfg(n, nqh, nkv, hd, c.qc[2], c.qc[3], c.k_cache.shape[1], c.scale, block_rows=rows, key_lo=c.key_lo, bsz=bsz, device=dev)

    cfg = make(q_len, bsz)
    if cfg is None:
        return (lambda n: make(n) is not None) if HIP else None
    kern = get_kernel(cfg, dev)                            # None: build failed / first seen in a capture
    many = HIP or cfg.get("rows_kernel")                   # all of a kv head's (query, head) rows in one program
    if kern is None or not (many or h_blocks == 1):
        return None
    programs = bsz * nkv
    splits = PP.native_splits(cfg, caps.units(dev), programs, max_k_len, kern.blocks_per_sm, os.environ.get, wmma=HIP)
    if cfg.get("rows_kernel"):
        stride = q_len

    def launch(ns, split_len, po, pml):
        out = [] if HIP else [c.out]
        kern.launch((programs, splits[0]), [c.q, c.k_cache, c.v_cache, c.block_table, c.pool_seqlens, *out, po, pml, *c.qc[:2], c.h32],
                    [split_len, c.block_table.shape[1], ns], sess=c.sess)

    def combine(po, pml, ns):
        jit.launch("hip", kern.combine, (programs, q_len * (nqh // nkv)), hd, _ptrs([po, pml, c.out, c.h32, None]) + [ctypes.c_int(ns)])      # None: no sinks

    r = SimpleNamespace(programs=programs, rows=kern.rows, splits=splits, launch=launch, writes_out=False)       # partials only: combine even one split
    if kern.combine is None:
        return PG.ends(kit, c, r, stride)
    r.width, r.alloc, r.combine = hd, (lambda name, n: _buf(c.q, name, n)), combine
    r.ring = lambda po, pml, ns: kit.ring_part(c, po, pml, ns, programs, 1, max(16, PP.pow2_ceil(kern.rows)), layout=2, pad=hd, rpp=kern.rows)
    return r
