"""Bind B3 WeightSource tensors to MLX objects for the Executor: dense -> mx array, GGUF quantised matrix -> kyojin_mlx ForeignLinear (oracle repack
foreign_gguf.to_pack, same bits). Lookup by the name the graph asks for: native GGUF name first (the Hy4 / DS4.1 builders use native names),
canonical second. Stacked experts are not bound here (see W4_models_mlx.md)."""
import re
import numpy as np
import mlx.core as mx
from kyojin_core.backends.mlx import _km
from kyojin_core.ref.exl3_k import code_of, exl3_k_from_width

DENSE = {"f32": np.float32, "f16": np.float16}


class GgufStack:
    """Stacked GGUF experts [E, out, in] of one role; `switch(gate_stack, up_stack)` (called on the down stack) -> kyojin_mlx ForeignSwitchGLU (same repack as foreign_skeleton_stored)."""
    _sw = {}

    def __init__(self, t):
        self.t = t

    def _devpack(self):
        GF, FL = _km("foreign_gguf"), _km("foreign_linear")
        raw, tn, k = self.t.view(), self.t.fmt.upper(), self.t.shape[-1]
        packs = FL.pmap(lambda e: GF.to_pack(tn, raw[e], k), range(self.t.shape[0]))
        dp = FL.DevPack(packs)
        mx.eval([a for a in (dp.qs, dp.meta, dp.gs) if isinstance(a, mx.array)])
        return dp

    def switch(self, gate, up, clamp=0.0):
        key = (id(gate), id(up), id(self), clamp)
        if key not in GgufStack._sw:
            FL = _km("foreign_linear")
            sw = FL.ForeignSwitchGLU(gate._devpack(), up._devpack(), self._devpack(), limit=float(clamp) if clamp > 1e-6 else None)
            GgufStack._sw[key] = sw
        return GgufStack._sw[key]


class RowTable:
    """Embedding-like table kept in its stored format on the memmap; `rows(ids)` dequantises only the rows asked for (GGUF dequant, f32)."""

    def __init__(self, t):
        self.t, self.k = t, t.shape[-1]
        self.raw = t.view()

    def rows(self, ids):
        GF = _km("foreign_gguf")
        r = np.asarray(ids, np.int64)
        u, inv = np.unique(r.reshape(-1), return_inverse=True)
        d = np.asarray(GF.dequant(self.t.fmt.upper(), np.ascontiguousarray(self.raw[u]), self.k), np.float32).reshape(len(u), self.k)
        return mx.array(d[inv].reshape(r.shape + (self.k,)))


ROW_TABLES = ("token_embd.weight", "per_layer_token_embd.weight", "embed.weight", "engram.table.weight")


_CH = []


def pace(jump_gib=1.0, window=30.0):
    """Load pacing for the Mac: wait while the macOS compressor grew more than jump_gib in the last `window` s (the owner's leakguard kills a job at +8 GiB / 60 s; it is
    not bypassed, the load just goes slower). KYOJIN_PACE=0 off."""
    import os, time, subprocess
    if os.environ.get("KYOJIN_PACE", "1") == "0":
        return
    rd = lambda: int(subprocess.check_output(["sysctl", "-n", "vm.compressor_bytes_used"]).strip()) / 2**30
    while True:
        now, c = time.time(), rd()
        _CH[:] = [(t, v) for t, v in _CH if now - t < window] + [(now, c)]
        if c - min(v for _, v in _CH) <= jump_gib:
            return
        time.sleep(8)


_FDS = {}
_MM = {}


def _drop(path, fd, off, n):
    """Discard the clean cached pages inside [off, off+n) (msync MS_INVALIDATE on a read-only map), as kyojin_mlx.loadcache does for the served loader: otherwise
    cache + resident weights exceed RAM and macOS compresses the idle anonymous weights (the compressor jump the leakguard kills)."""
    import mmap, ctypes
    mm = _MM.get(path)
    if mm is None:
        mm = _MM[path] = mmap.mmap(fd, 0, prot=mmap.PROT_READ)
        _MM[path + "#b"] = np.frombuffer(mm, np.uint8, count=1).__array_interface__["data"][0]
        lc = ctypes.CDLL("/usr/lib/libc.dylib"); lc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; _MM["lc"] = lc
    PG = 16384
    lo, hi = -(-(off) // PG) * PG, (off + n) // PG * PG
    if hi > lo:
        _MM["lc"].msync(ctypes.c_void_p(_MM[path + "#b"] + lo), hi - lo, 2)


def _pread_into(t, dst):
    """Read the stored bytes of tensor `t` (its `loc`) straight into the numpy buffer `dst` with F_NOCACHE: the pack bytes do not stay in the unified page cache
    (an mmap read of ~180 GiB fills it, memory gets tight and the macOS compressor starts squeezing everyone's pages = leakguard trigger). False if no loc."""
    import os, fcntl
    if getattr(t, "loc", None) is None:
        return False
    path, off = t.loc
    fd = _FDS.get(path)
    if fd is None:
        fd = _FDS[path] = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, 48, 1)                                  # F_NOCACHE
    # F_NOCACHE only bypasses the cache for page-aligned offset / length / buffer: read the aligned superset into an aligned scratch, copy the slice out.
    PG = 16384
    n = dst.nbytes
    lo = off - off % PG
    hi = -(-(off + n) // PG) * PG
    scratch = np.empty(hi - lo + PG, np.uint8)
    base = (-scratch.ctypes.data) % PG
    sv = memoryview(scratch)[base:base + hi - lo]
    got = 0
    while got < hi - lo:
        r = os.preadv(fd, [sv[got:]], lo + got)
        if r <= 0:
            break
        got += r
    if got < off - lo + n:
        raise IOError(f"{path}: short read at {lo + got}")
    dst.view(np.uint8)[:] = np.frombuffer(sv, np.uint8, count=n, offset=off - lo)
    _drop(path, fd, off, n)
    return True


class KMoeExperts:
    """DS4.1 routed experts of one layer: the served kyojin_mlx MoeGather over the per-expert EXL3 tensors `layers.L.moe.experts.E.{gate,up,down}.weight`
    restacked (ragged Stack, as kyojin_mlx.restack / exl3_moe_experts.stack_experts). Called as experts(x, sel, w) -> [rows, h] (routing weight before the down
    projection + fp8 fake quant of its input, the DS4.1 convention; rows chunked like the served `_moe_rows`)."""
    packed = True

    def __init__(self, ws, layer, n_expert, limit, topk):
        self.ws, self.layer, self.n, self.limit, self.topk, self.moe = ws, layer, n_expert, limit, topk, None

    def _stack(self, proj):
        """One pass, one anonymous buffer: the mmap views of the 384 experts are copied once into a single preallocated uint32 buffer (no per-expert np.array copy,
        no np.concatenate), moved to one mx array, the buffer dropped at once. suh/svh are tiny."""
        from kyojin_core.backends.mlx import _km
        M = _km("moe")
        ts = [self.ws.get(f"layers.{self.layer}.moe.experts.{e}.{proj}.weight") for e in range(self.n)]
        cb = ts[0].meta.get("codebook", "mul1")
        trs = [t.parts["trellis"] for t in ts]
        kt, nt = trs[0].shape[:2]
        assert all(tuple(x.shape[:2]) == (kt, nt) for x in trs)
        sizes = [int(np.prod(x.shape)) // 2 for x in trs]
        off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.uint32)
        assert int(off[-1]) < 2 ** 32
        buf = np.empty(int(off[-1]), np.uint32)
        b16 = buf.view(np.int16)
        for e, x in enumerate(trs):
            if not _pread_into(x, b16[2 * int(off[e]):2 * int(off[e + 1])]):
                b16[2 * int(off[e]):2 * int(off[e + 1])] = np.asarray(x.view()).view(np.int16).reshape(-1)
        words = mx.array(buf); mx.eval(words); del buf, b16
        ks = np.array([code_of(exl3_k_from_width(x.shape[2])) for x in trs], np.uint8)
        suh = np.stack([np.asarray(t.parts["suh"].view()).view(np.float16).reshape(t.parts["suh"].shape) for t in ts])
        svh = np.stack([np.asarray(t.parts["svh"].view()).view(np.float16).reshape(t.parts["svh"].shape) for t in ts])
        return M.Stack(words, mx.array(off), mx.array(ks), mx.array(suh), mx.array(svh), int(kt), int(nt), cb)

    def build(self):
        from kyojin_core.backends.mlx import _km
        M = _km("moe")
        pace()
        st = {}
        for r in ("gate", "up", "down"):
            st[r] = self._stack(r); s = st[r]
            mx.eval(s.offset, s.k, s.suh, s.svh); mx.clear_cache()
        pace()
        self.moe = M.MoeGather(st["gate"], st["up"], st["down"], self.topk, limit=self.limit, wpre=True, fq=True, alpha=1.0, beta=0.0, act="swiglu")

    def __call__(self, x, sel, w):
        if self.moe is None:
            self.build()
        from kyojin_core.backends.mlx import _km
        from kyojin_core.backends.mlx_act_fakequant import fake_quant_fp8_ue8m0
        h, k = x.shape[-1], sel.shape[-1]
        xq = fake_quant_fp8_ue8m0(x)                                        # served: switch_mlp(fake_quant_fp8_ue8m0(x), ...) (the routed input only; the shared expert reads x)
        y = _km("patch")._moe_rows(self.moe, xq.reshape(-1, h).astype(mx.float16), sel.reshape(-1, k).astype(mx.int32), w.reshape(-1, k).astype(mx.float32))
        return y.reshape(*x.shape[:-1], h).astype(x.dtype)


class Binder:
    def __init__(self, ws, out_dtype=None):
        self.ws, self.by_native = ws, {ws.get(n).native: n for n in ws.names()}
        self.out_dtype = out_dtype or mx.float16
        self.cache = {}
        self.absorb_f32 = True
        self.bf16_to = None
        self.ssd_group, self.ssd_threads, self.token_map = [], 16, None      # SsdEngramTable siblings (prefetch targets), pread threads, token map (path or array) of DS4.1
        self.plus1 = None                     # regex of norm weights stored as (w) for x * (1 + w) (HF Qwen3.5): the served path adds 1 on load

    EXPERTS = re.compile(r"^layers\.(\d+)\.moe\.experts\.(gate|up|down)\.weight$")
    moe_limit, moe_topk, moe_n = 10.0, 6, 384                  # DS4.1 swiglu_limit, num_experts_per_tok, n_routed_experts (config)

    def has(self, name):
        if self.EXPERTS.match(name):
            return f"layers.{self.EXPERTS.match(name).group(1)}.moe.experts.0.gate.weight" in self.ws
        return name in self.ws or name in self.by_native or self._slices(name) is not None

    def _slices(self, name):
        """DS4.1 grouped output projection: `<p>.o_a.weight` is stored as G EXL3 slices `<p>.o_a.slice.N.weight` (name rule attn.o_a). Returns their canonical names, in order, or None."""
        if not name.endswith(".o_a.weight") or name in self.ws:
            return None
        pre, n = name[:-len("weight")] + "slice.", 0
        while pre + f"{n}.weight" in self.ws:
            n += 1
        return [pre + f"{i}.weight" for i in range(n)] if n else None

    def tensor(self, name):
        return self.ws.get(self.by_native.get(name, name))

    def _ssd(self, t):
        """Flagged ssd_rows tensor: never mapped. f8_e4m3 [rows, 256] + .scale companion (DS4.1 mxfp8) -> SsdEngramTable; a one-part table (Hy4 GGUF f8) -> weights.rowtable.GgufRows."""
        from kyojin_core.weights.rowtable import GgufRows, SsdRowTable
        from kyojin_core.backends.mlx_engram import SsdEngramTable
        rt = SsdRowTable.from_source(self.ws, t.name, threads=self.ssd_threads)
        if "scale" in rt.parts:
            import json, os
            tb = SsdEngramTable(rt, int(t.name.split(".")[1]), self.ssd_group)
            tm = self.token_map or os.path.join(os.path.dirname(t.loc[0]), "engram_token_map.json")
            tb.token_map = np.asarray(json.load(open(tm)) if isinstance(tm, str) else tm, np.int64)
            return tb
        import mlx.core as mx
        from kyojin_core.backends.mlx import _km
        return GgufRows(rt, t.fmt, t.shape[-1], _km("foreign_gguf").dequant, mx.array)

    def _exl3(self, t):
        from kyojin_core.backends.mlx import _km as km
        E = km("exl3_linear")
        P = t.parts
        arr = lambda k, dt: mx.array(np.ascontiguousarray(P[k].view()).view(dt).reshape(P[k].shape))
        return E.Exl3Linear(arr("trellis", np.int16), arr("suh", np.float16), arr("svh", np.float16), None, cb=t.meta.get("codebook", "mul1"))

    def _exl3_group(self, ts):
        """G per-group EXL3 slices -> the served kyojin_mlx.patch.Exl3MultiLinear (grouped GEMV; the fp8 round trip of the attention output folded in: fq_in, DS4.1 checkpoint)."""
        from kyojin_core.backends.mlx import _km as km
        P = km("patch")
        def stk(k, dt):
            return mx.stack([mx.array(np.ascontiguousarray(t.parts[k].view()).view(dt).reshape(t.parts[k].shape)) for t in ts])
        return P.Exl3MultiLinear(stk("trellis", np.int16), stk("suh", np.float16), stk("svh", np.float16), ts[0].meta.get("codebook", "mul1"), fq_in=True)

    def __call__(self, name):
        if name in self.cache:
            return self.cache[name]
        if not self.has(name):
            return None
        m = self.EXPERTS.match(name)
        if m:                                              # one KMoeExperts per layer, all three roles share it
            key = f"layers.{m.group(1)}.moe.experts"
            if key not in self.cache:
                self.cache[key] = KMoeExperts(self.ws, int(m.group(1)), self.moe_n, self.moe_limit, self.moe_topk)
            self.cache[name] = self.cache[key]
            return self.cache[name]
        sl = self._slices(name)
        if sl is not None:
            v = self._exl3_group([self.ws.get(n) for n in sl])
            self.cache[name] = v
            return v
        t = self.tensor(name)
        v = None
        if t.ssd:
            v = self._ssd(t)
        elif t.fmt == "exl3":
            v = self._exl3(t)
        elif t.fmt == "f8_e4m3" and name.endswith(".weight") and (name[:-6] + "scale") in self.ws:       # DS4.1 block-32 fp8 dense (Engram wkv): served sanitize = expand to bf16, then fp16
            sc = np.ascontiguousarray(self.ws.get(name[:-6] + "scale").view()).view(np.uint8)
            w = mx.from_fp8(mx.array(np.ascontiguousarray(t.view()).view(np.uint8).reshape(t.shape)), mx.float32)
            s = mx.power(2.0, mx.array(sc.reshape(-1, sc.shape[-1])).astype(mx.float32) - 127.0)
            s = mx.repeat(mx.repeat(s, w.shape[0] // s.shape[0], axis=0), w.shape[1] // s.shape[1], axis=1)
            v = (w * s).astype(mx.bfloat16)
            v = v.astype(self.bf16_to) if self.bf16_to is not None else v
        elif t.fmt in DENSE or t.fmt == "bf16":
            raw = np.ascontiguousarray(t.view())
            if t.fmt == "bf16":
                v = mx.array(raw.view(np.uint16).reshape(t.shape)).view(mx.bfloat16)
                if self.bf16_to is not None:
                    v = v.astype(self.bf16_to)
            else:
                v = mx.array(raw.view(DENSE[t.fmt]).reshape(t.shape))
        elif name in ROW_TABLES and t.fmt not in ("f32", "f16", "bf16"):
            v = RowTable(t)
        elif name.endswith("_exps.weight") and len(t.shape) == 3:
            v = GgufStack(t)
        elif len(t.shape) == 2:
            GF, FL = _km("foreign_gguf"), _km("foreign_linear")
            tn = t.fmt.upper()
            pk = GF.to_pack(tn, np.ascontiguousarray(t.view()), t.shape[1])
            v = FL.make_linear(pk, None, self.out_dtype)
            v.pack = pk
        elif len(t.shape) == 3 and t.fmt in ("q8_0", "q4_k", "q5_k", "q6_k") and self.absorb_f32:     # MLA k_b / v_b: dequantised to f32 like the served skeleton
            GF = _km("foreign_gguf")
            raw = np.ascontiguousarray(t.view()).reshape(-1, t.view().shape[-1])
            v = mx.array(np.asarray(GF.dequant(t.fmt.upper(), raw, t.shape[-1]), np.float32).reshape(t.shape))
        else:
            raise NotImplementedError(f"{name}: {t.fmt} {t.shape}")
        if self.plus1 is not None and isinstance(v, mx.array) and v.ndim == 1 and self.plus1.search(name):
            v = v + 1.0
        self.cache[name] = v
        return v
