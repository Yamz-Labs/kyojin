"""EXL3 linears, lm_head, gated MLP and their backend routing written ONCE. No array library here: arrays go through graph/ops.get_ops and the
hooks of the backend (`ek` = its EXL3 kernel module)."""
from __future__ import annotations

import copy
import weakref
from functools import cached_property

from kyojin_core.engine.exl3_state import cached, state
from kyojin_core.engine.kernel_load import load_mlx_kernel
from kyojin_core import ext as kext
from kyojin_core.ext import served_device, served_linear, strided_view_device
from kyojin_core.graph.block_math import head_logits
from kyojin_core.graph.lazy_fold import carry_norm
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.pack_descriptor import cb_of


class Exl3Blocks:
    """backend mixin of the device backends: exl3 weights -> trellis kernels, anything else -> the next class of the MRO. MLX binds its weights
    as callables, graph/device_blocks.KernelBlocks._linear runs them.
    Hooks: `_exl3_takes_mlp(gate, up, down, kw)`, `_exl3_linear(x, weight, bias)`, `_exl3_head(h, vocab, softcap, weight, mult)`,
    `_exl3_mlp(x, act, gate, up, down, limit, **kw)`."""

    def _next(self):
        """the rest of the chain (non-exl3 weights); a named hop so the static fast-path walk scores the exl3 branch, not the dense fallbacks behind it"""
        return super()

    def _is_exl3_w(self, weight):
        return getattr(weight, "fmt", None) == "exl3"

    def linear(self, x, *, weight, bias=None):
        if self._is_exl3_w(weight):
            return self._exl3_linear(x, weight, bias)
        return self._next().linear(x, weight=weight, bias=bias)

    def lm_head(self, h, *, vocab, softcap=0.0, weight=None, mult=1.0, **k):
        if self._is_exl3_w(weight):
            return self._exl3_head(h, vocab, softcap, weight, mult)
        return self._next().lm_head(h, vocab=vocab, softcap=softcap, weight=weight, mult=mult, **k)

    def dense_mlp(self, x, *, act, gate=None, up, down, limit=0.0, **k):
        if self._exl3_takes_mlp(gate, up, down, k):
            return self._exl3_mlp(x, act, gate, up, down, limit, **k)
        return self._next().dense_mlp(x, act=act, gate=gate, up=up, down=down, limit=limit, **k)


class DeviceExl3Blocks(Exl3Blocks):
    """the hooks of a backend whose kernels take their owner: `_exl3_kernels` is its EXL3 kernel module (`ek`)"""

    def plan_weights(self, graph, weights):
        """executor hook (once, first run): sibling EXL3 linears on one input -> one launch (backends/linear_merge)"""
        from kyojin_core.backends import linear_merge
        self._merge_groups = linear_merge.plan_graph(graph, weights, owner=self)
        nxt = getattr(super(), "plan_weights", None)
        return nxt(graph, weights) if nxt else None

    def _exl3_takes_mlp(self, gate, up, down, k):
        return all(map(self._is_exl3_w, (gate, up, down))) and not k.get("beta") and not k.get("linear_beta")   # SiTU (beta) is not silu*up: next in chain

    def _exl3_linear(self, x, weight, bias):
        return self._exl3_kernels.linear(self, x, weight, bias)

    def _exl3_head(self, h, vocab, softcap, weight, mult):
        from kyojin_core.graph.logits_op import head_rows
        return self._exl3_kernels.lm_head(self, head_rows(self, h), vocab, softcap, weight, mult=mult)

    def _exl3_mlp(self, x, act, gate, up, down, limit, **k):
        return self._exl3_kernels.dense_mlp(self, x, act, gate, up, down, limit)

    def moe_experts(self, x, sel, w, **k):
        from kyojin_core.graph.exl3_experts import backend_experts          # that module imports this one
        return backend_experts(self._exl3_kernels, self, x, sel, w, **k)


class _Transposed:
    def __init__(self, lin):
        self.lin = lin

    def __rmatmul__(self, x):
        return self.lin(x)


class BoundExl3:
    """one bound EXL3 linear (or several over one input): `obj(x)` = x @ W.T for any leading dims, result in x's dtype.
    A subclass gives `run(rows2d, **kw)` and, when its kernel takes one input dtype only, `ROW_DTYPE`."""
    fmt = "exl3"
    FRAMEWORK = None
    ROW_DTYPE = None             # the one input dtype of a kernel that takes no other

    @property
    def T(self):
        """`x @ obj.T`, the spelling of a dense weight"""
        return _Transposed(self)

    def to(self, *a, **k):
        return self

    def _rows(self, x):
        x2 = x if x.ndim == 2 else carry_norm(x, x.reshape(-1, x.shape[-1]))       # 2-D rows: no reshape node in a lazy graph
        if self.ROW_DTYPE is None or get_ops(self.FRAMEWORK).is_dtype(x2, self.ROW_DTYPE):
            return x2
        return get_ops(self.FRAMEWORK).cast(x2, self.ROW_DTYPE)

    def __call__(self, x, **kw):
        sh = x.shape
        y = self.run(self._rows(x), **kw)
        y = y if y.ndim == len(sh) == 2 else y.reshape(*sh[:-1], -1)        # the array itself when it has the shape: what lazy_fold noted on it stays
        return y if y.dtype == x.dtype else get_ops(self.FRAMEWORK).cast(y, x.dtype)


class KernelBoundExl3(BoundExl3):
    """one EXL3 linear built from its parts on a kernel object: `factory(trellis, suh, svh, cb) -> callable [rows, K] -> [rows, N]` (default: the
    served Exl3Linear kernel; a test passes a CPU stub)"""
    ROW_DTYPE = "float16"

    def __init__(self, parts, nout, kin, factory=None):
        self.nout, self.kin, self.cb = nout, kin, cb_of(parts)
        build = factory or (lambda t, u, v, cb: load_mlx_kernel("exl3_linear").Exl3Linear(t, u, v, cb=cb))
        self.inner = build(parts["trellis"], parts["suh"], parts["svh"], self.cb)
        # evaluate the packed inner arrays and drop the raw `parts`, so a 100+ GB pack does not hold its trellis twice
        o = get_ops(self.FRAMEWORK)
        arrays = [a for a in (getattr(self.inner, n, None) for n in ("_words", "_suh", "_svh")) if o.is_tensor(a)]
        if arrays:
            o.eval(*arrays)
        self.parts = None

    def run(self, x, fq8: bool = False):
        return self.inner(x, fq8=True) if fq8 else self.inner(x)


class ConcatExl3(BoundExl3):
    """rows of several EXL3 linears over the same input as ONE linear (a table `concat` of EXL3 parts, e.g. q | k | v): each part keeps its own
    rotation signs, so the parts run separately and their outputs join on the last axis (= the rows of the concatenated matrix)."""

    def __init__(self, parts):
        self.parts = list(parts)
        self.nout, self.kin = sum(int(p.nout) for p in self.parts), int(self.parts[0].kin)
        if any(int(p.kin) != self.kin for p in self.parts):
            raise ValueError(f"EXL3 concat: parts with different inputs {[int(p.kin) for p in self.parts]}")

    def __call__(self, x, **kw):
        return get_ops(self.FRAMEWORK).concat([p(x, **kw) for p in self.parts], -1)


def run_op(o, op, x, st, wide=False):
    """one bound operator with a kernel (`op.inner`), an optional sibling group and a dense reference fallback (`op.dense()`), counted in `st`.
    wide: an fp32 result, which the kernels compute at full precision (fp16 otherwise)"""
    g = None if wide else op.group
    if g is not None and op.inner is not None and x.ndim == 2:
        y = g.take(op, x, st)
        if y is not None:
            return y
    xh = o.contiguous(o.cast(x, "float16"))
    if op.inner is not None:
        try:
            y = op.inner.forward(xh, {}, o.dtype("float32") if wide else xh.dtype)
            st["kernel"] += 1
            return y
        except Exception as e:
            op.err = repr(e)
            op.inner = None
    st["fallback"] += 1
    W = o.cast(op.dense(), "float32").T
    return o.cast(o.cast(xh, "float32") @ o.to(W, xh.device), "float32" if wide else "float16")


def _view_book(v) -> str:
    b = getattr(v, "_book", None)
    if b is not None:
        return b
    return "mcg" if getattr(v, "mcg", False) else "mul1" if getattr(v, "mul1", False) else "3inst"


class DraftView:
    """reduced draft head (spec/heads/draft_vocab.py) read in place from the full head's device tiles: zero extra VRAM. 1 row runs the
    int8 sq GEMV on a strided trellis view (the first n/16 tiles of each tile row, the full head's row stride; svh[:n] is a prefix view).
    2..16 rows run exl3_dense_rows with the full head's w_n stride when available (falling back to the view's forward at 2 rows if
    dense_rows is unavailable). Anything the kernel does not take runs the full head instead, once per row count; lm_head slices the output."""

    def __init__(self, full, n: int):
        L = full.inner
        v = copy.copy(L)                                 # LinearEXL3.__init__ would .contiguous() (copy) the view
        for name in [k for c in type(L).__mro__ for k, a in vars(c).items() if isinstance(a, cached_property)]:
            v.__dict__.pop(name, None)                   # the launches chosen for the full weight: most kernels take no row stride
        v.trellis = L.trellis[:, : n // 16]
        v.svh = L.svh[:n]
        v.out_features = n
        self.full, self.n, self.inner, self.group, self.err = full, n, v, None, None
        self.nout, self.kin, self.dev = n, getattr(full, "kin", getattr(full, "in_features", None)), getattr(full, "dev", None)
        self.key = f"{getattr(full, 'key', 'head')}#view{n}"
        self._ok = {}                                    # rows -> the view path ran (False: refused, the full head runs)
        if self.kin is not None and hasattr(v, "suh") and hasattr(v, "K"):
            from kyojin_core.backends import exl3_rows
            exl3_rows.reserve_dense_view(v.trellis, v.suh, v.svh, getattr(v, "K", None), _view_book(v), int(self.kin), n)

    def run(self, x, full_call):
        """(y, ran_view): 1 row via inner.forward, 2..16 rows via exl3_rows.dense (with w_n stride) when eligible, else inner.forward for 2 rows or full_call()"""
        rows = x.shape[0] if x.ndim == 2 else 0
        if self._ok.get(rows) is False:
            return full_call(), False
        if 2 <= rows <= 16:
            from kyojin_core.backends import exl3_rows
            v = self.inner
            args = (exl3_rows.dense_view_args(v.trellis, v.suh, v.svh, getattr(v, "K", None), _view_book(v), int(x.shape[1]), self.n)
                    if hasattr(v, "suh") and hasattr(v, "K") else None)
            if args is not None:
                o = get_ops("torch")
                try:
                    xh = o.contiguous(o.cast(x, "float16"))
                    y = o.empty((rows, self.n), "float16", xh)
                    exl3_rows.dense(xh, [(v.trellis, v.suh, v.svh)], [y], args[0], args[1], w_n=args[2])
                    self._ok[rows] = True
                    return y, True
                except (RuntimeError, ValueError) as e:
                    self._ok[rows] = False
                    self.err = repr(e)
                    return full_call(), False
        if self._ok.get(rows, rows in (1, 2)):
            o = get_ops("torch")
            try:
                xh = o.contiguous(o.cast(x, "float16"))
                y = self.inner.forward(xh, {}, xh.dtype)
                self._ok[rows] = True
                return y, True
            except RuntimeError as e:
                self._ok[rows] = False
                self.err = repr(e)
        return full_call(), False

    def __call__(self, x, st, wide=False):               # the Exl3Op convention; the view itself stays fp16: a draft is verified
        y, ran = self.run(x, lambda: self.full(x, st, True) if wide else self.full(x, st))
        if ran:
            st["kernel"] += 1
        return y


class DraftViewLin(DraftView):
    """the same view on the cuda-glm-qwen backend's op convention (blocks_exl3_gdn_kda.Exl3Linear: op(x, out_dtype=None, params=None))"""

    def __call__(self, x, out_dtype=None, params=None):
        return self.run(x, lambda: self.full(x, out_dtype, params))[0]


_DTYPES = {"i16": "int16", "f16": "float16", "bf16": "bfloat16", "f32": "float32", "i32": "int32", "u8": "uint8"}


def to_torch(t, dev):
    """a plain (non-composite) weights Tensor -> torch tensor on dev, stored dtype, logical shape"""
    o = get_ops("torch")
    return o.put(t.view(), dev).view(o.dtype(_DTYPES[t.fmt])).reshape(tuple(t.shape))


def load_parts(ek, w, dev, e=None) -> dict:
    """the parts of one weight on the device; `e`: of a stacked-experts weight, leading axis = expert (codebook markers mcg / mul1 are shared)"""
    p = {k: to_torch(v, dev) for k, v in w.parts.items()}
    if e is not None:
        p = {k: (v[e] if k in ("trellis", "suh", "svh") else v) for k, v in p.items()}
    return p


def bind_op(ek, owner, w, e=None, tag=""):
    """the bound operator of one weight, cached on the owner: a reduced draft head reads the full head's operator in place (DraftView)"""
    if isinstance(w, ek.Exl3Bound):                      # ERNIE line: weight bound at load (weights/hc_hybrid_exl3.py linear="k1"), already built
        return w.op

    def bind():
        if e is None and isinstance(getattr(w, "parts", None), dict) and "trellis" not in w.parts and getattr(w, "meta", None) and w.meta.get("concat"):
            return Exl3ConcatOp([ek._op(owner, w.parts[str(i)], tag=tag) for i in range(len(w.parts))])
        dev = getattr(owner, "dev", "cuda")
        par = ek.draft_view_for(w, dev) if e is None else None
        if par is not None:
            full = ek._op(owner, par, tag=tag)              # the trunk's head op (bound once, shared)
            if getattr(full, "inner", None) is not None:
                return DraftView(full, int(w.shape[0]))
        return ek.Exl3Op(ek._parts(w, dev, e), w.shape[-2], w.shape[-1], w.name + tag, dev)
    return cached(ek._state(owner)["lin"], (w.name, tag), bind)


class Exl3ConcatOp:
    """row-concatenated composite EXL3 weight (weights/source.py `concat` over EXL3 children): runs each child natively and concatenates along -1.
    Not a member of linear_merge_plan: a member is one `inner` writing one output tensor, so merging the children means a planner that splits a node
    into members and lays their outputs side by side; until then `inner` stays None."""

    def __init__(self, ops):
        self.ops = tuple(ops)
        self.nout = sum(op.nout for op in self.ops)
        self.kin = self.ops[0].kin
        self.dev = self.ops[0].dev
        self.inner = None
        self.group = None

    def __call__(self, x, st, wide=False):
        return get_ops("torch").concat([op(x, st, wide) for op in self.ops], -1)


# ---- one EXL3 weight bound to the served kernels ----------------------------------------------------------------------------------------------------
class Exl3Op:
    """one EXL3 weight bound to the served kernels (+ a lazily built dense fallback)"""

    def __init__(self, parts, nout, kin, key, dev):
        self.parts, self.nout, self.kin, self.dev, self.key = parts, nout, kin, dev, key
        self.inner = self.err = self._dense = None
        self.group = None                           # graph/linear_merge_run.LaunchGroup: sibling linears on the same input row share one launch
        if served_device(dev):
            try:
                p = parts
                self.inner = served_linear()(None, kin, nout, suh=p.get("suh"), svh=p.get("svh"), trellis=p["trellis"], mcg=p.get("mcg"),
                                             mul1=p.get("mul1"), key=key)
            except Exception as e:                  # no served ext on this host: dense fallback (never swallow NativeOnlyError)
                from kyojin_core.identity import NativeOnlyError
                if isinstance(e, NativeOnlyError):
                    raise
                self.err = repr(e)

    def dense(self):
        """[nout, kin] fp16 reference weight (CPU-oracle dequant of kyojin_core.ref.exl3)"""
        if self._dense is None:
            from kyojin_core.ref.exl3 import dequant_parts
            cpu = {k: v.cpu() for k, v in self.parts.items()}            # the oracle runs on CPU tensors (its tables are CPU)
            self._dense = get_ops("torch").to(dequant_parts(get_ops("torch"), cpu, "float16"), self.dev)
        return self._dense

    def __call__(self, x, st, wide=False):
        return run_op(get_ops("torch"), self, x, st, wide)


class Exl3Bound(BoundExl3):
    """one EXL3 linear bound to the kernels from raw parts, no Weight object: `x @ obj.T` (any leading dims), counted in stats(owner).
    fmt "exl3": an EXL3 backend mixin sees it as an exl3 weight (linear / lm_head / dense_mlp)."""
    FRAMEWORK = "torch"

    def __init__(self, owner, parts, nout, kin, key, dtype):
        self.owner, self.dtype = owner, dtype
        self.op = Exl3Op(parts, nout, kin, key, owner.dev)

    def run(self, x):
        return self.op(x, state(self.owner))


def bind(owner, device):
    """returns the `linear=` hook of HcHybridExl3Weights: (parts, out, in, dtype) -> Exl3Bound. `owner` keeps the counters (stats(owner))"""
    owner.dev = device
    return lambda parts, nout, kin, dtype, key="": Exl3Bound(owner, parts, nout, kin, key, dtype)


def draft_view_for(w, dev):
    """the full head's Tensor when `w` is a reduced draft head (meta "draft_of") a CUDA backend should read in place, else None"""
    par = (getattr(w, "meta", None) or {}).get("draft_of")
    return par if par is not None and strided_view_device(dev) else None


# ---- dtype / view reuse with a captured graph -------------------------------------------------------------------------------------------------------
def keep16(owner, weight, x, y) -> bool:
    """fp32 rows in, fp16 projection out, and the backend planned this weight's output for a reader that widens it exactly (fp16 -> fp32 is
    lossless): keep the fp16 tensor instead of one cast launch here. CudaBackend.plan_graph: _k16 = read by a residual add alone,
    _k16i = gdn qkv / z, read inside the gdn block (graph/rec_rows.delta_rows)"""
    o = get_ops("torch")
    if not (o.is_dtype(x, "float32") and o.is_dtype(y, "float16")):
        return False
    nm = getattr(weight, "name", None)
    if nm in getattr(owner, "_k16", ()):
        owner._k16_out = weakref.ref(y)             # the add reading it widens it when its other input is not fp32 (CudaBackend.add)
        return True
    return nm in getattr(owner, "_k16i", ())


def out_dtype(o, x, y):
    """the dtype of an EXL3 projection result: fp32 / bf16 inputs keep theirs, everything else is fp16"""
    return o.cast(y, x.dtype if o.is_dtype(x, "float32") or o.is_dtype(x, "bfloat16") else "float16")


def half_w(w):
    """fp16 [rows, k] contiguous copy of route weights `w`: the twin the producing route_topk launch already wrote (w._f16 = (fp16, version of w)) when w
    is unchanged since, else the cast (a launch)"""
    o = get_ops("torch")
    t = getattr(w, "_f16", None)
    if t is not None and t[1] == w._version and t[0].numel() == w.numel() and o.is_dtype(w, "float32"):
        return t[0].reshape(-1, w.shape[-1])
    return o.contiguous(o.cast(w.reshape(-1, w.shape[-1]), "float16"))


def with_twin(y, y16):
    """y fp32, holding exactly the values of y16 (fp16, same shape): the next fp16 reader takes y16 instead of a cast launch (stale once y is written)"""
    y._f16 = (y16, y._version)
    return y


def widened(y):
    """y as fp32; an fp16 y stays its twin"""
    return with_twin(y.float(), y) if get_ops("torch").is_dtype(y, "float16") else y.float()


def twin16(x):
    """the fp16 twin the launch that produced x wrote, None when there is none or x was written since"""
    t = getattr(x, "_f16", None)
    return t[0] if t is not None and t[1] == x._version and t[0].shape == x.shape else None


def in_dtype(y, dtype):
    """y in the stream's dtype, by its twin where the launch that produced it wrote one"""
    if str(dtype) == "torch.float32":
        return widened(y)
    t = twin16(y) if str(dtype) == "torch.float16" else None
    return y.to(dtype) if t is None else t


def half_memo(owner, x):
    """the fp16 copy of x a producer already wrote: its twin, or owner._hm = (weakref(src), src._version, src16) (CudaBackend's rmsnorm / residual
    add + norm) when x is that source or a view of the same elements and neither was written since; else x itself (the op casts it)"""
    t = twin16(x)
    if t is not None:
        return t
    m = getattr(owner, "_hm", None)
    if m is None or not get_ops("torch").is_dtype(x, "float32") or m[1] != x._version:
        return x
    src = m[0]()
    if src is None:
        return x
    if src is x or (src.data_ptr() == x.data_ptr() and src.dtype == x.dtype and src.numel() == x.numel() and src.is_contiguous() and x.is_contiguous()):
        return m[2] if m[2].shape == x.shape else m[2].view(x.shape)
    return x


# ---- the entry points over a device kernel module `ek` --------------------------------------------------------------------------------------------------
def linear(ek, owner, x, weight, bias=None):
    """x @ W.T on the served trellis kernels; x [..., K] any float dtype, result in x's dtype (fp16 stays fp16)"""
    st = ek._state(owner)
    sh = x.shape
    y = ek._op(owner, weight)(half_memo(owner, x).reshape(-1, sh[-1]), st)
    if x.ndim != 2:
        y = y.reshape(*sh[:-1], -1)                 # 2-D rows: no same-shape view (a stateful block returning a view pays a copy in the batch executor)
    if bias is None and keep16(owner, weight, x, y):
        return y
    o = get_ops("torch")
    y = out_dtype(o, x, y)
    if bias is not None:
        b = owner.T(bias) if hasattr(owner, "T") else owner.W(bias)
        y = y + o.cast(b, y.dtype)
    return y


def lm_head(ek, owner, h, vocab, softcap, weight, mult=1.0):
    if ek.caps.on_accel(h):              # the logits in fp32 out of the product at every row count, never through 16 bits: a verify pass = its one-row steps
        y = ek._op(owner, weight)(half_memo(owner, h).reshape(-1, h.shape[-1]), ek._state(owner), True).reshape(*h.shape[:-1], -1)
    else:
        y = ek.linear(owner, h, weight)
    if mult == 1.0 and softcap and ek.caps.on_accel(y) and y.ndim == 2:     # one kernel: slice + fp32 + softcap (softcap 0 is one slice + cast already)
        try:
            return ek._head_epilogue(y, vocab, softcap)
        except Exception:                                           # no such kernel on this build: the array path
            pass
    o = get_ops("torch")
    return head_logits(o, o.cast(y, "float32")[..., :vocab], softcap, mult)


def dense_mlp(ek, owner, x, act, gate, up, down, limit=0.0):
    """gated MLP on three exl3 projections (each one served trellis kernel call)"""
    st = ek._state(owner)
    y = ek._op(owner, down)(hidden(ek, owner, st, x, act, gate, up, limit), st).reshape(*x.shape[:-1], -1)
    if keep16(owner, down, x, y):
        return y
    return out_dtype(get_ops("torch"), x, y)


# ---- gated MLP fused into the down GEMV's epilogue ----------------------------------------------------------------------------------------------------
def hidden(ek, owner, st, x, act, gate, up, limit):
    """act(gate(x)) * up(x) of the rows of x (fp16 [rows, I])"""
    x2 = half_memo(owner, x).reshape(-1, x.shape[-1])
    return ek._gated_hidden(act, ek._op(owner, gate)(x2, st), ek._op(owner, up)(x2, st), limit)


def _one_row(x) -> bool:
    return x.is_cuda and x.numel() == x.shape[-1]


def mlp_gate_pre(ek, owner, x, act, gate, up, limit):
    """the shared expert's hidden a = act(gate(x), up(x)) (fp16 [1, I]); None = outside the contract. Independent of the routed output: may run
    on a forked stream."""
    if not _one_row(x):
        return None
    return get_ops("torch").contiguous(hidden(ek, owner, ek._state(owner), x, act, gate, up, limit))


def _epi_down(ek, owner, down, routed, logit):
    """the down operator when its GEMV epilogue can take `routed + half(. * sigmoid(logit))` (one token row, fp16 routed [1, H] and logit [1],
    ext.dec_gemv_epi), else None"""
    o = get_ops("torch")
    on_device = routed.is_cuda
    if not (on_device and o.is_dtype(routed, "float16") and routed.is_contiguous() and o.is_dtype(logit, "float16") and logit.numel() == 1):
        return None
    od = ek._op(owner, down)
    if getattr(od, "inner", None) is None or od.group is not None or not getattr(od.inner, "dec_ok", False) or routed.numel() != od.nout:
        return None
    return od if getattr(kext.load_ext(), "dec_gemv_epi", False) else None


def _epi_gemv(ek, owner, od, x, a, logit, routed):
    y = od.inner.dec_gemv(a.reshape(1, -1), 1, routed.dtype, epi_gate=logit.reshape(1), epi_add=routed.reshape(-1))
    ek._state(owner)["kernel"] += 1
    return y.reshape(*x.shape[:-1], -1)


def mlp_gate_post(ek, owner, x, a, down, logit, routed):
    """routed + half(down(a) * sigmoid(logit)) in the down GEMV's epilogue. None = outside the contract."""
    od = _epi_down(ek, owner, down, routed, logit)
    return None if od is None else _epi_gemv(ek, owner, od, x, a, logit, routed)


def mlp_gate_add(ek, owner, x, act, gate, up, down, limit, logit, routed):
    """dense_mlp + sigmoid_gate + add in the down GEMV's epilogue, bitwise the three per-block ops. None = outside the contract (the caller runs
    the per-block ops)."""
    if not _one_row(x):
        return None
    od = _epi_down(ek, owner, down, routed, logit)
    return None if od is None else _epi_gemv(ek, owner, od, x, mlp_gate_pre(ek, owner, x, act, gate, up, limit), logit, routed)
