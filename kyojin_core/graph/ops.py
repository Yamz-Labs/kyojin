# SPDX-License-Identifier: MIT
"""Block OpTable: the tensor primitives shared block / head maths is written against, once, for mlx and torch.

Shared maths (spec/heads/*, graph/ops_hc, graph/ops_mla, moe plans) calls `get_ops(kind)`; only the primitives below differ per
backend. Fused / quantized kernels stay on `Backend` (backend.py) and are NOT part of this table.

Conventions (identical on both tables):
- activations `[..., T, D]`; attention tensors `[B, H, T, hd]`; weights `[out, in]` (`linear` = x @ w.T [+ bias]).
- `sdpa`: GQA by head-count ratio; `mask` boolean broadcastable to `[B, H, Tq, Tk]`, True = attend.
"""
from __future__ import annotations

import importlib
import weakref
from typing import Any, Literal, Protocol

_FUSED_RMS: bool | None = None          # torch table: use F.rms_norm when torch has it (resolved on first use; tests may pin it)


class OpTable(Protocol):
    kind: Literal["mlx", "torch"]

    def rmsnorm(self, x, w, eps: float): ...
    def linear(self, x, w, bias=None): ...
    def rms32(self, x, w, eps: float): ...
    def rope_tnh(self, x, theta: float, offset): ...
    def sdpa(self, q, k, v, mask=None, scale: float = 1.0): ...
    def softmax(self, x, axis: int = -1): ...
    def argmax(self, x, axis: int | None = None): ...
    def token_argmax(self, x): ...
    def top_sorted(self, x, k: int): ...
    def logsumexp(self, x, axis: int = -1): ...
    def concat(self, xs, axis: int = 0): ...
    def gather(self, x, idx, axis: int = 0): ...
    def cast(self, x, dtype: str): ...
    def cumsum(self, x, axis: int): ...
    def sign(self, x): ...
    def fused(self, key, fn): ...
    def fp8_round(self, x): ...
    def pow2_ceil(self, x): ...  # 2 ** ceil(log2(x)) as fp32, x positive finite
    def view(self, x, dtype: str): ...
    def asarray(self, x, dtype: str | None = None): ...
    def to_numpy(self, x): ...
    # block-math primitives (graph/block_math.py): keepdims row sum, stable descending top-k ids, last-axis gather, ...
    def ssum(self, x, axis: int = -1): ...
    def rsqrt(self, x): ...
    def sqrt(self, x): ...
    def softplus(self, x): ...
    def where(self, c, a, b): ...
    def clamp_min(self, x, v: float): ...
    def top_idx(self, x, k: int): ...
    def take_last(self, x, idx): ...
    def cast_like(self, x, ref): ...
    def mm32(self, x, w): ...
    def bmm(self, a, b): ...
    def mean_last(self, x): ...
    def mean_axis(self, x, axis: int): ...
    def silu(self, x): ...
    def log(self, x): ...
    def exp(self, x): ...
    def stack(self, xs, axis: int = 0): ...
    def repeat_heads(self, x, rep: int, axis: int): ...
    def take_along(self, x, idx, axis: int = -1): ...
    def permute(self, x, *axes): ...
    def relu(self, x): ...
    def gelu_tanh(self, x): ...
    def clip(self, x, lo: float, hi: float): ...
    def falses(self, shape: tuple, like): ...
    def put_along(self, x, idx, src, axis: int): ...
    def arange_like(self, n: int, ref): ...
    def broadcast(self, x, shape): ...
    def eye(self, n: int, ref): ...
    def addmm(self, base, a, b): ...
    def layer_norm(self, x, w, bias, eps: float): ...


def cat_rows_with(parts: list, is_arr, concat, share_one=lambda p: True):
    """per-session outputs -> ONE row-stacked array when all are arrays with one trailing shape, else the list; a lone part is returned as-is when share_one(part)"""
    if all(is_arr(o) for o in parts) and len({tuple(o.shape[1:]) for o in parts}) <= 1:
        return parts[0] if len(parts) == 1 and share_one(parts[0]) else concat(parts)
    return list(parts)


def close_scaled(ops, a, b, atol: float, rtol: float) -> bool:
    """same shape, b finite wherever a is, and |a - b| <= atol + rtol * max|a| elementwise (fp32)"""
    if a.shape != b.shape:
        return False
    a, b = ops.cast(a, "float32"), ops.cast(b, "float32")
    if not bool(((b - b) == 0).all()) and bool(((a - a) == 0).all()):
        return False
    scale = float(abs(a).max()) if 0 not in a.shape else 0.0
    return bool((abs(a - b) <= atol + rtol * scale).all())


class SameObject:
    """the identity of an input object, without keeping it alive: a strong ref would pin one prefill-chunk activation per group (11 GB at 8192 rows)"""
    __slots__ = ("ref",)

    def __init__(self, x):
        self.ref = weakref.ref(x)

    def __eq__(self, o):
        x = self.ref()
        return x is not None and isinstance(o, SameObject) and o.ref() is x


class _Shared:
    """Maths written once over the few primitives a table supplies (`_np`: namespace-like ops below)."""
    INDEX = "int32"                  # dtype of positions and ids that index an array
    device: Any = None               # where a table bound to one step makes its arrays (None: one memory)
    short_rows = 8                   # rows of a decode / verify step (graph/mla_forward.mla_rows)

    def input_sig(self, x): return SameObject(x)     # equal for two calls on the same input (graph/linear_merge_run: parked outputs)
    def held_input(self, x): return None             # what must stay alive while input_sig(x) is compared
    def send(self, a, dev): return self.to(self.asarray(a), dev)     # a host array on its way to the device: the caller does not wait for the work queued before it
    def send_long(self, values, dev): return self.as_long(values, dev)
    def stream_capturing(self) -> bool: return False

    heads_window = staticmethod(lambda s, window: False)       # graph/mla_forward.heads_prefill takes the rows of a sliding window
    heads_block = 0                    # graph/mla_forward.heads_prefill: latent rows decompressed at a time (0 = all)
    def heads_ok(self, s): return False                                              # no MLA kernels: the masked dense attention serves every row
    def prompt_kernel(self, kind, s, sel, sinks, window): return None
    def select_ok(self, kind, s, sinks, window): return False                       # graph/mla_forward.select_prefill
    def list_kernel(self, s, sinks): return None
    def rows_dtype(self, s): return "float16"
    def latent_rows(self, kind, s, sel, sinks, window, short): return None


    # ---- same call in every array library (`xp` = the library module of the table) ----
    xp: Any = None

    def dtype(self, name): return getattr(self.xp, name)
    def is_dtype(self, x, dtype): return x.dtype == self.dtype(dtype)
    def dtype_of(self, x): return str(x.dtype).split(".")[-1]
    def view(self, x, dtype): return self.contiguous(x).view(self.dtype(dtype))
    def sigmoid(self, x): return self.xp.sigmoid(x)
    def tanh(self, x): return self.xp.tanh(x)
    def exp(self, x): return self.xp.exp(x)
    def log(self, x): return self.xp.log(x)
    def sqrt(self, x): return self.xp.sqrt(x)
    def rsqrt(self, x): return self.xp.rsqrt(x)
    def cos(self, x): return self.xp.cos(x)
    def sin(self, x): return self.xp.sin(x)
    def sign(self, x): return self.xp.sign(x)
    def erf(self, x): return self.xp.erf(x)
    def round(self, x): return self.xp.round(x)
    def clip(self, x, lo, hi): return self.xp.clip(x, lo, hi)
    def minimum(self, a, b): return self.xp.minimum(a, b)
    def einsum(self, eq, *xs): return self.xp.einsum(eq, *xs)
    def zeros_like(self, x): return self.xp.zeros_like(x)
    def broadcast(self, x, shape): return self.xp.broadcast_to(x, shape)
    def argmax(self, x, axis=None): return x.argmax(axis)
    def token_argmax(self, x):                                           # graph/token_guard: -1 where the winner is not above -inf
        am = self.argmax(x, -1)
        return self.where(self.take_along(x, am[..., None], -1)[..., 0] > float("-inf"), am, -1)
    def cumsum(self, x, axis): return x.cumsum(axis)
    def cummax(self, x, axis): return self.xp.cummax(x, axis=axis)
    def take_last(self, x, idx): return self.take_along(x, idx, -1)
    def logsumexp(self, x, axis=-1): return self.xp.logsumexp(x, axis)
    def logaddexp(self, a, b): return self.xp.logaddexp(a, b)
    def finfo_min(self, dtype): return self.xp.finfo(dtype).min
    def stack(self, xs, axis=0): return self.xp.stack(list(xs), axis)
    def concat(self, xs, axis=0): return self.xp.concatenate(list(xs), axis)
    def stack_rows(self, rows): return self.stack(rows)                   # rows that only get read: a framework may hand out a view
    def mean_axis(self, x, axis): return self.xp.mean(x, axis)
    def mean_last(self, x): return self.xp.mean(x, -1, True)
    def ssum(self, x, axis=-1): return self.xp.sum(x, axis, True)
    def bmm(self, a, b): return a @ b
    def mm32(self, x, w): return self.linear(x, w)                       # fp32 x [T, K] @ w [N, K].T
    def arange_like(self, n, ref): return self.arange(0, n, self.device_of(ref))   # the library's default index dtype
    def pool_key_lists(self, sel, n_tot): return None                      # one launch for qsa_allow.PoolRows.key_lists
    def to_numpy(self, x): return self.host(self.cast(x, "float32"))

    def asarray(self, x, dtype=None):
        a = self.array(x)                                                # `array`: the library's host/array -> array
        return a if dtype is None else self.cast(a, dtype)

    # ---- graph/batch.py: row-stacked sessions ----
    def mask_fill(self, x, mask, value): return self.where(mask, value, x)
    def materialize(self, *arrays): self.eval(*arrays)
    def submit(self, *arrays): self.eval(*arrays)                          # launch without waiting, where the library can

    def next_block(self, done: list, *arrays):
        """a row block of a long call goes to the device while the host builds the next one; wait only for the block BEFORE it, whose scratch must be
        free first (peak = two blocks, the device never idles between them). done: the blocks so far, `arrays` joins them"""
        self.submit(*arrays)
        if done:
            self.materialize(*done[-1])
        done.append(arrays)

    # fused on some hardware: a framework with the kernel overrides these
    def from_rows(self, n, parts):
        """row chunks -> one [n, ...] array, preallocated (peak = one chunk above the result)"""
        out, lo = None, 0
        for p in parts:
            if out is None:
                if p.shape[0] == n:
                    return p
                out = self.new_rows(p, n)
            out[lo:lo + p.shape[0]] = p
            lo += p.shape[0]
        return out

    def pair_rope(self, dims, base, device, scaling=None):
        """-> rope(x [..., S, hd], pos, inverse): rotary of the last `dims` values in interleaved pairs (2j, 2j + 1) at positions
        pos .. pos + S - 1, periods as mlx_mla_dsa._MlaDsaRoPE (inf-padded)"""
        import numpy as np

        from kyojin_core.kv.mla_dsa_plan import rope_inv_freqs_np
        periods = self.put(np.asarray(rope_inv_freqs_np(dims, base, scaling), np.float32), device or "cpu")   # angle = position / period

        def rope(x, pos, inverse: bool = False):
            nope = x.shape[-1] - dims
            ang = (self.arange(0, x.shape[-2], self.device_of(x), self.dtype("float32")) + pos)[:, None] / periods[None]
            if inverse:
                ang = -ang
            c, s = self.cos(ang), self.sin(ang)
            xf = self.cast(x, "float32")
            a, b = xf[..., nope::2], xf[..., nope + 1::2]
            rot = self.stack([a * c - b * s, a * s + b * c], -1)
            return self.cast(self.concat([xf[..., :nope], rot.reshape(*rot.shape[:-2], -1)], -1), x.dtype)
        return rope

    def sink_attend(self, q, kv, mask, sinks, scale):
        """q [1, H, L, hd], kv [1, 1, S, hd] shared by the heads, additive mask [1, 1, L, S]; sinks [H] = one logit per head with a zero value"""
        k32 = self.cast(kv, "float32")
        sc = (self.cast(q, "float32") @ k32.swapaxes(-1, -2)) * scale + self.cast(mask, "float32")
        sink = self.cast(sinks, "float32").reshape(1, -1, 1, 1)
        sc = self.concat([sc, self.broadcast(sink, (*sc.shape[:-1], 1))], -1)
        return self.cast(self.softmax(sc, -1)[..., :-1] @ k32, q.dtype)

    GQA_FOLD = True                  # block_attend: the query heads of a KV head as more query rows of it (no repeated K / V)

    def block_attend(self, q, kk, vv, mask, scale):
        """q [B, NH, HD] over kk / vv [S, NKV, HD], mask [S] -> [B, NH * HD]"""
        B, NH, HD = q.shape
        rep = NH // kk.shape[1] if self.GQA_FOLD else 1
        n = rep * B
        y = self.sdpa(self.permute(q.reshape(B, -1, rep, HD), 1, 2, 0, 3).reshape(1, -1, n, HD), kk.swapaxes(0, 1)[None], vv.swapaxes(0, 1)[None],
                      mask=self.broadcast(mask[None, None, None, :], (1, 1, n, kk.shape[0])), scale=scale)
        return self.permute(y[0].reshape(-1, rep, B, HD), 2, 0, 1, 3).reshape(B, NH * HD)

    def key_rows(self, q, k, v, idx, valid, scale, sinks, pos_q, pos_k, window): return None      # graph/key_attn: a kernel reading the keys in place

    def key_attend(self, q, k, v, ids, ok, scale, sinks):
        """q [t, Hq, D] over the keys ids [t, K] of k / v [N, Hkv, D], gathered per row, ok bool [t, K], sinks [Hq] or None -> [t, Hq, D]; fp32 softmax, a row without a key gives 0"""
        (t, Hq, D), Hkv = q.shape, k.shape[1]
        s = self.einsum("thgd,tkhd->thgk", self.cast(q, "float32").reshape(t, Hkv, -1, D), self.cast(k[ids], "float32")) * scale
        s = self.where(ok[:, None, None, :], s, float("-inf"))
        if sinks is not None:
            s = self.concat([s, self.broadcast(self.cast(sinks, "float32").reshape(1, Hkv, -1, 1), (*s.shape[:-1], 1))], -1)
        p = self.xp.nan_to_num(self.softmax(s, -1)[..., :ids.shape[1]], nan=0.0)
        return self.cast(self.einsum("thgk,tkhd->thgd", p, self.cast(v[ids], "float32")).reshape(t, Hq, D), q.dtype)

    def ring_write(self, buf, slots, rows, axis): return self.put_rows(buf, rows, slots, axis)

    def draft_attend(self, q, k, v, ck, cv, ok):
        """draft heads q [H, L, hd] over the cached ck / cv [KVH, S, hd] + the block's own k / v, boolean mask ok [L, S + L] -> [L, H * hd]"""
        H, L, hd = q.shape
        n_kv, g, S = ck.shape[0], H // ck.shape[0], ck.shape[1]    # the q heads of a group are rows of its kv head: K / V are read once, not per q head
        qs = self.cast_like(q.reshape(n_kv, g * L, hd) * hd ** -0.5, ck)        # the products in the context's own dtype: it is read where it is stored
        sc = self.cast(self.concat([qs @ ck.swapaxes(1, 2), qs @ self.cast_like(k, ck).swapaxes(1, 2)], -1), "float32")
        sc = self.mask_fill(sc.reshape(n_kv, g, L, -1), ~ok[None, None], float("-inf"))
        a = self.cast_like(self.softmax(sc, -1).reshape(n_kv, g * L, -1), cv)
        a = self.cast(a[..., :S] @ cv, "float32") + self.cast(a[..., S:] @ self.cast_like(v, cv), "float32")
        return self.permute(a.reshape(H, L, hd), 1, 0, 2).reshape(L, -1)

    def is_row_tensor(self, x, n: int) -> bool:
        return self.is_tensor(x) and x.ndim > 0 and x.shape[0] == n

    def cat_rows(self, parts: list):
        return cat_rows_with(parts, self.is_tensor, self.concat, self.owns_data)

    def as_index_tensor(self, head_idx, ref):
        return head_idx if self.is_tensor(head_idx) else self.as_long(list(head_idx), self.device_of(ref))

    def positions(self, pos, ref):
        """a run of positions (a range) as the device row a block reads; a tensor passes through"""
        return pos if self.is_tensor(pos) else self.arange(pos[0], pos[-1] + 1, self.device_of(ref))

    def hc_input_norm(self, hidden, T: int, hc: int, H: int, eps: float, hnorm, hw, off: float, like):
        """RMSNorm of the hc-stacked hidden [T, hc * H] with one weight row per stream, fp32 math -> ([T, hc, H] in the stream dtype, hw).
        hw = the (hnorm + off) copy on the device: kept by eager frameworks, rebuilt inside a capture or a trace."""
        hs = self.cast(hidden.reshape(T, hc, H), "float32")
        w = hw
        if w is None or self.device_of(w) != self.device_of(hs):
            w = self.contiguous((self.cast(self.to(hnorm, self.device_of(hs)), "float32") + off).reshape(1, hc, H))
            if not self.TRACES and not self.capturing(hs):
                hw = w
        y = hs * self.rsqrt(self.mean_last(hs * hs) + eps) * w
        dt = like.dtype if self.HC_OUT16 is None else "float32" if self.dtype_of(like) == "float32" else self.HC_OUT16
        return self.cast(y, dt), hw

    def _rope_rot(self, x, c, s, dims):
        """half-split rotation of x[..., :dims] by cos c / sin s (fp32), the tail kept; fp32 out"""
        h, f = dims // 2, "float32"
        x1, x2 = self.cast(x[..., :h], f), self.cast(x[..., h:dims], f)
        r = self.concat([x1 * c - x2 * s, x2 * c + x1 * s], -1)
        return self.concat([r, self.cast(x[..., dims:], f)], -1) if dims < x.shape[-1] else r

    def rope_inv(self, dims, base, dev=None):
        return base ** (-self.cast(self.arange(0, dims // 2, dev), "float32") * 2 / dims)

    def draft_attend_sessions(self, q, k, v, rings, anchors, window: int, ctx_window: int, causal: bool):
        return None                                                              # one launch for every session's draft_attend, None: one call each
    def draft_ring_write(self, k, v, pos, who, rings) -> bool: return False      # one launch for the new ring rows of every session
    def draft_launches(self) -> bool: return False                               # the two above are served on this device
    def draft_attends(self) -> bool: return self.draft_launches()                # draft_attend_sessions is served on this device (it may answer None)
    def draft_tree(self, table, root, k, kids, rows): return None                  # glue_ops.draft_tree, None: the round's tree is built on the host
    def group_conv(self, x, base, dyn, gs, nb, side): return None                 # the one-launch form (glue_ops.group_conv), None: spec/head_ops writes it out

    def rope_tnh(self, x, theta, offset):
        """half-split rotary of x [T, nh, hd] at positions offset .. offset + T - 1 (offset: int, or a 0-d array of a traced step)"""
        return self._rope1(x.swapaxes(0, 1), offset, int(x.shape[-1]), theta).swapaxes(0, 1)

    def _rope1(self, x, pos, dims, base):
        """half-split rotary of the leading `dims` of x [.., S, hd]; pos: int or 0-d array (positions pos .. pos + S - 1), or one position per row"""
        dev = self.device_of(x)
        if isinstance(pos, int):
            p = self.arange(pos, pos + x.shape[-2], dev)
        elif getattr(pos, "ndim", 1) == 0:
            p = self.arange(0, x.shape[-2], dev) + pos
        else:
            p = self.as_long(pos, dev)
        ang = self.cast(p, "float32")[:, None] * self.rope_inv(dims, base, dev)[None]
        return self.cast(self._rope_rot(x, self.cos(ang), self.sin(ang), dims), self.dtype_of(x))


def _factory() -> dict:
    """framework -> (graph op table module, class) from backends/registry.FRAMEWORKS (imported late: the graph tier loads no framework)"""
    from ..backends.registry import FRAMEWORKS
    return {k: v["ops"] for k, v in FRAMEWORKS.items()}


_TABLES: dict[str, Any] = {}


def traces(framework: str) -> bool:
    """OpTable.TRACES (lazy arrays) read without loading the table, so a bind needs no array library"""
    from ..backends.registry import FRAMEWORKS
    return FRAMEWORKS[framework]["traces"]


def get_ops(framework: str) -> OpTable:
    """Framework name (the array library, not the device): cuda / rocm / cpu all run on torch. One cached instance each."""
    factory = _factory()
    if framework not in factory:
        raise ValueError(f"get_ops: unknown framework {framework!r}")
    if framework not in _TABLES:
        mod_name, cls_name = factory[framework]
        cls = getattr(importlib.import_module(mod_name), cls_name)
        _TABLES[framework] = cls()
    return _TABLES[framework]


def ops_of(x):
    """the OpTable of the array library x belongs to, None for anything else"""
    root = type(x).__module__.split(".", 1)[0]
    return get_ops(root) if x is not None and root in _factory() else None
