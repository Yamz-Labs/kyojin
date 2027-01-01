# SPDX-License-Identifier: MIT
"""Backend-neutral pack helpers shared by the MLX and torch weight backends (pure Python + numpy; array maths over an OpTable `o`, graph/ops.py)."""
import numpy as np
from kyojin_core.weights import nvfp4
from kyojin_core.weights.formats import E2M1_SIGNED, NP_DTYPE, Q8_0_FMT, e4m3_lut
from kyojin_core.weights.source import count_indexed


def fmt_view(buf, shape, fmt="u8"):
    return np.frombuffer(buf, dtype=NP_DTYPE[fmt]).reshape(tuple(int(x) for x in shape))


EXL3_GROUP = 256


def stored(o, a, fmt: str, shape, device=None, copy: bool = False):
    """host bytes of a plain dtype -> device array of that dtype (bf16 through int16 bits: numpy has no bf16, and no fp32 detour).
    copy: own the host buffer first (a read-only mmap view must not be aliased by a CPU array)."""
    if isinstance(a, np.ndarray):
        a = np.ascontiguousarray(a)
    x = fmt_view(a, shape, fmt)
    if copy:
        x = x.copy()
    return o.view(o.put(x.view(np.int16), device), "bfloat16") if fmt == "bf16" else o.put(x, device)


def engram_shards(ws, name):
    """`.shard.{i}.weight` names behind an `.engram.ngram.table` name ([] for any other name)"""
    if not name.endswith(".engram.ngram.table"):
        return []
    pre = name[:-len("table")] + "shard."
    return [f"{pre}{i}.weight" for i in range(count_indexed(ws, pre + "{}.weight"))]


def per_expert_pattern(ws, name):
    """(`.moe.experts.{E}.` pattern, expert count) if `name` is stored per expert, else None"""
    pat = name.replace(".moe.experts.", ".moe.experts.{E}.")
    return (pat, count_indexed(ws, pat.replace("{E}", "{}"))) if pat.format(E=0) in ws else None


def dense_expert_names(ws, name):
    """the per-expert names behind a stacked expert name when the pack stores each expert as a dense tensor (HF MoE checkpoints), else None"""
    pe = per_expert_pattern(ws, name) if ".moe.experts." in name else None
    if pe is None or str(ws.get(pe[0].format(E=0)).fmt).lower() not in ("f32", "f16", "bf16"):
        return None
    return [pe[0].format(E=e) for e in range(pe[1])]


def lookup(ws, cache: dict, name: str, bind, missing=lambda name: None, aliases: dict | None = None):
    """THE name -> weight step of every pack provider: cache, else `bind(name, tensor)`; a name the source does not store goes to
    `missing(name)` (grouped / derived objects; None is not cached). With `aliases` the cache is keyed by the tensor's canonical name."""
    key = name if aliases is None else aliases.get(name, name)
    if key in cache:
        return cache[key]
    if name not in ws:
        w = missing(name)
        if w is not None:
            cache[name] = w
        return w
    t = ws.get(name)
    if aliases is not None:
        key = t.name
        for alias in (name, getattr(t, "native", None)):
            if alias and alias != key:
                aliases[alias] = key
        if key in cache:
            return cache[key]
    w = cache[key] = bind(key, t)
    return w


def modelopt_experts(ws, name, t, read, f32, make):
    """a ModelOpt stacked-experts tensor -> make(weight words, scale bytes, mode, outer row factor | None, rows)"""
    w, s, mode, outer, rows = nvfp4.modelopt_experts_arrays(ws, name, t, read)
    fac = None
    if outer is not None:
        am, dn = (f32(x).reshape(-1) for x in outer)
        fac = am / float(dn[0])
    return make(w, s, mode, fac, rows)


def decode_ggml_blocks(o, b, fmt: str, iq4_lut=None):
    """raw ggml blocks (uint8 [..., blocks, block bytes]; q8_0 / q4_0 / q5_0 / iq4_nl) -> fp32 [..., blocks, 32], in device ops only
    (traceable). iq4_nl takes its 16-entry fp32 table on the device of `b`."""
    d = o.cast(o.view(b[..., 0:2], "float16"), "float32")
    if fmt == Q8_0_FMT:
        return o.cast(o.view(b[..., 2:34], "int8"), "float32") * d
    qs = o.cast(b[..., 6:22] if fmt == "q5_0" else b[..., 2:18], "int32")
    lo, hi = qs & 15, qs >> 4
    if fmt == "q5_0":                                          # a 5th bit per value in the 32-bit word at bytes 2..5
        u = o.cast(b[..., 2:6], "int32")
        qh = u[..., 0:1] | (u[..., 1:2] << 8) | (u[..., 2:3] << 16) | (u[..., 3:4] << 24)
        j = o.cast(o.arange_like(16, qs), "int32")              # built on the device: no host upload per call
        lo, hi = lo | (((qh >> j) & 1) << 4), hi | (((qh >> (j + 16)) & 1) << 4)
    q = o.concat([lo, hi], -1)
    if fmt == "iq4_nl":
        return iq4_lut[q] * d
    return (o.cast(q, "float32") - (16.0 if fmt == "q5_0" else 8.0)) * d


def _q4_k(o, b):
    """q4_k blocks uint8 [nb, 144] -> fp32 [nb, 256]"""
    nb = b.shape[0]
    d, dmin = (o.cast(o.view(b[:, a:a + 2], "float16"), "float32") for a in (0, 2))
    s = o.cast(b[:, 4:16], "int32")
    sc = o.concat([s[:, :4] & 63, (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)], 1)
    mn = o.concat([s[:, 4:8] & 63, (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)], 1)
    q = o.cast(b[:, 16:144], "int32").reshape(nb, 4, 32)
    v = o.cast(o.stack([q & 15, q >> 4], 2), "float32")
    return v * (d * o.cast(sc, "float32")).reshape(nb, 4, 2, 1) - (dmin * o.cast(mn, "float32")).reshape(nb, 4, 2, 1)


def _q3_k(o, b):
    """q3_k blocks uint8 [nb, 110] -> fp32 [nb, 256]"""
    nb = b.shape[0]
    hm = o.cast(b[:, 0:32], "int32")
    qs = o.cast(b[:, 32:96], "int32").reshape(nb, 2, 32)
    s = o.cast(b[:, 96:108], "int32")
    d = o.cast(o.view(b[:, 108:110], "float16"), "float32")
    hi = s[:, 8:12]
    sc = o.concat([((s[:, a:a + 4] >> sh) & 15) | (((hi >> (2 * i)) & 3) << 4) for i, (a, sh) in enumerate(((0, 0), (4, 0), (0, 4), (4, 4)))], 1)
    j, n = (o.cast(o.arange_like(c, qs), "int32") for c in (4, 2))
    low = (qs[:, :, None, :] >> (2 * j)[None, None, :, None]) & 3
    bit = (hm[:, None, None, :] >> (4 * n[:, None] + j[None, :])[None, :, :, None]) & 1
    v = o.cast(low - 4 * (1 - bit), "float32").reshape(nb, 2, 4, 2, 16)
    return v * (d * (o.cast(sc, "float32") - 32)).reshape(nb, 2, 4, 2, 1)


def decode_ggml_rows(o, raw, fmt: str):
    """raw uint8 [bytes] of a q8_0 / q4_k / q3_k tensor -> fp32 blocks, in device ops"""
    if fmt == Q8_0_FMT:
        return decode_ggml_blocks(o, raw.reshape(-1, 34), fmt)
    return _q4_k(o, raw.reshape(-1, 144)) if fmt == "q4_k" else _q3_k(o, raw.reshape(-1, 110))


def ring_states(o, packed, k: int):
    """packed [N, words] int16 rings -> (states [N, dim] int64, scales [N] fp16)"""
    words = packed.shape[1] - 1
    dim = words * 16 // k
    scales = o.view(packed[:, :1], "float16").reshape(-1)
    stream = o.cast(packed[:, 1:], "int64") & 0xFFFF
    bit = o.cast(o.arange_like(dim, packed), "int64") * k
    window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % words] << 16)
    sym = (window >> (bit & 15)) & ((1 << k) - 1)
    states = sym                                                              # OR of sym rolled right by j, j * k bits up
    for j in range(1, (15 + k) // k):
        states = states | (o.concat([sym[:, -j:], sym[:, :-j]], 1) << (j * k))
    return states & 0xFFFF, scales


def hadamard(o, x):
    """orthonormal Walsh-Hadamard transform over the last dim (a power of two)"""
    shape, n = x.shape, x.shape[-1]
    x = x.reshape(-1, n)
    h = 1
    while h < n:
        x = x.reshape(-1, n // (2 * h), 2, h)
        x = o.stack((x[:, :, 0] + x[:, :, 1], x[:, :, 0] - x[:, :, 1]), 2)
        h *= 2
    return x.reshape(shape) * (n ** -0.5)


def ring_values(o, rings, codebook, dim: int):
    """trellis rings [N, words] int16 -> codebook value x ring scale, fp32 [N, dim] (before any rotation or bias)"""
    from kyojin_core.weights.exl3_rows import ring_bits
    states, scales = ring_states(o, rings, ring_bits(rings.shape[1], dim))
    return o.cast(codebook[states], "float32") * o.cast(scales, "float32")[:, None]


def exl3_decode_rows(o, raw, signs, codebook):
    """EXL3 trellis rows: raw [N, groups * words] int16 (or its bytes as uint8) + signs [groups, 256] -> float32 [N, groups * 256]"""
    if o.dtype_of(raw) == "uint8":
        raw = o.view(raw, "int16")
    groups, n = int(signs.shape[0]), raw.shape[0]
    vals = hadamard(o, ring_values(o, raw.reshape(n * groups, -1), codebook, EXL3_GROUP)).reshape(n, groups, EXL3_GROUP) * o.to(o.cast(signs, "float32"), o.device_of(raw)).reshape(1, groups, EXL3_GROUP)
    return vals.reshape(n, groups * EXL3_GROUP)


def fq4_unpack(o, packed, scale, offset, group: int = 256):
    """packed uint8 [N, K/2], scale / offset fp16 [N, K/256] -> float32 [N, K] (raw dequant, before the 16-bit cast)."""
    N, Kh = packed.shape
    K = 2 * Kh
    if K % group:
        raise ValueError(f"fractional_q4: K={K} is not a multiple of {group}")
    G = K // group
    if tuple(scale.shape) != (N, G) or tuple(offset.shape) != (N, G):
        raise ValueError(f"fractional_q4: scale / offset shape {tuple(scale.shape)} != ({N}, {G})")
    p = o.cast(packed, "int32")
    q = o.cast(o.stack([p & 0x0F, p >> 4], -1).reshape(N, K), "float32")
    w = (q.reshape(N, G, group) + o.cast(offset, "float32")[..., None]) * o.cast(scale, "float32")[..., None]
    return w.reshape(N, K)


def fq4_materialize(o, raw: dict, group: int = 256) -> dict:
    """in place: every `<base>.weight_packed` with scale + offset siblings becomes `<base>.weight` (bf16); returns `raw`."""
    from kyojin_core.weights.fq4 import has_fq4
    for k in list(raw):
        base = k[:-len(".weight_packed")]
        if not k.endswith(".weight_packed") or not has_fq4(raw, base):
            continue
        raw[base + ".weight"] = o.cast(fq4_unpack(o, raw[k], raw[base + ".weight_scale"], raw[base + ".weight_offset"], group), "bfloat16")
        del raw[k], raw[base + ".weight_scale"], raw[base + ".weight_offset"]
    return raw


def fq4_q4k(packed, scale, offset):
    """packed uint8 [N, K/2], scale / offset [N, K/256] (host arrays) -> q4_k rows uint8 [N, K/256 * 144]. One group = one 256 super-block with every
    sub-scale and sub-min at 1: d = scale, dmin = -offset * scale (fp16)."""
    n, G = scale.shape
    s, b = scale.astype(np.float32), np.empty((n, G, 144), np.uint8)
    b[..., :2] = s.astype("<f2")[..., None].view(np.uint8)
    b[..., 2:4] = (-offset.astype(np.float32) * s).astype("<f2")[..., None].view(np.uint8)
    b[..., 4:12], b[..., 12:16] = 1, 0x11
    c = packed.reshape(n, G, 4, 32, 1) >> np.array([0, 4], np.uint8) & 15                   # natural order: byte j = element 2j | 2j + 1 << 4
    c = c.reshape(n, G, 4, 2, 32)                                                           # q4_k: byte l of a 64-group = element l | l + 32 << 4
    b[..., 16:] = (c[..., 0, :] | c[..., 1, :] << 4).reshape(n, G, 128)
    return b.reshape(n, G * 144)


def fq4_blocks(o, raw: dict) -> dict:
    """in place: every fractional_q4 triple becomes `<base>.weight`, a stored q4_k matrix (fq4_q4k) the shared foreign-quant kernels serve packed,
    instead of its dense 16-bit form (3.5x the bytes)."""
    from kyojin_core.weights.fq4 import GROUP, has_fq4
    from kyojin_core.weights.tensor import Tensor
    for k in list(raw):
        base = k[:-len(".weight_packed")]
        if not k.endswith(".weight_packed") or not has_fq4(raw, base):
            continue
        q, s, z = (o.host(o.contiguous(raw[base + x])) for x in (".weight_packed", ".weight_scale", ".weight_offset"))
        n, G = s.shape
        if q.shape != (n, G * GROUP // 2) or z.shape != (n, G):
            raise ValueError(f"fractional_q4: {base}: packed {q.shape}, scale {s.shape}, offset {z.shape}")
        b = fq4_q4k(q, s, z)
        raw[base + ".weight"] = Tensor(base + ".weight", k, "q4_k", (n, G * GROUP), b.nbytes, lambda b=b: b)
        del raw[k], raw[base + ".weight_scale"], raw[base + ".weight_offset"]
    return raw


def nvfp4_composites(o, raw: dict, skip_suffixes: tuple = ("embed_tokens.weight", "lm_head.weight")) -> dict:
    """Replace every ModelOpt NVFP4 triple of a state dict by a composite Tensor handle (fmt 'nvfp4', numpy parts) that the shared
    foreign-quant kernels serve packed, instead of decoding it to dense (`nvfp4_materialize`, 3.5x the bytes). Returns a new dict.
    skip_suffixes: keys kept as they are (tables read row-wise, not linears)."""
    from kyojin_core.weights.tensor import Tensor

    def part(name, fmt, shape, a):
        return Tensor(name, name, fmt, shape, a.nbytes, lambda: a)

    out = dict(raw)
    for k in nvfp4._composites(raw, lambda w: getattr(w, "ndim", 0) == 2 and o.dtype_of(w) == "uint8"):
        base = k[:-len(".weight")]
        w, s = raw[k], raw[base + ".weight_scale"]
        n, k2 = int(w.shape[0]), int(w.shape[1])
        if k.endswith(skip_suffixes) or tuple(s.shape) != (n, k2 // 8):     # scale [N, K/16] = [N, (K/2) / 8]
            continue
        parts = {"weight": part(base + ".weight", "u8", (n, k2), o.host(o.contiguous(w))),
                 "scale": part(base + ".weight_scale", "f8_e4m3", (n, k2 // 8), o.host(o.view(s, "uint8"))),
                 "weight_scale_2": part(base + ".weight_scale_2", "f32", (1,),
                                        o.host(o.cast(raw[base + ".weight_scale_2"], "float32")).reshape(-1).view(np.uint8)[:4])}
        out[k] = Tensor(base + ".weight", base + ".weight", "nvfp4", (n, k2 * 2), n * k2 + n * k2 // 8 + 4, None, parts=parts,
                        meta={"group_size": 16})
        del out[base + ".weight_scale"], out[base + ".weight_scale_2"]
    return out


def join_rows(ts: list) -> list:
    """packed matrices read by one input, with every run of neighbours of one format, width and matrix scale stored as ONE matrix (their rows one after the
    other): one product instead of one per matrix, the same values. A format whose rows are not independent stays as it is."""
    from kyojin_core.weights.tensor import Tensor

    def key(t):
        if t.fmt == "nvfp4":
            return t.fmt, t.shape[1], t.parts["weight_scale_2"].view().tobytes()
        return (t.fmt, t.shape[1], repr(t.meta)) if not t.parts and len(t.shape) == 2 and t.fmt not in ("f32", "f16", "bf16") else (id(t),)

    def one(run):
        a, shape = run[0], (sum(t.shape[0] for t in run), run[0].shape[1])
        if len(run) == 1:
            return a
        name = "|".join(t.name for t in run)

        def rows(ms):
            b = np.concatenate([np.asarray(m.view()).reshape(m.shape[0], -1) for m in ms])
            return Tensor(name, name, ms[0].fmt, (shape[0], ms[0].shape[1]), b.nbytes, lambda: b, meta=dict(ms[0].meta))
        if not a.parts:
            return rows(run)
        parts = {**a.parts, "weight": rows([t.parts["weight"] for t in run]), "scale": rows([t.parts["scale"] for t in run])}
        return Tensor(name, name, a.fmt, shape, sum(p.nbytes for p in parts.values()), None, parts=parts, meta=dict(a.meta))

    runs = []
    for t in ts:
        if runs and key(runs[-1][0]) == key(t):
            runs[-1].append(t)
        else:
            runs.append([t])
    return [one(r) for r in runs]


def fp8_native(o, u8, scale_raw):
    """e4m3 bytes [R, C] (numpy uint8) read in place as an fp8 array carrying its block scale in `.fp8_scale`"""
    w = o.view(o.put(u8), "float8_e4m3fn")
    w.fp8_scale = o.contiguous(o.cast(scale_raw, "float32"))
    return w


def fp8_blk32(o, w_u8, s_u8):
    """e4m3 bytes [R, C] + per-block power-of-two exponents (bytes, biased by 127) -> dense bf16"""
    ref = o.asarray(np.zeros(1, np.float32))
    w = o.cast_like(o.asarray(e4m3_lut()), ref)[o.cast(o.asarray(w_u8), "int32")]
    s = o.asarray(np.ldexp(np.float32(1), np.asarray(s_u8).astype(np.int32) - 127))
    s = o.repeat_heads(o.repeat_heads(s, w.shape[0] // s.shape[0], 0), w.shape[1] // s.shape[1], 1)
    return o.cast(w * s, "bfloat16")


def nvfp4_materialize(o, raw: dict, dtype: str = "bfloat16", settle=lambda a: None) -> dict:
    """Decode every ModelOpt NVFP4 triple of a state dict (`<p>.weight` U8 + `<p>.weight_scale` + `<p>.weight_scale_2`) to a dense
    `dtype` weight in place, dropping the scales; a dict with no triple is unchanged. Row-chunked; `settle(weight)` runs per weight."""
    for k in nvfp4._composites(raw, lambda w: w.ndim == 2 and o.dtype_of(w) == "uint8"):
        base = k[:-len(".weight")]
        w, s = raw[k], raw[base + ".weight_scale"]
        ref = o.cast(w[:1], "float32")
        e2 = o.cast_like(o.asarray(E2M1_SIGNED), ref)
        if o.dtype_of(s) == "uint8":
            lut = o.cast_like(o.asarray(e4m3_lut()), ref)
            sf = lut[o.cast(s, "int32")]
        else:
            sf = o.cast(s, "float32")
        g = o.cast(raw[base + ".weight_scale_2"], "float32").reshape(-1)[0]
        n, kdim = int(w.shape[0]), int(w.shape[1]) * 2
        rows = max(1, min(4096, (128 << 20) // max(1, kdim * 4)))

        def chunk(lo):
            wc = w[lo:lo + rows]
            nib = o.cast(o.stack([wc & 0x0F, wc >> 4], -1), "int32").reshape(wc.shape[0], kdim)
            vals = e2[nib] * o.repeat_heads(sf[lo:lo + rows], 16, 1) * g
            return o.cast(vals, dtype)

        raw[k] = o.from_rows(n, map(chunk, range(0, n, rows)))
        settle(raw[k])
        del raw[base + ".weight_scale"], raw[base + ".weight_scale_2"]
    return raw
