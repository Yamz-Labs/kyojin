# SPDX-License-Identifier: MIT
"""numpy reference decoder of foreign_pack.Pack (float32 weights of a stored layout): the oracle of the kernel tests and bench tools."""
import numpy as np

from kyojin_core.ext.mlx.foreign_pack import (  # noqa: E501
    DENSE_FMT, E2M1, E4M3_TAB, FORMATSK, FORMATS_L5, FP8B_FMT, FP8_FMT, KVALUES_IQ4NL, K_META_WORDS, NVFP4_FMT, Pack, Q8_0_FMT, _e4m3, _k4_codes, _k4_scales, unpack_nibbles,
)


def _e8m0(b):
    return np.ldexp(np.float32(1.0), np.asarray(b, np.int32) - 127).astype(np.float32)


def _k4_w(p, q):
    """float32 [n, k] of a q4_k / q5_k pack from its codes q [n, nsb, 4, 2, 32]: d sc q - dmin mn."""
    n, nsb = p.n, p.k // 256
    q = q.astype(np.float32)
    sc, mn, hd = _k4_scales(p)
    return (hd[..., 0, None, None, None] * sc.reshape(n, nsb, 4, 2)[..., None] * q - hd[..., 1, None, None, None] * mn.reshape(n, nsb, 4, 2)[..., None]).reshape(n, p.k)


def dequant(p: Pack, g=True) -> np.ndarray:
    """float32 [n, k] of the pack's weights (semantic reference of the layout; gscale applied when g). Leading expert dims are not handled here."""
    n, k = p.n, p.k
    if p.fmt == DENSE_FMT:
        return p.qs.astype(np.float32)
    if p.fmt == FP8_FMT:
        w = E4M3_TAB[p.qs]
        return w * np.broadcast_to(np.asarray(p.gscale, np.float32).reshape(-1, 1), (n, 1)) if g else w
    if p.fmt == FP8B_FMT:
        w = (E4M3_TAB[p.qs].reshape(n, k // 32, 32) * p.meta.astype(np.float32)[..., None]).reshape(n, k)
        return w * np.broadcast_to(np.asarray(p.gscale, np.float32).reshape(-1, 1), (n, 1)) if g else w
    if p.fmt == Q8_0_FMT:
        return (p.qs.view(np.int8).astype(np.float32).reshape(n, k // 32, 32) * p.meta.astype(np.float32)[..., None]).reshape(n, k)
    if p.fmt in FORMATSK:
        return _dequant_k(p)
    if p.fmt in ("q4_0", "iq4_nl"):
        q = p.qs.reshape(n, k // 32, 16)
        q = np.concatenate([q & 15, q >> 4], -1)
        d = p.meta.astype(np.float32)[..., None]
        w = (q.astype(np.float32) - 8) * d if p.fmt == "q4_0" else KVALUES_IQ4NL[q] * d
        return w.reshape(n, k)
    if p.fmt == "q4_k":
        return _k4_w(p, _k4_codes(p))
    codes = unpack_nibbles(p.qs)
    if p.fmt == NVFP4_FMT:
        s = _e4m3(np.ascontiguousarray(p.meta).view(np.uint8).reshape(n, k // 16))
        w = (E2M1[codes].reshape(n, k // 16, 16) * s[..., None]).reshape(n, k)
        return w * np.float32(p.gscale) if g else w
    s = _e8m0(p.meta.reshape(n, k // 32))
    return (E2M1[codes].reshape(n, k // 32, 32) * s[..., None]).reshape(n, k)


def _dequant_l5(p: Pack) -> np.ndarray:
    """float32 [n, k] of a q4_1 / q5_0 / q5_1 pack from the device layout (see foreign_gguf._to_pack_l5): w = q d + m (q4_1, q5_1), (q - 16) d (q5_0)."""
    n, k = p.n, p.k
    nu = k // 32
    mw = np.ascontiguousarray(p.meta).reshape(n, -1)
    h16 = lambda w: (w & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    if p.fmt == "q5_0":
        d = np.stack([h16(mw), h16(mw >> 16)], -1).reshape(n, -1)[:, :nu].reshape(n, nu, 1)
        m = np.float32(0.0)
    else:
        d, m = h16(mw).reshape(n, nu, 1), h16(mw >> 16).reshape(n, nu, 1)
    q = p.qs.reshape(n, nu, 16)
    x = np.concatenate([q & 15, q >> 4], -1).astype(np.float32)
    if p.fmt != "q4_1":
        hw = np.ascontiguousarray(p.extra["hi"]).reshape(n, nu, 1)
        x += (((hw >> np.arange(32, dtype=np.uint32)) & 1) << 4).astype(np.float32)
    if p.fmt == "q5_0":
        return ((x - 16) * d).reshape(n, k).astype(np.float32)
    return (x * d + m).reshape(n, k).astype(np.float32)


def _dequant_k(p: Pack) -> np.ndarray:
    """float32 [n, k] of a K-format pack, from the device layout (independent of the GGUF reader: tests compare the two)."""
    n, k = p.n, p.k
    nsb, nu = k // 256, k // 32
    if p.fmt in FORMATS_L5:
        return _dequant_l5(p)
    if p.fmt == "q5_k":
        return _k4_w(p, _k4_codes(p, True))
    if p.fmt in ("q3_k", "iq3_s", "iq3_xxs"):
        return _dequant_k3(p)
    if p.fmt in ("q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m"):
        return _dequant_k2(p)
    qu = p.qs.reshape(n, nu, 16)
    lo = np.concatenate([qu & 15, qu >> 4], -1).astype(np.uint32)                       # [n, nu, 32] natural element order
    if p.fmt == "iq4_xs":
        m = p.meta.reshape(n, nsb, 2)
        d = (m[..., 0] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        sh, sl = m[..., 0] >> 16, m[..., 1]
        ib = np.arange(8, dtype=np.uint32)
        ls = ((sl[..., None] >> (8 * (ib >> 1) + 4 * (ib & 1))) & 15) | (((sh[..., None] >> (2 * ib)) & 3) << 4)
        dl = d[..., None] * (ls.astype(np.int32) - 32).astype(np.float32)               # [n, nsb, 8]
        return (KVALUES_IQ4NL[lo].reshape(n, nsb, 8, 32) * dl[..., None]).reshape(n, k)
    m = p.meta.reshape(n, nsb, 5)
    sc = np.ascontiguousarray(m[..., :4]).view(np.int8).reshape(n, nsb, 16).astype(np.float32)
    d = (m[..., 4] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    hw = p.extra["hi"].reshape(n, nu, 2, 1)
    h2 = (hw >> (2 * np.arange(16, dtype=np.uint32))) & 3                               # [n, nu, 2, 16]
    q = (lo | (h2.reshape(n, nu, 32) << 4)).astype(np.float32) - 32.0
    return (q.reshape(n, nsb, 16, 16) * (d[..., None] * sc)[..., None]).reshape(n, k)


def _dequant_k3(p: Pack) -> np.ndarray:
    """float32 [n, k] of a Q3_K / IQ3_S / IQ3_XXS pack from the device layout (see foreign_gguf._to_pack_k3)."""
    from kyojin_core.weights import ggml_grids as G
    n, k = p.n, p.k
    nsb, nu = k // 256, k // 32
    hi = p.extra["hi"].reshape(n, nu)
    if p.fmt == "q3_k":
        qw = np.ascontiguousarray(p.qs).view("<u4").reshape(n, nu, 2, 1)
        codes = ((qw >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(n, nu, 32).astype(np.int32)
        hb = ((hi[..., None] >> np.arange(32, dtype=np.uint32)) & 1).astype(np.int32)
        m = p.meta.reshape(n, nsb, 5)
        sc = np.ascontiguousarray(m[..., :4]).view(np.int8).reshape(n, nsb, 16).astype(np.float32)
        d = (m[..., 4] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        return ((codes + 4 * hb - 4).astype(np.float32).reshape(n, nsb, 16, 16) * (d[..., None] * sc)[..., None]).reshape(n, k)
    idx = p.qs.reshape(n, nu, 8)
    bit = np.arange(8, dtype=np.uint32)
    if p.fmt == "iq3_xxs":
        grid = np.array(G.IQ3XXS_GRID, "<u4").view(np.uint8).reshape(-1, 4).astype(np.float32)
        d = (p.meta.reshape(n, nsb) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        db = (np.repeat(d[..., None], 8, -1).reshape(n, nu) * (0.5 + (hi >> 28).astype(np.float32)) * 0.5)
        ks = np.array(G.KSIGNS_IQ2XS, np.uint8)
        sg = ks[(hi[..., None] >> (7 * np.arange(4, dtype=np.uint32))) & 127]                        # [n, nu, 4]
        gg = grid[idx].reshape(n, nu, 4, 8)
    else:
        grid = np.array(G.IQ3S_GRID, "<u4").view(np.uint8).reshape(-1, 4).astype(np.float32)
        m = p.meta.reshape(n, nsb, 4)
        d = (m[..., 0] & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
        qh = np.ascontiguousarray(m[..., 1:3]).view(np.uint8).reshape(n, nu).astype(np.int32)
        ls = np.ascontiguousarray(m[..., 3]).view(np.uint8).reshape(n, nsb, 4)
        ls = np.stack([ls & 15, ls >> 4], -1).reshape(n, nu).astype(np.float32)
        db = np.repeat(d[..., None], 8, -1).reshape(n, nu) * (1 + 2 * ls)
        l = np.arange(4)
        i1 = idx[..., 0::2].astype(np.int32) | ((qh[..., None] << (8 - 2 * l)) & 256)
        i2 = idx[..., 1::2].astype(np.int32) | ((qh[..., None] << (7 - 2 * l)) & 256)
        gg = np.concatenate([grid[i1], grid[i2]], -1)
        sg = ((hi[..., None] >> (8 * np.arange(4, dtype=np.uint32))) & 255).astype(np.uint8)
    neg = ((sg[..., None] >> bit.astype(np.uint8)) & 1) != 0
    return (db[..., None, None] * gg * np.where(neg, -1.0, 1.0)).reshape(n, k).astype(np.float32)


def _dequant_k2(p: Pack) -> np.ndarray:
    """float32 [n, k] of a Q2_K / IQ2_* / IQ1_* pack from the device layout (see foreign_gguf._to_pack_k2)."""
    from kyojin_core.weights import ggml_grids as G, ggml_grids_gen as GG
    n, k = p.n, p.k
    nsb, nu = k // 256, k // 32
    u16 = lambda a: np.ascontiguousarray(a).view("<u2")
    half = lambda w: (np.asarray(w) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)
    m = p.meta.reshape(n, nsb, K_META_WORDS[p.fmt])
    ub = lambda x: np.repeat(x, 8, 1).reshape(n, nu) if x.shape[1] == nsb else x           # per-block value -> per unit
    if p.fmt == "q2_k":
        qw = np.ascontiguousarray(p.qs).view("<u4").reshape(n, nu, 2, 1)
        codes = ((qw >> (2 * np.arange(16, dtype=np.uint32))) & 3).reshape(n, nu, 2, 16).astype(np.float32)
        sb = np.ascontiguousarray(m[..., :4]).view(np.uint8).reshape(n, nu, 2)
        d = np.repeat(half(m[..., 4])[..., None], 8, -1).reshape(n, nu, 1)
        dmin = np.repeat(half(m[..., 4] >> 16)[..., None], 8, -1).reshape(n, nu, 1)
        w = d[..., None] * (sb & 15).astype(np.float32)[..., None] * codes - dmin[..., None] * (sb >> 4).astype(np.float32)[..., None]
        return w.reshape(n, k).astype(np.float32)
    d = half(m[..., 0])
    dbu = np.repeat(d[..., None], 8, -1).reshape(n, nu)
    bit = np.arange(8, dtype=np.uint8)
    sign = lambda sg: np.where(((sg[..., None] >> bit) & 1) != 0, np.float32(-1.0), np.float32(1.0))
    ks = np.array(G.KSIGNS_IQ2XS, np.uint8)
    if p.fmt in ("iq2_xxs", "iq2_xs", "iq2_s"):
        grid = GG.iq2_grid({"iq2_xxs": "xxs", "iq2_xs": "xs", "iq2_s": "s"}[p.fmt]).astype(np.float32)
        if p.fmt == "iq2_xxs":
            hi = p.extra["hi"].reshape(n, nu)
            gi = p.qs.reshape(n, nu, 4).astype(np.int64)
            sg = ks[(hi[..., None] >> (7 * np.arange(4, dtype=np.uint32))) & 127]
            db = (dbu * (0.5 + (hi >> 28).astype(np.float32)) * 0.25)[..., None, None]
        else:
            if p.fmt == "iq2_xs":
                q16 = u16(p.qs).reshape(n, nu, 4)
                gi, sg = (q16 & 511).astype(np.int64), ks[q16 >> 9]
                scb = np.ascontiguousarray(m[..., 1:3]).view(np.uint8).reshape(n, nu)
            else:
                qh = np.ascontiguousarray(m[..., 1:3]).view(np.uint8).reshape(n, nu).astype(np.int64)
                gi = p.qs.reshape(n, nu, 4).astype(np.int64) | ((qh[..., None] << (8 - 2 * np.arange(4))) & 0x300)
                sg = np.ascontiguousarray(p.extra["hi"].reshape(n, nu)).view(np.uint8).reshape(n, nu, 4)
                scb = np.ascontiguousarray(m[..., 3:5]).view(np.uint8).reshape(n, nu)
            sl = np.stack([scb & 15, scb >> 4], -1).astype(np.float32)
            db = np.repeat((dbu[..., None] * (0.5 + sl) * 0.25), 2, 2)[..., None]            # [n, nu, 4, 1]: l // 2
        return (db * grid[gi] * sign(sg)).reshape(n, k).astype(np.float32)
    grid = GG.iq1_grid().astype(np.float32)
    if p.fmt == "iq1_s":
        qh = u16(m[..., 1:5]).reshape(n, nu).astype(np.int64)
        gi = p.qs.reshape(n, nu, 4).astype(np.int64) | (((qh[..., None] >> (3 * np.arange(4))) & 7) << 8)
        dl = (dbu * (2 * ((qh >> 12) & 7) + 1).astype(np.float32))[..., None, None]
        delta = np.where((qh & 0x8000) != 0, np.float32(-0.125), np.float32(0.125))[..., None, None]
        return (dl * (grid[gi] + delta)).reshape(n, k).astype(np.float32)
    sc = u16(m[..., 1:3]).astype(np.uint32)                                                   # [n, nsb, 4]
    ib = np.arange(8)
    scb = sc[..., ib // 2]
    lsh = (6 * (ib % 2)).astype(np.uint32)
    dl = np.stack([(scb >> lsh) & 7, (scb >> (lsh + 3)) & 7], -1)
    dl = np.repeat(dbu.reshape(n, nsb, 8)[..., None] * (2 * dl + 1).astype(np.float32), 2, -1).reshape(n, nu, 4, 1)
    qhb = np.ascontiguousarray(m[..., 3:7]).view(np.uint8).reshape(n, nu, 2).astype(np.int64)
    h0, h1 = qhb[..., 0], qhb[..., 1]
    gi = p.qs.reshape(n, nu, 4).astype(np.int64) | np.stack([(h0 << 8) & 0x700, (h0 << 4) & 0x700, (h1 << 8) & 0x700, (h1 << 4) & 0x700], -1)
    neg = np.stack([h0 & 0x08, h0 & 0x80, h1 & 0x08, h1 & 0x80], -1) != 0
    delta = np.where(neg, np.float32(-0.125), np.float32(0.125))[..., None]
    return (dl * (grid[gi] + delta)).reshape(n, k).astype(np.float32)
