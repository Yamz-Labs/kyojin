# SPDX-License-Identifier: MIT
"""Geometry and split choice of the packed-KV kernels (TurboQuant Metal / Triton / native, qdec CUDA / HIP, paged Triton): pure functions of the
call shape and of a device table (compute units, ROCm or CUDA). No array library; a knob is read through the reader the caller passes."""
from __future__ import annotations

import math

from kyojin_core.kv.tq_format import supported, tiers


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def key_chunk(keys: int, splits: int, block: int) -> int:
    """keys per split when `keys` are cut in `splits` parts of whole `block`-key tiles"""
    return cdiv(cdiv(keys, splits), block) * block


def pow2_ceil(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


def largest_divisor(n: int, top: int) -> int:
    return max(c for c in range(1, min(n, top) + 1) if n % c == 0)


# ------------------------------------------------------------------ TurboQuant, fused flash-decode over pool splits
def key_splits(keys: int, groups: int, cores: int, *, forced: int, per_core: float, min_keys: int) -> int:
    """Key splits of the decode kernel: about `per_core` threadgroups per GPU core over `groups` = B * Hk * query-head chunks, at least `min_keys`
    keys each, a power of two (few kernel variants). Air M5 (10 cores): Hk 4 -> 32 splits from 16K keys on, 8 at 4K; a bigger chip splits further."""
    if forced > 0:
        return forced
    want = min(per_core * cores / groups, keys / min_keys)
    return max(4, 1 << max(int(want), 1).bit_length() - 1) if want >= 1 else 4


def one_pass_rows(repv: int, d: int, kb: int, vb: int) -> int:
    """Rows per threadgroup of the one-pass verify kernel: the largest divisor of repv whose q rows (fp16) + 256-key score block + tables fit the
    32 KiB of threadgroup memory."""
    def lds(r):
        return r * d * 2 + 4096 * ((r + 3) // 4) + 1024 + 4 * ((1 << kb) + (1 << vb)) + 12 * r + 256
    return largest_divisor(repv, max(r for r in range(1, 33) if lds(r) <= 32768))


def query_chunk(rep: int, d: int) -> int:
    """Query heads of a kv group per threadgroup: the largest divisor of rep that fits the registers (8 spills at head_dim 256, measured on verify chunks)."""
    return largest_divisor(rep, 8 if d <= 128 else 4)


def matrix_verify_shape(d: int, repv: int) -> bool:
    """shapes the NAX verify-rows kernel takes: head dim a multiple of 64 up to 256 (16 rows of fp32 rotation scratch fit), up to 64 rows"""
    return not (d % 64 or d > 256 or repv > 64)


def direct_shape(d: int, repv: int, kb: int, vb: int) -> bool:
    """shapes the register decode takes: a lane reads whole 32-dim code groups (head dim 128 or 256), one row group of the matrix units, and the pair tables
    + the rotation / merge rows fit the 32 KiB of threadgroup memory"""
    tables = sum(4 * (256 << 2 * (b - 4)) for b in {kb, vb})
    return d % 128 == 0 and d <= 256 and repv <= 16 and min(kb, vb) >= 4 and tables + 4 * d * max(repv, 8) + 256 <= 32768


def matrix_verify_groups(d: int, repv: int, pad: int) -> tuple[int, int, int]:
    """(WM, WN, threadgroup-memory bytes) of the NAX verify pass: WN = head-dim groups, 2 (scores summed through threadgroup memory) when it fits"""
    wm = cdiv(repv, 16)
    lds = lambda w: 4 * max(16 * d, 16 * (d + pad) + (wm * w * 2 * 8 * 32 if w > 1 else 0)) + 1024
    wn = 2 if lds(2) <= 32768 else 1
    return wm, wn, lds(wn)


def v_dims_per_lane(rows: int, d: int) -> int:
    """V dims per lane of the one-pass kernel (the accumulator budget; D / ga lanes per V row must be <= 256)"""
    return max(4 if rows <= 12 else 2, d // 128)


# ------------------------------------------------------------------ TurboQuant, native kernels: device-length pass over a circular store
def tq_kernel_widths(D: int, kbits: int, vbits: int, mixed: bool, low: int) -> bool:
    """the code widths of the fused kernels: from `low` bits up, K and V of one width unless the build has the mixed ones"""
    return supported(D, kbits) and supported(D, vbits) and min(kbits, vbits) >= low and (mixed or kbits == vbits)


def fp16_slices(cap: int, T: int, sink_n: int, window: int, ch: int) -> int:
    """slices of `ch` keys of the fp16 pass at full length (sink rows, then the window of T query rows)"""
    return max(1, cdiv(min(int(sink_n), cap) + ((window + T - 1) if window > 0 else 0), ch))


def ext_splits(cap: int, programs: int, units: int, bps: int = 2) -> int:
    """pool splits for a pool of `cap` rows and `programs` (batch x kv head x row block) blocks per split: about `bps` resident blocks per SM at
    full length, >= 128 keys per split; fixed per capacity (a regrown pool changes the graph key)"""
    return max(1, min(bps * units // max(1, programs), max(1, cap // 128), 512))


# ------------------------------------------------------------------ qdec: the split kernels on the packed words (cu/qdec.cu, qdec.hip)
TQ_QDEC_MAX_NTHD = 384      # TurboQuant: largest row tiles x head dim qdec.cu takes without spilling


class QdecUnsupported(RuntimeError):
    pass


def qdec_geometry(cfg):
    """Shared-memory sizing, mirrors the macros of qdec.cu / qdec_rows.cu"""
    hd, kb, vb = cfg["hd"], cfg["kb"], cfg["vb"]
    g = hd // 32
    group = cfg["nqh"] // cfg["nkv"]
    rows = cfg["qlen"] * group
    rows_kernel = cfg.get("rows_kernel")
    if not rows_kernel and cfg.get("tqhm"):
        rows = min(rows, cfg["rb"])                  # TurboQuant head-major pool: row blocks of rb rows on grid x
    nt = (rows + 7) // 8
    width = g // cfg["nw"] if rows_kernel else g      # 32-dim groups of one warp (many-row kernel) or of the CTA
    kchw, vchw = width * kb, width * vb
    kstr = kchw + (0 if kchw % 8 == 4 else 4)
    vstr = vchw + (0 if vchw % 8 == 4 else 4)
    sc_b = (16 * g * 2 + 15) // 16 * 16
    stage_b = 16 * kstr * 4 + 16 * vstr * 4 + 2 * sc_b
    if rows_kernel:
        sx = cfg["nw"] * nt * 32 * 16 + nt * 32 * 16
        return dict(nt=nt, rows=rows, stage_b=stage_b, shared=sx + max(cfg["nw"] * cfg["st"] * stage_b, 4096))
    ring = cfg["nw"] * cfg["st"] * stage_b
    qs = (nt * 8 * (hd + 8) * 2 + 15) // 16 * 16 + (nt * 8 * hd * 2 + 15) // 16 * 16     # rotated q rows + the raw rows staged by cp.async
    merge = (cfg["nw"] * nt * 8 * hd + 2 * cfg["nw"] * nt * 8) * 4
    return dict(nt=nt, rows=rows, stage_b=stage_b, shared=qs + max(ring, merge, 4096))


def qdec_supported(cfg, knob) -> bool:
    hd = cfg["hd"]
    if hd % 64 != 0 or hd > 256 or not (2 <= cfg["kb"] <= 8) or not (2 <= cfg["vb"] <= 8):
        return False
    if hd % 128 != 0 and not cfg.get("tq") and not knob("EXL3_QDEC_HD64"):
        return False                       # hd 64 (lfm25: 32 q / 8 kv heads) faults in qdec.cu / qdec_rows.cu with a CUDA misaligned address (KV 4,4): the Triton split kernel runs it
    if cfg["nqh"] % cfg["nkv"] != 0 or cfg["page"] % 16 != 0:
        return False
    geo = qdec_geometry(cfg)
    if cfg.get("rows_kernel"):
        # one warp per 32-dim group; O accumulator regs per thread: 2 * nt * 4
        return (hd // 32) % cfg["nw"] == 0 and geo["nt"] <= 8
    return not (geo["rows"] > 32 or geo["nt"] * hd > 512)      # O accumulator regs: hd/16 * nt * 4 per thread


def qdec_rows_nw(hd: int, knob) -> int:
    """warps per CTA of the many-row kernel (each takes hd/32/nw 32-dim groups)"""
    return int(knob("EXL3_QDEC_RNW") or 0) or (4 if (hd // 32) % 4 == 0 else 2)


def qdec_defines(cfg, **extra) -> list:
    """-D options of a split kernel from its cfg: the call shape both sources read, then the source's own macros"""
    defs = dict(HD=cfg["hd"], KB=cfg["kb"], VB=cfg["vb"], NKV=cfg["nkv"], NQH=cfg["nqh"], QLEN=cfg["qlen"], PAGE=cfg["page"], NW=cfg["nw"],
                CAUSAL=int(cfg["causal"]), SCALE=repr(float(cfg["scale"])) + "f", KEY_LO=cfg.get("key_lo", 0), TQ=int(cfg.get("tq", False)), **extra)
    return [f"-D{k}={v}" for k, v in defs.items()]


def qdec_static_smem(cfg) -> int:
    """static shared memory of qdec.cu: the TurboQuant pair tables (codebook entry pairs as 32-bit words, K and V), else the 32x32 fp32
    H32 matrix of the q prologue (the many-row kernel keeps it in its ring)"""
    if cfg.get("rows_kernel") and not cfg.get("tq"):
        return 0
    return 4 * ((1 << 2 * cfg["kb"]) + (1 << 2 * cfg["vb"])) if cfg.get("tq") else 2048


def qdec_nw_st(cfg, knob):
    """(warps per CTA, ring depth), measured on a 3090 at 128K context (K/V bits 4/4, 6/6, 8/8): 8 x 2 for hd128 with
    narrow codes, 4 x 2 otherwise; shrinks until the shared memory fits the opt-in limit"""
    c = dict(cfg)
    if cfg.get("rows_kernel"):
        nw = qdec_rows_nw(cfg["hd"], knob)
        tries = [(nw, st) for st in ((int(knob("EXL3_QDEC_RST")),) if knob("EXL3_QDEC_RST") else (3, 2, 1))]
    else:
        narrow = cfg["hd"] == 128 and cfg["kb"] + cfg["vb"] <= 8
        tries = ((8, 2), (4, 2), (4, 1), (2, 2), (2, 1)) if narrow else ((4, 2), (4, 1), (2, 2), (2, 1))
    for nw, st in tries:
        c.update(nw=nw, st=st)
        if qdec_geometry(c)["shared"] <= 99 * 1024 - qdec_static_smem(cfg):
            return nw, st
    raise QdecUnsupported("no ring configuration fits")


def qdec_cfg(q_len, n_q_heads, n_kv_heads, head_dim, k_bits, v_bits, page_size, causal, sm_scale, block_rows, key_lo, tq, *, rows_mode, knob):
    """qdec.cu / qdec_rows.cu config of a call, or None when the Triton kernels must run it"""
    if k_bits == 0 or v_bits == 0:
        return None
    cfg = dict(hd=head_dim, kb=k_bits, vb=v_bits, nkv=n_kv_heads, nqh=n_q_heads, qlen=q_len, page=page_size,
               nw=4, st=2, causal=bool(causal), scale=float(sm_scale), block_rows=block_rows)
    if key_lo:
        cfg["key_lo"] = int(key_lo)
    if tq:
        # TurboQuant: the per-head scale is fetched as a 4-byte word, so the kv head count is even
        if n_kv_heads % 2 or head_dim % 64 != 0:
            return None
        cfg["tq"] = True
    old_ok = qdec_supported(cfg, knob) and qdec_geometry(cfg)["nt"] * 8 <= block_rows
    # qdec.cu keeps the whole O (hd x rows fp32) in registers: a TurboQuant cfg spills past ~384 accumulator columns (ptxas sm_86: hd128
    # nt4, hd256 nt2). The many-row kernel splits the head dim across the warps and serves everything above, and also the plain 2-row
    # hd256 steps (qdec.cu needs 74 KB there: one CTA per SM)
    if tq:
        old_ok = old_ok and qdec_geometry(cfg)["nt"] * head_dim <= TQ_QDEC_MAX_NTHD
        rows_kernel = rows_mode == "2" or not old_ok
    else:
        rows_kernel = rows_mode == "2" or (rows_mode == "1" and (not old_ok or (head_dim >= 256 and q_len == 2)))
    if rows_kernel:
        rc = dict(cfg, rows_kernel=True, nw=qdec_rows_nw(head_dim, knob), block_rows=max(16, pow2_ceil(qdec_geometry(cfg)["rows"])))
        if qdec_supported(rc, knob):
            cfg, old_ok = rc, True
    if not old_ok:
        return None
    try:
        cfg["nw"], cfg["st"] = qdec_nw_st(cfg, knob)
    except QdecUnsupported:
        return None
    return cfg


def qdec_tq_cfg(D, Hq, Hk, T, kbits, vbits, scale, sink_n, window, knob):
    """the tensor-core pool pass over the kv/tq_static head-major pool (TQHM), or None: row blocks of the largest tile the kernel keeps in
    registers (rows x D <= TQ_QDEC_MAX_NTHD, <= 32 rows)"""
    if D % 64 or (D // 32 * kbits) % 4 or (D // 32 * vbits) % 4:     # 16-byte row chunks
        return None
    rt = (Hq // Hk) * T
    nt = max(1, min(4, TQ_QDEC_MAX_NTHD // D, cdiv(rt, 8)))
    cfg = dict(hd=D, kb=kbits, vb=vbits, nkv=Hk, nqh=Hq, qlen=T, page=16, nw=4, st=2, causal=False, scale=float(scale), block_rows=8 * nt,
               tq=True, tqhm=True, sinkn=int(sink_n), win=int(window), rb=min(rt, 8 * nt))
    if not qdec_supported(cfg, knob):
        return None
    try:
        cfg["nw"], cfg["st"] = qdec_nw_st(cfg, knob)
    except QdecUnsupported:
        return None
    return cfg


def wmma_pick_dw(hd, nt, nw, knob):
    """waves per stream splitting the head dim: the smallest count that keeps the O accumulators (NT * HD/16 * 8 / DW floats) in budget.
    Shapes past that budget (4 and 5 q tiles at hd 256) still take DW=4, with the accumulators spilling, when they fit the second budget:
    the alternative there is the Triton fallback, measured 6.6x / 4.8x slower per call at 131K (same rows, same cache bytes)."""
    fits = lambda dw: nw % dw == 0 and hd // 16 // dw >= 4
    if knob("EXL3_QDEC_HIP_DW"):
        dw = int(knob("EXL3_QDEC_HIP_DW"))
        return dw if dw in (1, 2, 4) and fits(dw) else None
    budget = lambda dw, name, default: nt * (hd // 16) * 8 // dw <= int(knob(name) or default)
    for dw in (1, 2, 4):
        if fits(dw) and budget(dw, "EXL3_QDEC_HIP_MAXO", 96):
            return dw
    return 4 if fits(4) and budget(4, "EXL3_QDEC_HIP_MAXO2", 160) else None


def wmma_geometry(hd, nqh, nkv, qlen, nw, dw, smm=0, sxmul=0):
    """(NT, RP, shared bytes): q tile + max(32x32 fp32 q-rotation matrix, S exchange, cross-stream merge buffer), mirrors qdec.hip"""
    rows = qlen * (nqh // nkv)
    nt = (rows + 15) // 16
    rp = nt * 16
    qs = (rp * (hd + 8) * 2 + 15) // 16 * 16
    nsw = nw // dw
    no = nt * (hd // 16 // dw) * 8
    merge = ((nsw - 1) * dw * no * 32 + 2 * (nsw - 1) * nt * 32) * 4
    sx = (sxmul or (1 if smm else 2)) * nw * nt * 8 * 32 * 4 if dw > 1 else 0
    return nt, rp, qs + max(4096, merge, sx)


def wmma_cfg(q_len, n_q_heads, n_kv_heads, head_dim, k_bits, v_bits, page_size, causal, sm_scale, has_sinks, key_lo, tq, bsz, *, knob):
    """qdec.hip config of a call, or None when the Triton kernels must run it. bsz only feeds the
    EXL3_QDEC_HIP_SMM default (auto: on for one sequence)"""
    if not (2 <= k_bits <= 8) or not (2 <= v_bits <= 8):
        return None
    if head_dim not in (128, 256) or n_q_heads % n_kv_heads != 0 or page_size % 16 != 0:
        return None
    nw = int(knob("EXL3_QDEC_HIP_NW") or 0) or 4
    nt = (q_len * (n_q_heads // n_kv_heads) + 15) // 16
    dw = wmma_pick_dw(head_dim, nt, nw, knob)
    if dw is None:
        return None
    smmk = knob("EXL3_QDEC_HIP_SMM") or "auto"
    smmv = (1 if bsz == 1 else 0) if smmk == "auto" else int(smmk)
    # measured (131K, 36/48 rows, 3 q tiles): single buffer -37 % with one sequence, +1 % with 2 or 4
    # sequences batched (fewer, longer splits hide the extra per-slab barrier); nt2 +1 %, nt1 flat
    smm = int(smmv != 0 and dw > 1 and nt >= 3)
    sxmul = 2 if smmv == 2 else 0                 # SMM=2: same kernel as SMM=1 but the old (double) allocation, a footprint probe
    if wmma_geometry(head_dim, n_q_heads, n_kv_heads, q_len, nw, dw, smm, sxmul)[2] > 64 * 1024:
        return None
    return dict(hd=head_dim, kb=k_bits, vb=v_bits, nkv=n_kv_heads, nqh=n_q_heads, qlen=q_len, page=page_size, nw=nw, dw=dw,
                causal=bool(causal), scale=float(sm_scale), sinks=bool(has_sinks), key_lo=int(key_lo), tq=bool(tq),
                vpf=bool(int(knob("EXL3_QDEC_HIP_VPF") or 1)), smm=smm, sxmul=sxmul)


def wmma_splits(cfg, units: int, programs: int, max_k_len: int, resident: int, knob) -> int:
    """kv splits per program of qdec.hip. Never more CTAs than one full residency wave (`resident` CTAs per unit): the surplus queue behind
    the resident ones and each CTA then walks fewer, shorter splits (measured at 4/5 q tiles: 60 CTAs = 1.5 waves -> 40 CTAs -21 % / -13 %;
    1-3 q tiles resolve to 25/15/15, so those shapes are untouched). tq keeps its own count: there the extra splits keep V loads in flight
    rather than trading waves, and an explicit EXL3_QDEC_HIP_SPL still wins over the cap."""
    if knob("EXL3_QDEC_HIP_SPL"):
        return int(knob("EXL3_QDEC_HIP_SPL"))
    one_tile = cfg.get("tq") and cfg["qlen"] * (cfg["nqh"] // cfg["nkv"]) <= 16          # tq, one q tile: 4 waves per SIMD (its V loads stay in flight)
    waves = int(knob("EXL3_QDEC_HIP_WAVES") or 0) or units * (16 if one_tile else 12)
    splits = max(1, min(cdiv(waves, programs * cfg["nw"]), cdiv(cdiv(max_k_len, 16), cfg["nw"]), 128))
    return splits if cfg.get("tq") else max(1, min(splits, resident * units // programs))


# ------------------------------------------------------------------ paged Triton kernels
def decode_row_layout(q_len: int, group_size: int, hd_pad: int, pad_stride: bool) -> tuple[int, int, int]:
    """(STRIDE, BLOCK_ROWS, row blocks per kv head) of the decode split / combine kernels.

    Dense (pad_stride False, the CUDA table): a kv head's q_len * group_size (query position, sibling q head) pairs packed into programs of 16..32
    rows, each of which reads the head's K/V tiles once (16 at head_dim 512: a 32 x 512 fp32 accumulator of a 4-warp program spills,
    x1.8-1.95 on a 9-row verify, RTX 3090). Padded (the ROCm table): query positions padded to a power of two, 16 / that many heads per program."""
    if pad_stride:
        stride = pow2_ceil(q_len)
        block_rows = stride * max(16 // stride, 1)
    else:
        stride = q_len
        block_rows = max(16, min(16 if hd_pad >= 512 else 32, pow2_ceil(q_len * group_size)))
    return stride, block_rows, cdiv(stride * group_size, block_rows)


def combine_subtiles(block_rows: int, hd_pad: int, whole_tile: bool) -> tuple[int, int]:
    """(ROWS_SUB, D_SUB) of the combine: the smallest sub-tile whose h32 rotation still forms a >= 16-row tl.dot
    (ROWS_SUB * D_SUB >= 512), D_SUB a multiple of 32; whole_tile keeps the whole tile (the ROCm table)."""
    if whole_tile:
        return block_rows, hd_pad
    d_sub = min(128, hd_pad)
    rows_sub = min(block_rows, max(1, 512 // d_sub))
    while rows_sub * d_sub < 512 and d_sub < hd_pad:
        d_sub *= 2
    if rows_sub * d_sub < 512:
        rows_sub, d_sub = block_rows, hd_pad
    return rows_sub, d_sub


def kv_bound(table_pages: int, page_size: int, q_len: int, max_kv_len) -> int:
    """upper bound on the kv length with no host sync (cache_seqlens stays on the device): the block table's span, or the caller's hint. A loose
    bound wastes split parallelism when the table is allocated much larger than the live sequence"""
    bound = table_pages * page_size + q_len
    return bound if max_kv_len is None else min(bound, max_kv_len + q_len)


def paged_decode_splits(units: int, programs: int, max_k_len: int, block_n: int, min_blocks: int) -> tuple[int, int]:
    """(splits, keys per split) of the Triton decode: at least `min_blocks` key blocks per split (1 = upstream, short contexts fill the units)"""
    n = max(1, min(2 * units // programs, cdiv(max_k_len, min_blocks * block_n), 128))
    return n, key_chunk(max_k_len, n, block_n)


def slab_splits(cap: int, max_k_len: int, slab: int = 16) -> tuple[int, int]:
    """(splits, keys per split) of a qdec.cu launch: at most `cap` splits of whole `slab`-token slabs"""
    n = max(1, min(cap, cdiv(max_k_len, slab), 128))
    return n, key_chunk(max_k_len, n, slab)


def native_splits(cfg, units: int, programs: int, max_k_len: int, resident, knob, wmma: bool) -> tuple[int, int]:
    """(splits, keys per split) of a tensor-core launch on `units` multiprocessors; resident() = blocks one of them holds. qdec.cu keeps one block's
    share per SM; the blocks of the many-row kernel are small, several fit: one full wave of them"""
    if wmma:
        n = wmma_splits(cfg, units, programs, max_k_len, resident(), knob)
        return n, key_chunk(max_k_len, n, 16)
    if knob("EXL3_QDEC_SPL"):
        return slab_splits(int(knob("EXL3_QDEC_SPL")), max_k_len)
    return slab_splits(max(1, units * (resident() if cfg.get("rows_kernel") else 1) // programs), max_k_len)


def stage_pages(n_pages: int, round_to: int) -> int:
    """pages allocated for a window of n_pages: up to a multiple of `round_to`, capped at the next power of two"""
    n = max(1, int(n_pages))
    return min(pow2_ceil(n), cdiv(n, round_to) * round_to)


def prefill_tiles(hd_pad: int, by_width: tuple, qc_bits) -> tuple[int, int, int, int]:
    """(block_m, block_n, warps, stages) of the paged prefill by head_dim, sized for ~100 KB of smem with two pipeline stages. by_width = the
    device's tiles for head_dim <= 128 / <= 256 / wider; qc_bits = k_bits + v_bits of an in-kernel dequant, None for the fp16 kernel"""
    cfg = by_width[0 if hd_pad <= 128 else 1 if hd_pad <= 256 else 2]
    if qc_bits is None:
        return cfg
    # compact plane tiles stage fewer smem bytes than fp16: wider kv tiles pay off. Wide bit widths at large head_dim overstep the
    # ~99 KB smem budget (measured boundary: head_dim >= 256 with k_bits + v_bits >= 13), so halve the kv tile there
    block_n = max(16, min(128, 16384 // hd_pad))
    if hd_pad >= 256 and qc_bits >= 13 and block_n > 16:
        block_n //= 2
    return cfg[0], block_n, cfg[2], cfg[3]


def prefill_splits(bound_kv: int, programs: int, units: int, block_m: int, hd_pad: int) -> int:
    """Split the kv range when the grid would quantize badly against the SM count (uniform full-length programs at 1 block/SM leave a mostly
    idle trailing wave): the split count with the fewest ceil-waves per unit of work, a small penalty per extra split. At large program counts
    the ceil noise can still pick a high count whose fp32 partial buffer is enormous (64k q_len x 32 heads: ~2 GB per split): bound the buffer"""
    if bound_kv < 8192 or not programs:
        return 1
    n = min((math.ceil(programs * c / units) / c + 0.03 * (c - 1), c) for c in (1, 2, 3, 4, 5, 6, 8))[1]
    return min(n, max(1, 128 * 1024 * 1024 // (programs * block_m * hd_pad * 4)))


def prefill_grid(q_blocks: int, rows: int, splits: int, row_slice: int, block_m: int) -> tuple[tuple, int]:
    """(launch grid, q blocks per slice or 0): an unsplit long chunk is cut in row slices of `row_slice` rows on the third grid axis"""
    n = max(1, row_slice // block_m) if splits == 1 and row_slice > 0 else 0
    if n and q_blocks > n:
        return (n, rows, cdiv(q_blocks, n)), n
    return (q_blocks, rows, splits), 0


def ck_per_group(past: int, head_dim: int, n_qh: int, n_kvh: int, gqa: int, min_past: int) -> bool:
    """CK prefill, one call per kv head group instead of one over every q head (gqa 1 / 0 forces it, -1 = from `min_past` cached tokens on)"""
    return (gqa > 0 or (gqa < 0 and past >= min_past)) and head_dim >= 256 and n_kvh > 1 and n_qh % n_kvh == 0


def tq_decode_plan(Hq: int, Hk: int, QT: int, D: int, L: int, sink: int, window: int, kbits: int, vbits: int, *, rows_min: int, matrix_ok: bool,
                   direct_min: int | None = None):
    """the fused decode / verify pass of QT query rows over L positions -> dict(repv, rc, rcv, keys, mode). repv = virtual query heads per
    kv head ((rep, row), row fastest); mode "direct" (codes decoded into the registers of the matrix units, one row from direct_min pool keys), "matrix"
    (the pool read once for all rows, through threadgroup memory), "chunks" (once per rcv rows instead of once per rc) or "plain" (below rows_min pool
    keys the barriers of the one-pass kernel do not pay)."""
    repv = Hq // Hk * QT
    rc = query_chunk(repv, D)
    rcv = one_pass_rows(repv, D, kbits, vbits) if QT > 1 else rc
    S, T0 = tiers(L, QT, sink, window)
    mode = "plain"
    # one row of 256 dims is level with "plain" (the accumulators of 16 matrix tiles fill the registers), several rows win
    if matrix_ok and direct_min is not None and direct_shape(D, repv, kbits, vbits) and T0 - S >= (rows_min if QT > 1 else direct_min) and (QT > 1 or D <= 128):    # size-ok: measured crossing
        mode = "direct"
    elif QT > 1 and T0 - S >= rows_min:
        mode = "matrix" if matrix_ok and matrix_verify_shape(D, repv) else "chunks" if rcv > rc else "plain"
    return dict(repv=repv, rc=rc, rcv=rcv, keys=max(T0 - S, 1), mode=mode)


# ------------------------------------------------------------------ call checks of the packed attention entries
def check_paged_call(kind: str, n_q_heads: int, n_kv_heads: int, head_dim: int, q_len: int = 0) -> None:
    """the shapes the paged kernels take; kind "decode" also bounds q_len to 16"""
    if n_q_heads % n_kv_heads == 0 and head_dim <= 512 and head_dim % 32 == 0 and not (kind == "decode" and q_len > 16):
        return
    tail = f" and q_len <= 16, got {n_q_heads}/{n_kv_heads} heads, head_dim {head_dim}, q_len {q_len}" if kind == "decode" \
        else f", got {n_q_heads}/{n_kv_heads} heads, head_dim {head_dim}"
    raise ValueError(f"paged {kind} needs n_q_heads % n_kv_heads == 0, head_dim <= 512 a multiple of 32{tail}")


def tq_shape_ok(q_shape, Hk: int, window: int, kbits: int, vbits: int, has_ring: bool) -> bool:
    """the TurboQuant decode / verify kernels take this call: 1..8 query rows, <= 64 rows per kv head; a windowed layer brings its ring"""
    _, Hq, T, D = q_shape
    return (supported(D, kbits) and supported(D, vbits) and 1 <= T <= 8 and Hq % Hk == 0 and (Hq // Hk) * T <= 64
            and (window > 0 or T == 1) and (window == 0 or has_ring))
