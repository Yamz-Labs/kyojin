#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Derived from turboderp-org/exllamav3 (MIT, Copyright (c) 2025 Turboderp); see THIRD_PARTY_LICENSES.
"""EXL3 conversion pipeline on MLX / Metal (port of exllamav3 convert_model.py, mul1 codebook). Architecture-generic: the calibration capture hooks the modules of the decoder layer
(kyojin_mlx.conv_capture), the per-architecture part is an adapter (kyojin_mlx.conv_arch: Qwen3.5 dense / MoE, ERNIE 5.5).

usage: python tools/conv_mlx.py SRC_DIR OUT_DIR --cal CAL.safetensors [--rows R] [--cols C] [--k-attn K] [--k-mlp K] [--head-bits 6]
                   [--strategy strategy.json] [--layers N] [--seed0 0]

Stages per decoder block (timed separately, see stage_times in the final log):
  capture   FP block forward over the calibration rows, H = sum x^T x for each linear input         (MLX, Metal)
  finalize  H/count + damping, sign flips + 128-Hadamards, Cholesky, block LDL (16)              (numpy CPU, float32)
  regular   output/input scales, Hadamards, global scale search (sampled tiles through the Viterbi)  (MLX + Metal Viterbi)
  ldlq      LDLQ over 16-row blocks, every block row = one Viterbi call over n/16 tiles             (MLX matmul + Metal Viterbi)
  pack      trellis bit packing                                                                      (numpy)
  advance   quantised block forward to produce the next block's calibration state                    (MLX, Metal)
The Viterbi (tail-biting trellis, 2^16 states, mul1 codebook) is conv_viterbi.py, bit-exact against the CUDA kernel.
Writes model.safetensors (+ config.json with quantization_config, tokenizer files) readable by kyojin_mlx.exl3_linear.load_exl3."""
from __future__ import annotations

import argparse, hashlib, json, math, os, shutil, sys, time
_PROC_T0 = time.perf_counter()
from collections import defaultdict

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kyojin_mlx import conv_viterbi as V
from kyojin_mlx import conv_shards as CS
from kyojin_core.ref.exl3_k import exl3_k_from_width
from kyojin_mlx.conv_capture import HookCapture, SpoolStore, save_spool

HAD = 128
CODEBOOK_SCALE = 1.24371088
MUL1 = 0x83DCD12D
SIGMA_REG = 0.025
BUF_K = 128
STAGE = defaultdict(float)
QUANT_PREFIXES = ("linear_attn.in_proj_qkv.", "linear_attn.in_proj_z.", "linear_attn.out_proj.", "self_attn.q_proj.", "self_attn.k_proj.", "self_attn.v_proj.", "self_attn.o_proj.", "mlp.gate_proj.", "mlp.up_proj.", "mlp.down_proj.",
                  "mlp.shared_expert.gate_proj.", "mlp.shared_expert.up_proj.", "mlp.shared_expert.down_proj.", "mlp.experts.")
NORM_SFX = ("input_layernorm.weight", "post_attention_layernorm.weight", "q_norm.weight", "k_norm.weight")


PEAK = defaultdict(float)


class T:
    """with T('stage'): ...  accumulates wall seconds and the MLX peak (GiB) per stage (callers mx.eval inside the block before leaving)."""
    def __init__(self, name): self.name = name
    def __enter__(self):
        mx.reset_peak_memory(); self.t0 = time.perf_counter()
    def __exit__(self, *a):
        STAGE[self.name] += time.perf_counter() - self.t0
        PEAK[self.name] = max(PEAK[self.name], mx.get_peak_memory() / 2**30)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mem_gb():
    return mx.get_peak_memory() / 2**30


def mem_log(tag):
    """Process RSS (ps, GiB) next to the MLX active / peak memory: what the guard and `top` see against what MLX allocated."""
    import subprocess
    rss = int(subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True).stdout.strip() or 0) / 2**20
    log(f"mem {tag}: rss {rss:.2f} GiB, mlx active {mx.get_active_memory() / 2**30:.2f} peak {mx.get_peak_memory() / 2**30:.2f} cache {mx.get_cache_memory() / 2**30:.2f}")


# ---------------------------------------------------------------------------------------------- memory guard + process restart
GUARD = None                                                                       # the Guard of this run (run_oneshot)
_ARGV = None                                                                       # argv of this run (set by main), used by restart_at()


def phys_gb():
    import subprocess
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()) / 2**30
    except Exception:
        return 0.0


def guard_limit_gb(a):
    """--mem-guard-gb: > 0 = that many GiB of MLX active memory, 0 = 0.85 x physical RAM (the night's OOM kills came at active ~213 of 256 GB), < 0 = off."""
    g = getattr(a, "mem_guard_gb", 0.0)
    return g if g != 0 else 0.85 * phys_gb()


def restart_at(a, li, why):
    """Replace this process by a fresh one that resumes at block `li` (--start li): states / shards are on disk, the new process starts at ~8 GB.
    A process that was itself started for this very block and still trips the guard stops (exit 75) instead of looping."""
    if os.environ.get("CONV_RESTART_AT") == str(li):
        log(f"MEMGUARD: block {li} trips the guard again in a fresh process ({why}): stop, exit 75 (raise --mem-guard-gb, lower --expert-batch / --rows, or add RAM)")
        sys.exit(75)
    if not (a.fp_prefix or a.cache):
        log(f"MEMGUARD: {why}: no --fp-prefix, so no in-place restart; exit 75, relaunch with --resume (finished blocks are kept)")
        sys.exit(75)
    argv, out, i = list(_ARGV if _ARGV is not None else sys.argv[1:]), [], 0
    while i < len(argv):
        if argv[i] == "--start":
            i += 2; continue
        if argv[i].startswith("--start="):
            i += 1; continue
        out.append(argv[i]); i += 1
    out += ["--start", str(li)]
    log(f"RESTART at block {li}: {why}")
    sys.stdout.flush(); sys.stderr.flush()
    os.environ["CONV_RESTART_AT"] = str(li)
    os.execv(sys.executable, [sys.executable, os.path.abspath(sys.argv[0])] + out)


class Guard:
    """Memory guard + periodic restart of one run. check(li) at block boundaries, tick(li) between units (cheap)."""
    def __init__(self, a, first):
        self.a, self.first = a, first
        self.limit = guard_limit_gb(a)
        self.delta = 0.0                                                             # largest (peak - active at block start) seen in this process, GiB
        self.start_active = 0.0
        self.t_tick = 0.0
        self.cur = first

    def block_start(self, li):
        self.cur = li
        self.start_active = mx.get_active_memory() / 2**30
        mx.reset_peak_memory()

    def block_end(self, li):
        self.delta = max(self.delta, mx.get_peak_memory() / 2**30 - self.start_active)

    def at_boundary(self, li, end):
        """Called after block li is finished and saved (resume point li + 1). Restart every --restart-every blocks of this process, or when the next block is predicted to exceed the limit."""
        a = self.a
        if li + 1 >= end:
            return
        n = li + 1 - self.first
        if a.restart_every and n >= a.restart_every:
            mx.clear_cache(); restart_at(a, li + 1, f"--restart-every {a.restart_every}: {n} blocks done in this process, active {mx.get_active_memory() / 2**30:.1f} GiB")
        act = mx.get_active_memory() / 2**30
        if self.limit > 0 and act + self.delta > self.limit and n >= 1:
            restart_at(a, li + 1, f"memory guard: active {act:.1f} + block delta {self.delta:.1f} GiB > limit {self.limit:.0f} GiB")

    def tick(self, li=None):
        """Inside a block (capture / unit loops): active memory above the limit -> drop this block's work and restart at it (the shards before it are safe)."""
        if self.limit <= 0:
            return
        t = time.time()
        if t - self.t_tick < 2.0:
            return
        self.t_tick = t
        act = mx.get_active_memory() / 2**30
        li = self.cur if li is None else li
        if act > self.limit:
            restart_at(self.a, li, f"memory guard in block {li}: active {act:.1f} GiB > limit {self.limit:.0f} GiB")


# ---------------------------------------------------------------------------------------------- Hadamard / tile layout
def _sylvester(n):
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


HADM = mx.array(_sylvester(HAD) / math.sqrt(HAD))


def had_l(x):          # blockwise over rows: each 128-row block <- Had @ block
    k, n = x.shape
    return mx.matmul(HADM, x.reshape(k // HAD, HAD, n)).reshape(k, n)


def had_r(x):          # blockwise over columns: each 128-col block <- block @ Had
    k, n = x.shape
    return mx.matmul(x.reshape(k, n // HAD, HAD), HADM).reshape(k, n)


def _tc_perm():
    p = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2; r1 = r0 + 1; r2 = r0 + 8; r3 = r0 + 9; c0 = t // 4; c1 = c0 + 8
        p[t * 8 + 0] = r0 * 16 + c0; p[t * 8 + 1] = r1 * 16 + c0; p[t * 8 + 2] = r2 * 16 + c0; p[t * 8 + 3] = r3 * 16 + c0
        p[t * 8 + 4] = r0 * 16 + c1; p[t * 8 + 5] = r1 * 16 + c1; p[t * 8 + 6] = r2 * 16 + c1; p[t * 8 + 7] = r3 * 16 + c1
    return np.array(p, np.int32)


PERM_NP = _tc_perm()
PERM = mx.array(PERM_NP)
PERM_I = mx.array(np.argsort(PERM_NP).astype(np.int32))


# ---------------------------------------------------------------------------------------------- packing
def pack_trellis(enc: np.ndarray, K: int, chunk: int = 512) -> np.ndarray:
    """uint16 [tk, tn, 256] (16-bit trellis states, tensor-core order) -> int16 [tk, tn, 16K]; same bytes as ext.pack_trellis."""
    tk, tn, _ = enc.shape
    if tn > chunk:                                       # the bit expansion below is K x 4 bytes per weight: 12 GiB for a 2048 x 248320 head at K6; tiles are independent
        return np.concatenate([pack_trellis(enc[:, c:c + chunk], K, chunk) for c in range(0, tn, chunk)], axis=1)
    v = (enc.reshape(-1, 256).astype(np.uint32)) & ((1 << K) - 1)
    bits = ((v[:, :, None] >> np.arange(K - 1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8).reshape(-1, 256 * K)
    by = np.packbits(bits, axis=1).reshape(-1, 8 * K, 4).astype(np.uint32)
    words = (by[..., 0] << 24) | (by[..., 1] << 16) | (by[..., 2] << 8) | by[..., 3]
    return np.ascontiguousarray(words.astype("<u4")).view("<i2").reshape(tk, tn, 16 * K)


# ---------------------------------------------------------------------------------------------- Hessian
def finalize_H(H_sum: mx.array, count: int, seed: int, label: str = ""):
    """Returns dict(su [k], L mx [k,k], H mx (transformed, damped), diag [k]). `label` names the Hessian in the message of a non-finite input (F6)."""
    with T("finalize"):
        k = H_sum.shape[0]
        H = np.array(H_sum, copy=True) / np.float32(count)
        assert np.isfinite(H).all(), (f"non-finite Hessian ({label or 'unnamed'}): the calibration state overflowed (fp16 residual stream?); rerun this model with --dtype float32 or bfloat16")
        diag_mean = float(np.mean(np.diag(H)))
        assert math.isfinite(diag_mean) and diag_mean > 1e-20, "degenerate Hessian"
        H[np.diag_indices(k)] += np.float32(SIGMA_REG * diag_mean)
        diag = np.diag(H).copy()
        rng = np.random.default_rng(1000003 * seed + k)
        su = (np.sign(rng.standard_normal(k)) + 1e-5)
        su = np.sign(su).astype(np.float32)
        suc = mx.array(su)
        Hm = mx.array(H)
        Hm = had_r(Hm * suc[None, :])
        Hm = had_l(Hm * suc[:, None])
        mx.eval(Hm)
        Hn = np.array(Hm)
        # block LDL, b = 16
        tries = 0
        while True:
            try:
                Lc = np.linalg.cholesky(Hn)
                break
            except np.linalg.LinAlgError:
                tries += 1
                assert tries <= 10, "Cholesky failed after 10 damping retries"
                log(f" !! Cholesky failed, extra damping {tries}/10")
                Hn[np.diag_indices(k)] += np.float32(2.0 * SIGMA_REG * Hn.diagonal().mean())
        b, m = 16, k // 16
        L = Lc.reshape(m, b, m, b)
        DL = np.stack([L[i, :, i, :] for i in range(m)])                      # [m, b, b]
        DLi = np.linalg.inv(DL.astype(np.float64)).astype(np.float32)
        Lv = Lc.reshape(k, m, b)
        L2 = np.einsum("nmb,mbc->nmc", Lv, DLi).reshape(k, k)                # column block i <- col block i @ inv(DL_i)
        Lb = L2.reshape(m, b, m, b)
        for i in range(m):
            Lb[i, :, i, :] = 0.0                                              # identity blocks, then the scalar diagonal is zeroed
        L2 = np.ascontiguousarray(Lb.reshape(k, k))
        return {"su": su, "L": mx.array(L2), "H": mx.array(Hn), "diag": diag}


# ---------------------------------------------------------------------------------------------- regularize + global scale
def tile_batch_mse(tiles_s: mx.array, K, scales_list, n_per):
    """quantise tile sets scaled by each scale; returns list of mse."""
    out = []
    batch = mx.concatenate([tiles_s * s for s in scales_list]) if len(scales_list) > 1 else tiles_s * scales_list[0]
    qw, _ = V.quantize_tiles(batch, K)
    qw = qw.reshape(len(scales_list), n_per, 256)
    for i, s in enumerate(scales_list):
        out.append(mx.mean(mx.square(qw[i] / s - tiles_s)))
    return out


def sample_indices(tile_ms: np.ndarray, tk: int, tn: int, width=3):
    """flat tile indices (row-major over [tk, tn]) of the global-scale sample: wrapped diagonal + highest / lowest RMS tiles."""
    diag_len = max(tk, tn)
    ii = np.repeat(np.arange(diag_len), width)
    ww = np.tile(np.arange(width), diag_len)
    kk, nn_ = ii % tk, (ii + ww) % tn
    tile_ms = tile_ms.reshape(-1)
    num_x = min(max(8, (diag_len * width) // 16), (tile_ms.shape[0] + 1) // 2)
    hi = np.argsort(-tile_ms, kind="stable")[:num_x]
    lo = np.argsort(tile_ms, kind="stable")[:num_x]
    return np.concatenate([kk * tn + nn_, hi, lo])


def scale_search_tiles(tiles: mx.array, K: int):
    """tiles [S, 256] row-major sample (not yet permuted). Coarse grid on every 3rd tile, fine grid + parabola on all."""
    tiles = tiles[:, PERM]
    coarse = [0.1 + 0.2 * i for i in range(10)]
    subs = tiles[::3]
    mse1 = np.array(mx.stack(tile_batch_mse(subs, K, coarse, subs.shape[0])))
    center = coarse[int(mse1.argmin())]
    step = 0.075
    fine = [center + step * (i - 2) for i in range(5)]
    mse2 = [float(x) for x in tile_batch_mse(tiles, K, fine, tiles.shape[0])]
    best = min(range(5), key=lambda i: mse2[i])
    off = 0.0
    if 0 < best < 4:
        y0, y1, y2 = mse2[best - 1], mse2[best], mse2[best + 1]
        d = y0 - 2.0 * y1 + y2
        off = max(-0.5, min(0.5, 0.5 * (y0 - y2) / d)) if d > 0 else 0.0
    return max(fine[best] + off * step, 0.01), mse2[best]


def scale_search(weight_r: mx.array, K: int, width=3):
    k, n = weight_r.shape
    tk, tn = k // 16, n // 16
    w4 = weight_r.reshape(tk, 16, tn, 16).transpose(0, 2, 1, 3)               # [tk, tn, 16, 16]
    tile_ms = np.array(mx.mean(mx.square(w4), axis=(2, 3)))
    flat = sample_indices(tile_ms, tk, tn, width)
    return scale_search_tiles(w4.reshape(tk * tn, 256)[mx.array(flat.astype(np.int32))], K)


def regularize(w: mx.array, su_in: np.ndarray, sv_in: np.ndarray, K: int, rec: dict | None = None):
    """w [k, n] float32 -> (regularised weight, su [k] f32, sv [n] f32, g_scale). apply_out_scales = always."""
    k, n = w.shape
    out_ch = mx.sqrt(mx.mean(mx.square(w), axis=0, keepdims=True))            # [1, n]
    mean = float(mx.mean(out_ch))
    if mean > 1e-30:
        out_ch = out_ch / mean
    zero = mx.abs(out_ch) < 1e-30
    out_ch = mx.where(zero, 0.1, out_ch)
    sv = mx.array(sv_in)[None, :] * out_ch + 1e-10
    w = w / sv
    if rec is not None:
        rec["sv"] = np.array(sv).reshape(-1).astype(np.float32)               # divisor used above (before the zero-channel mask)
    sv = mx.where(zero, 0.0, sv)
    w = had_r(w)
    in_ch = mx.sqrt(mx.mean(mx.square(w), axis=1, keepdims=True))             # [k, 1]
    in_ch = mx.where(mx.abs(in_ch) < 1e-30, 0.1, in_ch)
    su = mx.array(su_in)[:, None] * in_ch / (-CODEBOOK_SCALE) + 1e-10
    w = w / su
    if rec is not None:
        rec["su"] = np.array(su).reshape(-1).astype(np.float32)
    w = had_l(w)
    mx.eval(w, su, sv)
    g, mse = scale_search(w, K)
    w = w * g
    su = su / g
    mx.eval(w, su)
    if rec is not None:
        rec["g"] = g
    return w, su, sv, g


# ---------------------------------------------------------------------------------------------- LDLQ
def ldlq(weight: mx.array, L: mx.array, K: int, label=""):
    """weight [k, n] (regularised, f32), L from finalize_H. Returns (weight_q [k, n], enc uint16 np [tk, tn, 256])."""
    k, n = weight.shape
    tk, tn = k // 16, n // 16
    assert k % 16 == 0 and n % 128 == 0 and k % BUF_K == 0
    prod_cache = mx.zeros((k, n), mx.float32)
    wq_parts = [None] * (k // BUF_K)
    enc_parts = [None] * (k // BUF_K)
    for bi_idx, j in enumerate(range(k, 0, -BUF_K)):
        i = j - BUF_K
        bw = weight[i:j]
        b_L = L[i:j]
        bprod = prod_cache[i:j]
        bwq_rows = [None] * (BUF_K // 16)
        benc_rows = [None] * (BUF_K // 16)
        for bj in range(BUF_K, 0, -16):
            bi = bj - 16
            if bj < BUF_K:
                err = bw[bj:] - mx.concatenate(bwq_rows[bj // 16:], axis=0)
                comp = bprod[bi:bj] + mx.matmul(b_L[bj:, i + bi:i + bj].T, err)
            else:
                comp = bprod[bi:bj]
            rows = bw[bi:bj] + comp
            tiles = rows.reshape(16, tn, 16).transpose(1, 0, 2).reshape(tn, 256)[:, PERM]
            qw, qi = V.quantize_tiles(tiles, K)
            qw = qw[:, PERM_I].reshape(tn, 16, 16).transpose(1, 0, 2).reshape(16, n)
            bwq_rows[bi // 16] = qw
            benc_rows[bi // 16] = qi
        bwq = mx.concatenate(bwq_rows, axis=0)
        wq_parts[bi_idx] = bwq
        enc_parts[bi_idx] = mx.stack(benc_rows, axis=0)                      # [BUF/16, tn, 256]
        prod_cache = prod_cache + mx.matmul(b_L.T, bw - bwq)
        mx.eval(prod_cache, bwq, enc_parts[bi_idx])
    # parts were produced from the last rows to the first
    weight_q = mx.concatenate(wq_parts[::-1], axis=0)
    enc = np.concatenate([np.array(p) for p in enc_parts[::-1]], axis=0)
    return weight_q, enc


def block_trace(a: mx.array, H: mx.array):
    return float(mx.sum(a * mx.matmul(H, a)))


def qg_prep(names, weights, hd, K_of, seed, srcp=None):
    """Host half of quantize_group: regularise every linear, concatenate the same-K ones. Returns the state `qg_finish` completes (the LDLQ input is st['cats'][K] with hd['L'])."""
    su0 = hd["su"]
    rng = np.random.default_rng(777 + seed)
    regs, metas, recs = [], [], []
    for nm, w in zip(names, weights):
        n = w.shape[0]
        sv_in = (np.sign(np.sign(rng.standard_normal(n)) + 1e-5)).astype(np.float32)
        with T("regular"):
            rec = {} if srcp is not None else None
            wr, su, sv, g = regularize(mx.array(w).T.astype(mx.float32), su0, sv_in, K_of[nm], rec)
        regs.append(wr); metas.append((su, sv, g)); recs.append(rec)
    by_k = defaultdict(list)
    for i, nm in enumerate(names):
        by_k[K_of[nm]].append(i)
    # LDLQ is column-independent given L, so same-H, same-K linears run as one concatenated matrix (identical result, bigger Viterbi batches)
    cats = {K: (mx.concatenate([regs[i] for i in idxs], axis=1) if len(idxs) > 1 else regs[idxs[0]]) for K, idxs in by_k.items()}
    return {"names": names, "regs": regs, "metas": metas, "by_k": dict(by_k), "cats": cats, "hd": hd,
            "src": ({"payloads": srcp, "recs": recs, "ws": list(weights)} if srcp is not None else None)}


def ldlq_packed(cat, L, K):
    wq_cat, enc_cat = ldlq(cat, L, K)
    t0 = time.perf_counter()
    tr_ = pack_trellis(enc_cat, K)
    STAGE["ldlq.pack"] += time.perf_counter() - t0                              # inside the "ldlq" stage (the caller's T); convert.py reports it as pack
    return wq_cat, tr_


def qg_finish(st, solved):
    """solved: {K: (wq_cat mx f32 [k, n_cat], trellis_cat int16 [tk, tn_cat, 16K])}. Returns name -> tensors + dequantised W [n, k] f16."""
    names, regs, metas, hd = st["names"], st["regs"], st["metas"], st["hd"]
    out = {}
    for K, idxs in st["by_k"].items():
        wq_cat, tr_cat = solved[K]
        col = 0
        for i in idxs:
            nm = names[i]
            n = regs[i].shape[1]
            wq = wq_cat[:, col:col + n]
            tr = np.ascontiguousarray(tr_cat[:, col // 16:(col + n) // 16])
            col += n
            su, sv, g = metas[i]
            with T("metrics"):
                err = regs[i] - wq
                proxy = block_trace(err, hd["H"]) / max(block_trace(regs[i], hd["H"]), 1e-8)
            wd = had_r(had_l(wq) * su) * sv                                   # dequantised W [k, n]
            mx.eval(wd)
            out[nm] = {"trellis": tr, "suh": np.array(su.reshape(-1).astype(mx.float16)),
                       "svh": np.array(sv.reshape(-1).astype(mx.float16)), "proxy": proxy, "g": g, "K": K,
                       "deq": wd.T.astype(mx.float16)}
    return out


def st_save(st, path):
    """Spill a qg_prep state to one npz (regularised weights, Hessian H, L, scales) so a deferred unit holds no GPU / RAM."""
    d = {"H": np.array(st["hd"]["H"]), "L": np.array(st["hd"]["L"]), "names": np.array(st["names"]), "ks": np.array(sorted(st["by_k"]))}
    for i, (r, (su, sv, g)) in enumerate(zip(st["regs"], st["metas"])):
        d[f"wr{i}"] = np.array(r); d[f"su{i}"] = np.array(su); d[f"sv{i}"] = np.array(sv); d[f"g{i}"] = np.array(float(g))
    for K, idxs in st["by_k"].items():
        d[f"idx{K}"] = np.array(idxs)
    np.savez(path, **d)


def st_load(path):
    z = np.load(path)
    names = [str(x) for x in z["names"]]
    regs = [mx.array(z[f"wr{i}"]) for i in range(len(names))]
    metas = [(mx.array(z[f"su{i}"]), mx.array(z[f"sv{i}"]), float(z[f"g{i}"])) for i in range(len(names))]
    by_k = {int(K): [int(i) for i in z[f"idx{int(K)}"]] for K in z["ks"]}
    cats = {K: (mx.concatenate([regs[i] for i in idxs], axis=1) if len(idxs) > 1 else regs[idxs[0]]) for K, idxs in by_k.items()}
    return {"names": names, "regs": regs, "metas": metas, "by_k": by_k, "cats": cats, "hd": {"H": mx.array(z["H"]), "L": mx.array(z["L"])}}


def quantize_group(names, weights, hd, K_of, seed):
    """names/weights [n_i, k] HF orientation (np or mx fp32); hd = finalize_H() result. Returns dict name -> tensors + dequantised W [n, k] f16."""
    st = qg_prep(names, weights, hd, K_of, seed)
    solved = {}
    for K, cat in st["cats"].items():
        with T("ldlq"):
            solved[K] = ldlq_packed(cat, hd["L"], K)
    return qg_finish(st, solved)


class BigQuant:
    """Same maths as regularize + ldlq + metrics for a tensor too large to hold several fp32 copies (lm_head, 248320 x 1024), in stages that can run in separate
    processes: prep (channel scales, regularised weight into an fp32 memmap, global-scale sample) -> search (global scale g) -> chunk(i) per column chunk (LDLQ)
    -> finish (pack). Columns are independent given L, so every pass walks column chunks.
    sample_width: tiles of the global-scale sample per diagonal position (3 = the exllamav3 rule; the head's sample is then ~50 K tiles = 40 % of the head's
    Viterbi time, one scalar does not need it).
    state_dir: when set, every stage result is written there (atomic renames) and read back by a later object (`BigQuant.done_*`), so a sliced run can stop between
    any two stages or chunks; without it nothing but the scratch memmap touches the disk."""

    def __init__(self, w_hf, hd, K, seed, scratch, chunk_cols=16384, sample_width=3, state_dir=None, shape=None):
        self.w_hf, self.hd, self.K, self.seed, self.scratch, self.sample_width, self.sd = w_hf, hd, K, seed, scratch, sample_width, state_dir
        self.n, self.k = shape or w_hf.shape                                  # w_hf may be None for the stages that read the scratch only (search, chunk, finish)
        self.tk, self.tn = self.k // 16, self.n // 16
        cuts = list(range(0, self.n, chunk_cols)) + [self.n]
        self.chunks = list(zip(cuts[:-1], cuts[1:]))
        self.su = self.sv_final = self.g = self.mse = None
        self.encs, self.nums = {}, {}
        if state_dir:
            os.makedirs(state_dir, exist_ok=True)

    # ---- stage bookkeeping on disk
    def _p(self, name):
        return f"{self.sd}/{name}"

    def _put(self, name, writer):
        tmp = self._p("tmp_" + name)
        writer(tmp)
        os.replace(tmp, self._p(name))

    def done_prep(self):
        return bool(self.sd) and all(os.path.exists(self._p(f)) for f in ("prep.safetensors", "sample.npy")) and os.path.exists(self.scratch)

    def done_search(self):
        return bool(self.sd) and os.path.exists(self._p("search.json"))

    def done_chunk(self, i):
        return bool(self.sd) and os.path.exists(self._p(f"chunk{i:05d}.json")) and os.path.exists(self._p(f"enc{i:05d}.npy"))

    def pending_chunks(self):
        return [i for i in range(len(self.chunks)) if not self.done_chunk(i)]

    def next_stage(self):
        """Next stage of a run with a state dir: 'prep' | 'search' | 'chunks' | 'pack'."""
        if not self.done_prep():
            return "prep"
        if not self.done_search():
            return "search"
        return "chunks" if self.pending_chunks() else "pack"

    def _load_prep(self):
        if self.su is None:
            d = mx.load(self._p("prep.safetensors"))
            self.su, self.sv_final = d["su"], d["sv_final"]

    # ---- stages
    def prep(self):
        w_hf, chunks, k, n, tk, tn = self.w_hf, self.chunks, self.k, self.n, self.tk, self.tn
        rng = np.random.default_rng(777 + self.seed)
        sv_in = np.sign(np.sign(rng.standard_normal(n)) + 1e-5).astype(np.float32)
        su0 = self.hd["su"]
        _t = time.perf_counter()
        with T("regular"):
            oc = []                                                           # A0: output channel scales
            for c0, c1 in chunks:
                w = w_hf[c0:c1].astype(mx.float32).T
                oc.append(mx.sqrt(mx.mean(mx.square(w), axis=0))); mx.eval(oc[-1])
            out_ch = mx.concatenate(oc)
            mean = float(mx.mean(out_ch))
            if mean > 1e-30:
                out_ch = out_ch / mean
            zero = mx.abs(out_ch) < 1e-30
            out_ch = mx.where(zero, 0.1, out_ch)
            sv_full = mx.array(sv_in) * out_ch + 1e-10
            sv_final = mx.where(zero, 0.0, sv_full)
            STAGE["regular.A0"] += time.perf_counter() - _t; _t = time.perf_counter()
            mem_log("head A0")
            # A1: input channel scales (rms over all columns of each row, after sv and the right Hadamard)
            sumsq = mx.zeros((k,), mx.float32)
            for c0, c1 in chunks:
                w = had_r(w_hf[c0:c1].astype(mx.float32).T / sv_full[c0:c1][None, :])
                sumsq = sumsq + mx.sum(mx.square(w), axis=1); mx.eval(sumsq)
            in_ch = mx.sqrt(sumsq / n)
            in_ch = mx.where(mx.abs(in_ch) < 1e-30, 0.1, in_ch)
            su = mx.array(su0) * in_ch / (-CODEBOOK_SCALE) + 1e-10
            STAGE["regular.A1"] += time.perf_counter() - _t; _t = time.perf_counter()
            # B: regularised weight to the memmap, per-tile mean squares for the sample
            mm = np.lib.format.open_memmap(self.scratch, mode="w+", dtype=np.float32, shape=(k, n))
            tile_ms = np.zeros((tk, tn), np.float32)
            for c0, c1 in chunks:
                w = had_l(had_r(w_hf[c0:c1].astype(mx.float32).T / sv_full[c0:c1][None, :]) / su[:, None])
                ms = mx.mean(mx.square(w.reshape(tk, 16, (c1 - c0) // 16, 16)), axis=(1, 3))
                mx.eval(w, ms)
                mm[:, c0:c1] = np.array(w); tile_ms[:, c0 // 16:c1 // 16] = np.array(ms)
            STAGE["regular.B"] += time.perf_counter() - _t; _t = time.perf_counter()
            mem_log("head B (fp32 memmap written)")
            flat = sample_indices(tile_ms, tk, tn, self.sample_width)
            kt_, nt_ = flat // tn, flat % tn
            self.samp = np.stack([mm[a_ * 16:(a_ + 1) * 16, b_ * 16:(b_ + 1) * 16].reshape(256) for a_, b_ in zip(kt_, nt_)])
            STAGE["regular.sample"] += time.perf_counter() - _t
        mm.flush()
        del mm
        self.su, self.sv_final = su, sv_final
        if self.sd:
            self._put("sample.npy", lambda t: np.save(t, self.samp, allow_pickle=False))
            self._put("prep.safetensors", lambda t: mx.save_safetensors(t, {"su": su, "sv_final": sv_final}))

    def search(self):
        _t = time.perf_counter()
        samp = np.load(self._p("sample.npy")) if self.sd else self.samp
        self.g, self.mse = scale_search_tiles(mx.array(samp), self.K)
        STAGE["regular.search"] += time.perf_counter() - _t
        if self.sd:
            self._put("search.json", lambda t: json.dump({"g": self.g, "mse": self.mse}, open(t, "w")))

    def chunk(self, i):
        """LDLQ of column chunk i (needs prep and search). Returns (enc, num, den)."""
        if self.g is None:
            self.g = json.load(open(self._p("search.json")))["g"]
        c0, c1 = self.chunks[i]
        mm = np.load(self.scratch, mmap_mode="r") if self.sd else self._mm
        wr = mx.array(np.ascontiguousarray(mm[:, c0:c1])) * self.g
        with T("ldlq"):
            wq, enc = ldlq(wr, self.hd["L"], self.K)
        with T("metrics"):
            num, den = block_trace(wr - wq, self.hd["H"]), block_trace(wr, self.hd["H"])
        del wr, wq, mm
        mx.clear_cache()
        mem_log(f"head chunk {c0}")
        if self.sd:
            self._put(f"enc{i:05d}.npy", lambda t: np.save(t, enc, allow_pickle=False))
            self._put(f"chunk{i:05d}.json", lambda t: json.dump({"num": num, "den": den}, open(t, "w")))
        else:
            self.encs[i] = enc
        self.nums[i] = (num, den)
        return enc, num, den

    def finish(self):
        self._load_prep() if self.sd else None
        if self.g is None:
            self.g = json.load(open(self._p("search.json")))["g"]
        encs, num, den = [], 0.0, 0.0
        for i in range(len(self.chunks)):
            if self.sd:
                m = json.load(open(self._p(f"chunk{i:05d}.json")))
                nn_, dd_ = m["num"], m["den"]
                encs.append(np.load(self._p(f"enc{i:05d}.npy")))
            else:
                nn_, dd_ = self.nums[i]
                encs.append(self.encs[i])
            num += nn_; den += dd_                                            # chunk order: the same float sum as the one-shot path
        if os.path.exists(self.scratch):
            os.remove(self.scratch)
        with T("pack"):
            tr = pack_trellis(np.concatenate(encs, axis=1), self.K)
        g, su, sv_final = self.g, self.su, self.sv_final
        return {"trellis": tr, "suh": np.array((su / g).reshape(-1).astype(mx.float16)),
                "svh": np.array(sv_final.reshape(-1).astype(mx.float16)), "proxy": num / max(den, 1e-8), "g": g, "K": self.K}


def quantize_big(w_hf, hd, K, seed, scratch, chunk_cols=16384, sample_width=3):
    """One-shot run of the BigQuant stages in this process (the scratch memmap is the only state on disk)."""
    bq = BigQuant(w_hf, hd, K, seed, scratch, chunk_cols, sample_width)
    bq.prep()
    bq._mm = np.load(scratch, mmap_mode="r")
    bq.search()
    mem_log("head C start")
    for i in range(len(bq.chunks)):
        bq.chunk(i)
    del bq._mm
    return bq.finish()


# ---------------------------------------------------------------------------------------------- calibration capture (hooks) and bit allocation
# The capture itself is kyojin_mlx.conv_capture.HookCapture (any layer the engine can build); the per-architecture part is kyojin_mlx.conv_arch.


def split_bits(bits, i):
    """Integer K of item i for a (possibly fractional) bit target of a tensor family: floor(bits), +1 on a Bresenham share (bits - floor) of the items."""
    lo = int(math.floor(bits + 1e-9))
    f = max(bits - lo, 0.0)
    return lo + (1 if math.floor((i + 1) * f + 1e-9) > math.floor(i * f + 1e-9) else 0)


def load_expert_bits(path):
    """Per-expert K file: json {"<layer>" or "*": {"<expert>": K, ...}} (K an integer 1..8; "*" = every layer, a layer entry overrides it). Written by
    tools/expert_bits_from_census.py. Experts not listed keep the family bits (--k-expert)."""
    raw = json.load(open(path))
    table = {}
    for lay, m in raw.items():
        assert lay == "*" or lay.isdigit(), f"expert-bits key {lay!r}: a layer index or '*'"
        table[lay] = {}
        for e, k in m.items():
            assert float(k) == int(k) and 1 <= int(k) <= 8, f"expert-bits layer {lay} expert {e}: K must be an integer 1..8, got {k!r}"
            table[lay][int(e)] = int(k)
    return table


def expert_bits_of(table, li):
    return {**table.get("*", {}), **table.get(str(li), {})}


def load_cold_experts(path):
    """json {"<layer>" or "*": [expert, ...]} (tools/conv/cold_experts.py, from the route mass): experts searched with --search-width-cold."""
    return {lay: {int(e) for e in es} for lay, es in json.load(open(path)).items()}


def search_width_of(a, li, e):
    """beam width (share of the trellis edges kept per step) for expert e of block li: --search-width-cold when e is in the cold list, else --search-width (1.0 = the dense search)."""
    cold = getattr(a, "cold_table", None) or {}
    if getattr(a, "search_width_cold", None) is not None and (e in cold.get("*", ()) or e in cold.get(str(li), ())):
        return a.search_width_cold
    return getattr(a, "search_width", 1.0)


class search_width:
    """context manager: the Viterbi beam width of the quantisations inside (1.0 = dense, byte-identical default)."""
    def __init__(self, w): self.w = w
    def __enter__(self):
        self.old = V.CFG.get("width", 1.0); V.CFG["width"] = self.w
    def __exit__(self, *x): V.CFG["width"] = self.old


def split_bits_weighted(bits, sizes, shift=0):
    """Integer K per item for a fractional bit target over items of different SIZE: floor(bits), +1 on items holding a `bits - floor` share of the parameters
    (error diffusion in parameters, so the real mean bits of the family is the target within half the largest item). `shift` rotates the starting item
    (the converter passes the layer index: the same tensor does not get the high K in every layer)."""
    n = len(sizes)
    lo = int(math.floor(bits + 1e-9))
    f = max(bits - lo, 0.0)
    ks = [lo] * n
    if f <= 1e-9 or n == 0:
        return ks
    acc = bumped = 0.0
    for t in range(n):
        i = (t + shift) % n
        acc += f * sizes[i]
        if acc - bumped >= sizes[i] / 2:
            ks[i] += 1
            bumped += sizes[i]
    return ks


def block_cache_key(li, cal_key, kk, a, adapter, moe):
    """Key of a cached block. A dense block keeps the v1 key (its conversion did not change). A MoE block is v2: the expert Hessian policy (own routed H topped up
    under --min-expert-tokens, was: all-token fallback), the rows threshold, the state dtype, the forced-sweep chunk and the adapter all enter the key."""
    if not moe:
        return hashlib.sha1(json.dumps([li, cal_key, kk, "v1"]).encode()).hexdigest()[:12]
    extra = {"min_rows": a.min_expert_tokens, "dtype": a.dtype, "force_chunk": a.force_chunk, "adapter": type(adapter).__name__}
    if getattr(a, "hessian_weight", "none") != "none": extra["hessian_weight"] = a.hessian_weight               # default: key unchanged
    return hashlib.sha1(json.dumps([li, cal_key, kk, extra, "v2"]).encode()).hexdigest()[:12]


def k_of(strategy, lp, li, nm, a, fam, kdef):
    """K of one dense linear: per-linear key (HF name), else per-cell key "L{block}.attn" / "L{block}.mlp" (what the bpw ladder writes), else `kdef` = the family bits
    (--k-attn; --k-shared, default --k-mlp) split over the family's linears by parameter count (`split_bits_weighted`, computed per block in main)."""
    return int(strategy.get(lp + nm, strategy.get(f"L{li}.{fam}", kdef)))




# ---------------------------------------------------------------------------------------------- units of quantisation work
# A block's quantisation is a list of independent UNITS: one dense Hessian group ("d", i), one expert ("e", group, expert), or a batch of experts that share
# one Hessian ("eb", group, first expert). A unit reads its Hessian and its weights, writes trellis / scales / the dequantised weight, and holds no state:
# the seeds depend on (layer, group, expert) only, so the same unit gives the same result whether it runs inside the one-shot loop or alone in a slice.
def family_bits(a, fam, moe):
    """Bits of a dense linear family. attn: --k-attn. mlp: the dense FFN of a dense block --k-mlp; in a MoE block (shared expert, latent glue) --k-shared when set (F9)."""
    if fam == "attn":
        return a.k_attn
    return a.k_shared if (moe and a.k_shared is not None) else a.k_mlp


def n_rows_of(store, a, owner, e):
    """Calibration rows behind expert e's Hessian of group `owner` (routed: its own rows; all: the all-token count, shared matrix or per-expert forced count) (F10)."""
    if a.expert_mode == "routed":
        return int(store.nr.get(owner, {}).get(e, 0))
    return int(store.ns[owner]) if store.is_shared(owner) else int(store.na.get(owner, {}).get(e, 0))


def unit_list(meta, store, a):
    us = [("d", i) for i in range(len(meta["dgroups"]))]
    for gi, (pp, owner, leaves, E) in enumerate(meta["egroups"]):
        if a.expert_mode == "all" and store.is_shared(owner):
            us += [("eb", gi, e0) for e0 in range(0, E, a.expert_batch)]
        else:
            us += [("e", gi, e) for e in range(min(E, a.debug_experts) if a.debug_experts else E)]
    return us


def unit_id(u):
    return "_".join(str(x) for x in u)


def new_result():
    return {"tensors": {}, "deq": {}, "rows": [], "drows": [], "counts": [], "topup": 0, "reused": 0}


UNIT_TENSORS = ("trellis", "suh", "svh")      # the tensors one quantised matrix writes (relative to its pack name); `.mul1` is added to every `.trellis` by finish_tensors. The unit descriptor of ReusePack.


def run_dense_unit(u, meta, store, w_of, li, lp, a, strategy):
    gk, members = meta["dgroups"][u[1]]
    pk, fam, kdef = meta["pk"], meta["fam"], meta["kdef"]
    hd = finalize_H(store.sinks[gk]["H"], store.sinks[gk]["n"], li, f"block {li} {gk}")
    names = [pk[p] for p in members]
    Kof = {pk[p]: k_of(strategy, lp, li, pk[p], a, fam[p], kdef[p]) for p in members}
    res = quantize_group(names, [w_of("d", p, None) for p in members], hd, Kof, li)
    out = new_result()
    for p in members:
        r = res[pk[p]]
        for t in UNIT_TENSORS:
            out["tensors"][f"{lp}{pk[p]}.{t}"] = r[t]
        out["deq"][("p", p)] = r["deq"]
        out["drows"].append({"layer": li, "name": pk[p], "K": r["K"], "proxy": r["proxy"], "g": r["g"]})
    return out


def run_expert_unit(u, meta, store, w_of, adapter, li, lp, a, strategy, defer=None):
    kind, gi = u[0], u[1]
    pp, owner, leaves, E = meta["egroups"][gi]
    fbits = expert_bits_of(getattr(a, "expert_bits_table", {}), li)
    Kexp = lambda e: fbits[e] if e in fbits else strategy.get(f"L{li}.exp", split_bits(a.k_expert, e + li))            # noqa: E731  the ladder's expert cell of this block, else the family bits
    pack = lambda e, lf: adapter.expert_pack_name(li, lf, e)                                                            # noqa: E731
    out = new_result()

    def store_one(e, lf, r):
        nm = pack(e, lf)
        for t in UNIT_TENSORS:
            out["tensors"][f"{lp}{nm}.{t}"] = r[t]
        out["deq"][("e", lf, e)] = r["deq"]
        out["rows"].append({"layer": li, "name": nm, "K": r["K"], "proxy": r["proxy"], "g": r["g"], "tokens": n_rows_of(store, a, owner, e)})
    if kind == "eb":                                                              # 'all' mode, one matrix for every expert: batched LDLQ
        hd = finalize_H(store.Hs[owner], store.ns[owner], li * 100003 + gi, f"block {li} {owner} (all tokens)")
        e0 = u[2]
        es = list(range(e0, min(E, e0 + a.expert_batch)))
        names = [pack(e, lf) for e in es for lf in leaves]
        rp = getattr(a, "_reuse", None)
        if rp is not None and defer is None:                                      # batched LDLQ seeds depend on the batch: byte-identical only when the WHOLE batch keeps its K
            Ks = {pack(e, lf): int(strategy.get(lp + pack(e, lf), Kexp(e))) for e in es for lf in leaves}
            got = rp.take(li, lp, names, Ks)
            if got is not None:
                out["tensors"].update(got[0]); out["rows"] += got[1]; out["reused"] += len(es)
                return out
        ws = [w_of("e", lf, e) for e in es for lf in leaves]
        with search_width(min(search_width_of(a, li, e) for e in es)):
            res = quantize_group(names, ws, hd, {pack(e, lf): int(strategy.get(lp + pack(e, lf), Kexp(e))) for e in es for lf in leaves}, li * 100003 + 7919 * gi + e0 + 1)
        for e in es:
            for lf in leaves:
                store_one(e, lf, res[pack(e, lf)])
        return out
    e = u[2]
    names = [pack(e, lf) for lf in leaves]
    rp = getattr(a, "_reuse", None)
    if rp is not None:                                                            # --reuse-experts-from (also in a split run: a reusable unit never leaves the Mac): same K as the old pack -> its finished tensors, no Hessian, no Viterbi
        got = rp.take(li, lp, names, {nm: int(strategy.get(lp + nm, Kexp(e))) for nm in names})
        if got is not None:
            n_own = n_rows_of(store, a, owner, e)
            out["counts"].append(n_own)
            out["topup"] += int(a.expert_mode == "routed" and n_own < a.min_expert_tokens)
            out["tensors"].update(got[0]); out["rows"] += got[1]; out["reused"] += 1
            store.release_expert(owner, e)
            return out
    H, n = store.expert_hessian(owner, e)
    n_own = n_rows_of(store, a, owner, e)
    out["counts"].append(n_own)
    out["topup"] += int(a.expert_mode == "routed" and n_own < a.min_expert_tokens)
    hd = finalize_H(H, n, li * 100003 + 2 * e + 7919 * gi, f"block {li} {owner} expert {e}")
    store.release_expert(owner, e)                                                # its Hessians are not needed again: the layer's expert Hessians shrink as the experts are done
    del H
    ws, Kmap, qseed = [w_of("e", lf, e) for lf in leaves], {nm: int(strategy.get(lp + nm, Kexp(e))) for nm in names}, li * 100003 + 50000 + e + 7919 * gi
    if defer is not None:                                                         # split run: the LDLQ of this unit goes to a worker; `defer` gets the prepared state + the completion callback
        def fin(st2, solved):
            res = qg_finish(st2, solved)
            for lf in leaves:
                store_one(e, lf, res[pack(e, lf)])
            return out
        srcf = getattr(w_of, "source", None)                                          # --split-srcup: storage form of the leaves (None -> f32 upload)
        srcp = [srcf("e", lf, e) for lf in leaves] if (srcf is not None and getattr(a, "split_srcup", False)) else None
        if srcp is not None and any(x is None for x in srcp):
            srcp = None
        defer(u, qg_prep(names, ws, hd, Kmap, qseed, srcp), fin)
        return None
    with search_width(search_width_of(a, li, e)):
        res = quantize_group(names, ws, hd, Kmap, qseed)
    for lf in leaves:
        store_one(e, lf, res[pack(e, lf)])
    return out


def run_unit(u, meta, store, w_of, adapter, li, lp, a, strategy):
    return run_dense_unit(u, meta, store, w_of, li, lp, a, strategy) if u[0] == "d" else run_expert_unit(u, meta, store, w_of, adapter, li, lp, a, strategy)


class Acc:
    """Collects unit results of one block: output tensors (numpy), the dequantised weights, report rows. Nothing else of a unit is kept."""
    def __init__(self):
        self.t, self.dq_p, self.dq_e = {}, {}, defaultdict(dict)
        self.rows, self.drows, self.counts, self.topup, self.reused = [], [], [], 0, 0

    def add(self, res):
        self.t.update(res["tensors"])
        for key, v in res["deq"].items():
            if key[0] == "p":
                self.dq_p[key[1]] = v
            else:
                self.dq_e[key[1]][key[2]] = v
        self.rows += res["rows"]; self.drows += res["drows"]; self.counts += res["counts"]; self.topup += res["topup"]; self.reused += res.get("reused", 0)

    def stacks(self):
        out = {}
        for lf in list(self.dq_e):                                                # one projection at a time: the per-expert list and its stack are never both whole for all of them
            d = self.dq_e[lf]
            out[lf] = mx.stack([d[e] for e in range(len(d))]); mx.eval(out[lf]); self.dq_e[lf] = None
        return out

    def stat(self):
        c = self.counts
        return {"min_count": min(c) if c else 0, "max_count": max(c) if c else 0, "topup": self.topup}


# ---------------------------------------------------------------------------------------------- run state, block context, steps
def run_state(layer, state, adapter, bs, cap=None):
    outs = []
    for s in range(0, state.shape[0], bs):
        h = state[s:s + bs]
        if cap is not None:
            cap.new_batch()
        outs.append(adapter.call(layer, h))
        mx.eval(outs[-1])
        if GUARD is not None:
            GUARD.tick()
    return mx.concatenate(outs, axis=0)


def check_finite(x, what):
    """F6: the calibration state must stay finite; a named failure instead of an inf Hessian found layers later."""
    assert bool(mx.all(mx.isfinite(x))), f"{what} has non-finite values (the residual stream overflowed in this dtype): rerun with --dtype float32 or bfloat16"


class Run:
    """Everything one invocation shares: arguments, adapter, source weights, calibration ids, the checkpoint directory."""
    def __init__(self, a):
        from kyojin_mlx.conv_arch import make_adapter
        self.a = a
        self.cfg = json.load(open(f"{a.src}/config.json"))
        self.adapter = make_adapter(self.cfg, a)
        index = json.load(open(f"{a.src}/model.safetensors.index.json"))["weight_map"] if os.path.exists(f"{a.src}/model.safetensors.index.json") else None
        self.files = sorted({f for f in (index.values() if index else [])}) or [f for f in os.listdir(a.src) if f.endswith(".safetensors")]
        self.W = self.load_src()
        mx.set_cache_limit(512 << 20)                                              # the allocator cache counts in the process footprint (a MoE block's stacks are GiB)
        ids = np.array(mx.load(a.cal)["input_ids"])
        if a.rows:
            ids = ids[:a.rows]
        if a.cols:
            ids = ids[:, :a.cols]
        self.ids = ids
        self.R, self.C = ids.shape
        self.nl = a.layers or self.adapter.num_layers
        self.strategy = json.load(open(a.strategy)) if a.strategy else {}
        a.expert_bits_table = load_expert_bits(a.expert_bits) if a.expert_bits else {}
        a.cold_table = load_cold_experts(a.cold_experts) if a.cold_experts else {}
        self.cal_key = hashlib.sha1(ids.tobytes()).hexdigest()[:10]
        self.ck = f"{a.out}/ckpt"
        self.work = f"{self.ck}/work"
        os.makedirs(self.ck, exist_ok=True)

    def load_src(self):                                                            # lazy; reloaded after every block: an array evaluated through W stays resident as long as W holds it
        return self.adapter.load_src(self.a.src, self.files, log)

    def reload(self):
        with T("load"):
            self.W = self.load_src()

    # ---- checkpoint files
    def shard(self, name):
        return f"{self.ck}/{name}.safetensors"

    def blk_shard(self, li):
        return self.shard(f"blk{li:05d}")

    def state_path(self, li):                                                      # calibration state AFTER block li (li = -1: the embedding)
        return f"{self.ck}/state_{li + 1:05d}.safetensors"

    def last(self):
        p = f"{self.ck}/last.json"
        return json.load(open(p)) if os.path.exists(p) else None

    def save_state(self, li, state):
        p = self.state_path(li)
        tmp = p[:-len(".safetensors")] + ".tmp.safetensors"
        with T("io"):
            mx.save_safetensors(tmp, {"state": state})
            os.replace(tmp, p)
        tmpj = f"{self.ck}/last.json.tmp"
        json.dump({"li": li, "state": os.path.basename(p), "stage": dict(STAGE)}, open(tmpj, "w"))
        os.replace(tmpj, f"{self.ck}/last.json")
        old = self.state_path(li - 1)
        if os.path.exists(old):
            os.remove(old)

    def load_state(self, li):
        return mx.load(self.state_path(li))["state"]


def finish_tensors(t):
    """Output conventions applied to every shard: the 16-row Qwen gates stay fp16, every `.trellis` gets its `.mul1` multiplier."""
    t = dict(t)
    for k_ in list(t):
        if k_.endswith(("in_proj_a.weight", "in_proj_b.weight")):
            t[k_] = (t[k_] if isinstance(t[k_], mx.array) else mx.array(t[k_])).astype(mx.float16)
    for k_ in [k_ for k_ in t if k_.endswith(".trellis")]:
        t[k_[:-len(".trellis")] + ".mul1"] = mx.array(np.array([MUL1], np.uint32).view(np.int32)[0], dtype=mx.int32)
    return t


class Block:
    """One decoder block opened for conversion: the layer built from the source with the capture hooks installed, the census, the bits per linear."""
    def __init__(self, run, li):
        a, adapter = run.a, run.adapter
        self.li, self.adapter, self.W = li, adapter, run.W
        self.snap, self.t_open = dict(STAGE), time.perf_counter()                   # per-block timing report (timing_blocks.jsonl): stage seconds since the block was opened
        with T("load"):
            self.layer, self.lp = adapter.build_layer(run.W, li)
        self.cap = HookCapture(self.layer, adapter.quant, mode=a.expert_mode, min_rows=a.min_expert_tokens, force_chunk=a.force_chunk)
        cap = self.cap
        self.paths = list(cap.dense)                                               # registration order
        assert self.paths, f"block {li}: the adapter accepted no linear (nothing would be quantised)"
        odd = [(p_, sh) for p_, sh, why in cap.skipped if why == "type"]
        assert not odd or a.allow_fp_linears, (f"block {li}: linear modules of an unexpected class stay FP (quantised / subclassed linear?): {odd[:4]}; "
                                               "pass --allow-fp-linears to keep them as stored")
        self.census = {"block": li, "quantised": len(self.paths), "experts": len(cap.leaf), "kept_fp": [[p_, list(sh), why] for p_, sh, why in cap.skipped]}
        log(f"block {li:2d} linears: {len(self.paths)} quantised" + (f" + {len(cap.leaf)} expert projections" if cap.leaf else "") + f", {len(cap.skipped)} kept as stored"
            + (": " + ", ".join(f"{p_}{list(sh)}({why})" for p_, sh, why in cap.skipped[:6]) if cap.skipped else ""))
        self.fam = {p: adapter.family(p) for p in self.paths}
        self.pk = {p: adapter.pack_name(li, p) for p in self.paths}                # pack name (relative to the block prefix) of each quantised dense linear
        self.orig = {p: t.lin for p, t in cap.dense.items()}
        self.leaf_mods = {p: t.lin for p, t in cap.leaf.items()}
        self.kdef = {}                                                             # family bits split over the block's linears by parameter count, rotated by the layer
        for f_ in sorted(set(self.fam.values())):
            mem = [p for p in self.paths if self.fam[p] == f_]
            self.kdef.update(zip(mem, split_bits_weighted(family_bits(a, f_, bool(cap.leaf)), [int(np.prod(self.orig[p].weight.shape)) for p in mem], li)))

    def capture(self, run, state):
        """Hook capture: routed / all-token sweep, then (experts) the forced sweep. Returns the FP output (next state under --fp-prefix, reference for the error)."""
        a, cap = run.a, self.cap
        with T("capture"):
            fp_out = run_state(self.layer, state, run.adapter, a.bs, cap)
            mx.eval([s["H"] for s in cap.sinks.values()])
            if cap.parents and cap.plan_forced():
                cap.phase, cap.leaf_mode = "forced", "off"
                run_state(self.layer, state, run.adapter, a.bs, cap)               # outputs discarded: only the hooks of the forced calls matter
                cap.phase = "off"
        check_finite(fp_out, f"block {self.li} output")
        self.dgroups, self.egroups = cap.groups(), cap.expert_groups()
        cap.uninstall()
        return fp_out

    def meta(self):
        return {"paths": self.paths, "fam": self.fam, "pk": self.pk, "kdef": self.kdef, "dgroups": [[gk, list(m)] for gk, m in self.dgroups],
                "egroups": [[pp, o, list(lv), E] for pp, o, lv, E in self.egroups], "census": self.census}

    def w_of(self):
        """Weights of the units straight from the built layer (one-shot run). `.source` = the storage form for --split-srcup (the split
        coordinator checks it dequantises bit-exactly to these weights, else it uploads the f32 copy)."""
        def f(kind, path, e):
            return np.array((self.orig[path].weight if kind == "d" else self.leaf_mods[path].weight[e]).astype(mx.float32))
        us = getattr(self.adapter, "unit_source", None)
        if us is not None:
            f.source = lambda kind, path, e: us(self.W, self.li, path, e if kind == "e" else None)
        return f


class SourceW:
    """Weights of the units straight from the source tensors (sliced run: the layer is not built, one linear is read at a time)."""
    def __init__(self, run, li):
        self.run, self.li = run, li
        run.adapter.prepare(run.W, li)

    def __call__(self, kind, path, e):
        return self.run.adapter.unit_weight(self.run.W, self.li, path, e if kind == "e" else None)

    def source(self, kind, path, e):
        f = getattr(self.run.adapter, "unit_source", None)
        return f(self.run.W, self.li, path, e if kind == "e" else None) if f else None


def advance_block(run, blk, acc, state, fp_out):
    """Swap the dequantised weights into the layer and run the quantised block (next calibration state; the sensitivity cells under --cache). Returns (state, rel, errs, fpw, fp_stacks)."""
    a = run.a
    skipx = getattr(a, "skip_experts", False) or getattr(a, "_reuse", None) is not None     # --reuse-experts-from (no --cache): the quantised block is never run, the partial expert stacks are not built
    stacks = acc.stacks() if (blk.leaf_mods and not skipx) else {}
    deq = acc.dq_p
    fpw = {p: blk.orig[p].weight for p in blk.paths}
    for p in blk.paths:
        if p in deq:                                                               # a linear the capture never reached (no Hessian: ERNIE compressor) stays as stored
            blk.orig[p].weight = deq[p]
    fp_stacks = {}
    for lf, m in ({} if skipx else blk.leaf_mods).items():                       # --skip-experts: the routed experts stay as the layer holds them (FP forward only)
        fp_stacks[lf] = m.weight
        m.weight = stacks[lf]
    if not a.cache:
        fp_stacks = {}                                                             # only the sensitivity cells need the FP stacks: do not hold 13 GiB for nothing
    mx.eval(blk.layer.parameters())
    errs = {}
    if a.fp_prefix:
        if a.cache:
            with T("advance"):
                cells = [("attn", lambda p_: blk.fam[p_] == "attn", False), ("mlp", lambda p_: blk.fam[p_] == "mlp", False)]
                if blk.leaf_mods:
                    cells.append(("exp", lambda p_: False, True))                          # routed experts only
                for tag, sel, exp_on in cells + [("all", lambda p_: True, True)]:
                    for p in blk.paths:
                        blk.orig[p].weight = deq[p] if (sel(p) and p in deq) else fpw[p]
                    for lf, m in blk.leaf_mods.items():
                        m.weight = stacks[lf] if exp_on else fp_stacks[lf]
                    mx.eval(blk.layer.parameters())
                    d = run_state(blk.layer, state, run.adapter, a.bs).astype(mx.float32) - fp_out.astype(mx.float32)
                    errs[tag] = float(mx.sqrt(mx.sum(mx.square(d)) / mx.sum(mx.square(fp_out.astype(mx.float32)))))
        rel, new_state = (errs["all"] if a.cache else 0.0), fp_out
    else:
        with T("advance"):
            new_state = run_state(blk.layer, state, run.adapter, a.bs)
        d = new_state.astype(mx.float32) - fp_out.astype(mx.float32)
        rel = float(mx.sqrt(mx.sum(mx.square(d)) / mx.sum(mx.square(fp_out.astype(mx.float32)))))
    check_finite(new_state, f"block {blk.li} quantised output")
    return new_state, rel, errs, fpw, fp_stacks


_REUSE_IX = {}


def reuse_experts(pack, lp, key):
    """All routed-expert tensors of block prefix `lp` from a finished pack dir (index.json or a single model.safetensors); lazy mx arrays."""
    if pack not in _REUSE_IX:
        ip = f"{pack}/model.safetensors.index.json"
        _REUSE_IX[pack] = json.load(open(ip))["weight_map"] if os.path.exists(ip) else None
    ix, out, by = _REUSE_IX[pack], {}, defaultdict(list)
    pre = lp + key
    if ix is None:
        d = mx.load(f"{pack}/model.safetensors")
        return {k: v for k, v in d.items() if k.startswith(pre)}
    for k, f in ix.items():
        if k.startswith(pre):
            by[f].append(k)
    for f, ks in by.items():
        d = mx.load(f"{pack}/{f}")
        out.update({k: d[k] for k in ks})
    assert out, f"--reuse-pack {pack}: no expert tensors under {pre}"
    return out


class ReusePack:
    """--reuse-experts-from PACK: finished expert tensors of an earlier pack, taken per expert when its stored K equals the target K.
    K comes from the header of `<name>.trellis` ([kt, nt, 16 K], no tensor data read). Rows (proxy, g, tokens) come from the pack's conv_report.json."""
    def __init__(self, pack):
        self.pack = pack
        ip = f"{pack}/model.safetensors.index.json"
        self.ix = json.load(open(ip))["weight_map"] if os.path.exists(ip) else None
        self.files = sorted(set(self.ix.values())) if self.ix else ["model.safetensors"]
        self.shape, self.where = {}, {}
        for f in self.files:
            hdr, _ = CS.read_header(f"{pack}/{f}")
            for k, v in hdr.items():
                if k != "__metadata__":
                    self.where[k] = f
                    if k.endswith(".trellis"):
                        self.shape[k] = v["shape"]
        rp = f"{pack}/conv_report.json"
        assert os.path.exists(rp), f"--reuse-experts-from {pack}: conv_report.json missing (rows of the reused experts)"
        self.rows = {(r["layer"], r["name"]): r for r in json.load(open(rp)) if isinstance(r.get("layer"), int)}
        self.cache = {}
        self.stat = {"reused": 0, "requant": 0, "missing": 0}

    def k_of(self, key):
        sh = self.shape.get(key)
        if sh is None:
            return None
        assert sh[-1] % 16 == 0, f"{key}: trellis last dim {sh[-1]} is not 16 K"
        return exl3_k_from_width(sh[-1], key)

    def _file(self, f):
        if f not in self.cache:
            if len(self.cache) >= 4:
                self.cache.clear()
            self.cache[f] = mx.load(f"{self.pack}/{f}")
        return self.cache[f]

    def take(self, li, lp, names, Kmap):
        """({tensor: lazy mx array}, [rows]) when every matrix in `names` (pack names of one unit: any layout, any number of leaves) has the target K in the old pack
        with all its UNIT_TENSORS and a report row, else None."""
        for nm in names:
            k = self.k_of(f"{lp}{nm}.trellis")
            if k is None or any(f"{lp}{nm}.{x}" not in self.where for x in UNIT_TENSORS):
                self.stat["missing"] += 1; return None
            if k != Kmap[nm] or (li, nm) not in self.rows or int(self.rows[(li, nm)]["K"]) != k:
                self.stat["requant"] += 1; return None
        t = {}
        for nm in names:
            for x in UNIT_TENSORS:
                key = f"{lp}{nm}.{x}"
                t[key] = self._file(self.where[key])[key]
        self.stat["reused"] += 1
        return t, [dict(self.rows[(li, nm)]) for nm in names]

    def end_block(self):
        self.cache.clear()


def finish_block(run, blk, acc, state, fp_out, t_layer):
    """After all units of a block: advance, write the block shard (quantised tensors + the block's stored tensors), the next state, the checkpoint pointer."""
    a, adapter, li, lp = run.a, run.adapter, blk.li, blk.lp
    if getattr(a, "_reuse", None) is not None:
        a._reuse.end_block()
    qpack = {blk.pk[p] for p in blk.paths if p in acc.dq_p} | {r_["name"] for r_ in acc.rows}
    new_state, rel, errs, fpw, fp_stacks = advance_block(run, blk, acc, state, fp_out)
    mem_log(f"block {li} advanced / sensitivity")
    rows = acc.rows + acc.drows                                                    # report order: experts, then the dense linears
    t = dict(acc.t)
    sens = None
    if a.cache:
        par = lambda sel: int(sum(int(np.prod(fpw[p].shape)) for p in fpw if sel(p)))      # noqa: E731
        fam_of = {blk.pk[p]: blk.fam[p] for p in blk.paths}
        moe_cell = {}
        if blk.leaf_mods:
            moe_cell = {"err_exp": errs["exp"], "params_exp": int(sum(int(np.prod(s_.shape)) for s_ in fp_stacks.values())), "K_exp": run.strategy.get(f"L{li}.exp", a.k_expert)}
        sens = {"layer": li, "err_attn": errs["attn"], "err_mlp": errs["mlp"], "err_all": errs["all"], **moe_cell,
                "params_attn": par(lambda p_: blk.fam[p_] == "attn"), "params_mlp": par(lambda p_: blk.fam[p_] == "mlp"),
                "K_attn": max((r_["K"] for r_ in acc.drows if fam_of[r_["name"]] == "attn"), default=0),
                "K_mlp": max((r_["K"] for r_ in acc.drows if fam_of[r_["name"]] == "mlp"), default=0)}
        mx.save_safetensors(blk.cf + ".safetensors", {k_: mx.array(v) for k_, v in t.items()})
        json.dump({"rows": rows, "sens": sens}, open(blk.cf + ".json", "w"))
    pt = dict(adapter.passthrough(run.W, li, qpack))                               # non-quantised tensors of this block, as in the source
    if getattr(a, "skip_experts", False):                                          # routed experts: the finished tensors of the reference pack, byte for byte; the raw source experts are not copied
        pt = {k_: v_ for k_, v_ in pt.items() if ("." + a.expert_key) not in k_}
        t.update(reuse_experts(a.reuse_pack, lp, a.expert_key))
    t.update(pt)
    write_block(run, li, t, rows, blk.census, sens)
    log(f"block {li:2d} done {time.perf_counter() - t_layer:6.1f}s state_err {rel:.4f} peakGB {mem_gb():.2f} " + " ".join(f"{r_['name'].split('.')[-1]}:K{r_['K']}/{r_['proxy']:.4f}" for r_ in acc.drows))
    run.save_state(li, new_state)
    log_block_time(run, blk)
    return new_state


def write_block(run, li, t, rows, census, sens=None):
    with T("io"):
        CS.write_shard(run.blk_shard(li), finish_tensors(t), extra={"rows": rows, "census": census, "sens": sens})


def log_block_time(run, blk):
    """Append the stage seconds of one block (delta of STAGE since Block() opened it; blocks overlapped by --split / the pipeline share their tails) to OUT/timing_blocks.jsonl."""
    snap = getattr(blk, "snap", None)
    if snap is None:
        return
    d = {k_: round(v - snap.get(k_, 0.0), 4) for k_, v in STAGE.items() if v - snap.get(k_, 0.0) > 1e-6}
    with open(f"{run.a.out}/timing_blocks.jsonl", "a") as f:
        f.write(json.dumps({"block": blk.li, "wall": round(time.perf_counter() - blk.t_open, 3), "stage": d}) + "\n")


def cached_block(run, blk, state, cf):
    """--cache hit: the quantised tensors of the block are loaded, only the FP forward runs (the state of the next block)."""
    adapter, li = run.adapter, blk.li
    t0 = time.perf_counter()
    with T("cached"):
        state = run_state(blk.layer, state, adapter, run.a.bs)
    t = dict(mx.load(cf + ".safetensors"))
    meta = json.load(open(cf + ".json"))
    qnames = {k_[len(blk.lp):].rsplit(".", 1)[0] for k_ in t if k_.endswith(".trellis")}
    t.update(dict(adapter.passthrough(run.W, li, qnames)))
    write_block(run, li, t, meta["rows"], blk.census, meta["sens"])
    log(f"block {li:2d} cached {time.perf_counter() - t0:5.1f}s " + " ".join(f"{r_['name'].split('.')[-1]}:K{r_['K']}/{r_['proxy']:.4f}" for r_ in meta["rows"]))
    run.save_state(li, state)
    return state


# ---------------------------------------------------------------------------------------------- head, final tensors, assembly
def head_input(run, state):
    """Second moment of the final hidden states (the lm_head input): (H_sum, rows)."""
    hstate = run.adapter.head_hidden(run.W, state, run.a.bs)
    with T("capture"):
        Hh = mx.matmul(hstate.T, hstate)
        mx.eval(Hh)
    return Hh, int(hstate.shape[0])


def head_quantize(run, Hh, n):
    a = run.a
    hd = finalize_H(Hh, n, run.nl, "head input")
    mem_log("head input Hessian")
    head_w = run.adapter.head_weight(run.W)
    os.makedirs(a.out, exist_ok=True)
    with T("head"):
        return quantize_big(head_w, hd, a.head_bits, run.nl, f"{a.out}/head_scratch.npy", a.head_chunk, a.head_sample_width)


def write_head(run, r):
    row = {"layer": "head", "name": "lm_head", "K": run.a.head_bits, "proxy": r["proxy"], "g": r["g"]}
    with T("io"):
        CS.write_shard(run.shard("head"), finish_tensors({f"lm_head.{t}": r[t] for t in UNIT_TENSORS}), extra={"rows": [row], "census": None, "sens": None})
    return row


def write_final(run):
    t = dict(run.adapter.final_passthrough(run.W, run.nl))
    if t:
        CS.write_shard(run.shard("final"), finish_tensors(t), extra={"rows": [], "census": None, "sens": None})


def merge_shards(run, dirs):
    """Copy (hard-link when possible) the finished block / head / final shards of other runs (other --out dirs, possibly rsynced from other machines) into this run's ckpt.
    A shard is taken only if it verifies against its sidecar and this run has no valid one; first dir wins."""
    n = 0
    for d in [x for x in (dirs or "").split(",") if x]:
        ck = f"{d}/ckpt" if os.path.isdir(f"{d}/ckpt") else d
        for f in sorted(os.listdir(ck)):
            if not (f.endswith(".safetensors") and f.startswith(("blk", "head", "final"))):
                continue
            src, dst = f"{ck}/{f}", f"{run.ck}/{f}"
            if CS.shard_ok(dst) or not CS.shard_ok(src):
                continue
            for ext in (".safetensors", ".json"):
                s_, d_ = src[:-len(".safetensors")] + ext, dst[:-len(".safetensors")] + ext
                if os.path.exists(d_):
                    os.remove(d_)
                try:
                    os.link(s_, d_)
                except OSError:
                    shutil.copy2(s_, d_)
            n += 1
    if dirs:
        log(f"merge: {n} shards taken from {dirs}")


def assemble(run, t_start):
    """Verify every shard, then write the pack: one model.safetensors (small models) or the shards plus index (large), config files, report. Streams: no tensor is loaded."""
    a = run.a
    paths = [run.blk_shard(li) for li in range(run.nl)]
    if not a.no_head and run.nl == run.adapter.num_layers:
        paths.append(run.shard("head"))
    if os.path.exists(run.shard("final")) or os.path.exists(run.shard("final")[:-len(".safetensors")] + ".json"):
        paths.append(run.shard("final"))
    bad = [p for p in paths if not CS.shard_ok(p)]
    assert not bad, f"shards missing or inconsistent with their sidecar: {bad[:3]} (rerun with --resume)"
    sides = [CS.read_sidecar(p) for p in paths]
    total = sum(sd["bytes"] for sd in sides)
    mode = a.shard_output if a.shard_output != "auto" else ("single" if total <= a.single_max_gib * 2**30 else "sharded")
    os.makedirs(a.out, exist_ok=True)
    for f in os.listdir(a.out):                                                    # a pack of the other layout from an earlier run must not survive next to this one
        if f == "model.safetensors" or f == "model.safetensors.index.json" or (f.startswith("model-") and f.endswith(".safetensors")):
            os.remove(f"{a.out}/{f}")
    if mode == "single":
        CS.concat_shards(paths, f"{a.out}/model.safetensors")
    else:
        CS.link_shards(paths, a.out)
    log(f"pack written: {mode}, {len(paths)} shards, {total / 2**30:.2f} GiB")
    for f in os.listdir(a.src):
        if f.endswith(".json") and f not in ("config.json", "model.safetensors.index.json") or f.endswith((".txt", ".jinja")):
            shutil.copy(f"{a.src}/{f}", f"{a.out}/{f}")
    tens = {}
    for sd in sides:
        tens.update(sd["tensors"])
    nb = np_ = 0                                                                   # real mean bits per weight of the quantised blocks (mixed K per cell)
    for k_, (dt, sh) in tens.items():
        if k_.endswith(".trellis") and not k_.startswith("lm_head"):
            nb += int(sh[0]) * int(sh[1]) * 256 * (int(sh[2]) / 16); np_ += int(sh[0]) * int(sh[1]) * 256
    cfg = dict(run.cfg)
    cfg["quantization_config"] = {"quant_method": "exl3", "version": "mlx-conv-0", "bits": round(nb / np_, 3) if np_ else a.k_mlp, "head_bits": a.head_bits,
                                  "calibration": {"rows": run.R, "cols": run.C}, "out_scales": "always", "codebook": "mul1"}
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=2)
    # quantization_config.json: the per-module tensor map the exllamav3 loaders read (same schema as quant_config.py)
    storage = {}
    for k_, (dt, sh) in sorted(tens.items()):
        mod = k_.rsplit(".", 1)[0]
        if mod.endswith((".linear_attn", ".conv1d")):
            continue                                  # GatedDeltaNet state parameters are not listed by the converter
        e = storage.setdefault(mod, {"stored_tensors": {}})
        e["stored_tensors"][k_] = {"shape": list(sh), "n_bytes": CS.nbytes_of(dt, sh), "dtype": CS.DTYPE_NAME.get(dt, dt)}
        if k_.endswith(".trellis"):
            e["quant_format"] = "exl3"; e["bits_per_weight"] = sh[-1] / 16; e["mul1_multiplier"] = MUL1
    qc = dict(cfg["quantization_config"]); qc["tensor_storage"] = storage
    json.dump(qc, open(f"{a.out}/quantization_config.json", "w"), indent=4)
    json.dump([r_ for sd in sides for r_ in sd["rows"]], open(f"{a.out}/conv_report.json", "w"), indent=1)
    json.dump([sd["census"] for sd in sides if sd.get("census")], open(f"{a.out}/conv_census.json", "w"), indent=1)
    if a.cache:
        json.dump([sd["sens"] for sd in sides if sd.get("sens")], open(f"{a.out}/conv_sens.json", "w"), indent=1)
    json.dump({"shards": len(paths), "mode": mode, "bytes": total}, open(f"{a.out}/conv_done.json", "w"))
    if not a.keep_ckpt:
        shutil.rmtree(run.ck, ignore_errors=True)
    total_s = time.perf_counter() - t_start
    json.dump({"total_s": round(total_s, 3), "stage": {k_: round(v, 4) for k_, v in STAGE.items()}, "stage_peak_gib": {k_: round(v, 3) for k_, v in PEAK.items()}}, open(f"{a.out}/timing_total.json", "w"))
    log("STAGES " + json.dumps({k_: round(v, 1) for k_, v in STAGE.items()}) + f" total {total_s:.1f}s peakGB {mem_gb():.2f} stage_peakGB " + json.dumps({k_: round(v, 2) for k_, v in PEAK.items()}))


# ---------------------------------------------------------------------------------------------- sliced run: one step per process
# --step bulk: the heavy phases (capture and advance of a block, the head input, assembly); --step quant: Viterbi units until --slice-seconds is used.
# Everything between steps is on disk (ckpt/work). Exit code: 11 = a quant step is next, 12 = a bulk step is next, 20 = finished, 75 is left to the driver.
EXIT_QUANT, EXIT_BULK, EXIT_DONE = 11, 12, 20
QUANT_ITEMS = ("units", "head_search", "head_chunks")                    # Viterbi steps (micro-jobs); the other items are bulk steps


def blk_work(run, li):
    return f"{run.work}/blk{li:05d}"


def unit_file(run, li, u):
    return f"{blk_work(run, li)}/units/u_{unit_id(u)}.safetensors"


def save_unit(path, res):
    t = dict(res["tensors"])
    for key, v in res["deq"].items():
        t["deq|" + "|".join(str(x) for x in key)] = v
    CS.write_shard(path, t, extra={k_: res[k_] for k_ in ("rows", "drows", "counts", "topup")})


def load_unit(path):
    d, side = mx.load(path), CS.read_sidecar(path)
    res = new_result()
    for k_, v in d.items():
        if k_.startswith("deq|"):
            parts = k_.split("|")
            res["deq"][("p", parts[2]) if parts[1] == "p" else ("e", parts[2], int(parts[3]))] = v
        else:
            res["tensors"][k_] = v
    for k_ in ("rows", "drows", "counts", "topup"):
        res[k_] = side[k_]
    return res


def next_item(run):
    a = run.a
    last = run.last()
    if last is None and os.path.exists(f"{a.out}/conv_done.json"):
        return None
    done = last["li"] if last else -1
    li = done + 1
    if li < run.nl:
        d = blk_work(run, li)
        if not os.path.exists(f"{d}/capmeta.json"):
            return ("capture", li)
        units = [tuple(u) for u in json.load(open(f"{d}/capmeta.json"))["units"]]
        if any(not CS.shard_ok(unit_file(run, li, u)) for u in units):
            return ("units", li)
        return ("advance", li)
    if not a.no_head and run.nl == run.adapter.num_layers and not CS.shard_ok(run.shard("head")):
        if not os.path.exists(f"{run.work}/head/H.safetensors"):
            return ("head_cap",)
        return ("head_" + head_bq(run, None, need_hd=False).next_stage(),)
    return ("final",)


def step_init(run):
    if run.last() is None and not os.path.exists(run.state_path(-1)):
        state = run.adapter.embed(run.W, run.ids)
        mx.eval(state)
        check_finite(state, "embedding output")
        run.reload()
        tmp = run.state_path(-1)[:-len(".safetensors")] + ".tmp.safetensors"
        mx.save_safetensors(tmp, {"state": state})
        os.replace(tmp, run.state_path(-1))


def capture_block(run, blk, li, state):
    """Calibration forward of one block (pkg hooks or the verified core graph): fills blk.cap / blk.dgroups / blk.egroups, returns the FP output."""
    a = run.a
    if getattr(a, "capture", "pkg") == "core":
        import core_capture as CC
        WMAP = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}                  # ERNIE expert names -> the w1/w2/w3 roles core_capture works with
        leaf_info = {lf: ((lambda n_: WMAP.get(n_, n_))(run.adapter.expert_pack_name(li, lf, 0).rsplit(".", 1)[-1]), blk.cap.leaf_parent[lf], blk.cap.E[lf]) for lf in blk.cap.leaf}
        blk.cap.uninstall()
        CC.OPTS.update(hessian_weight=getattr(a, "hessian_weight", "none"), mass_dir=getattr(a, "route_mass_dir", None))
        store = CC.CoreStore(a.expert_mode, a.min_expert_tokens)
        assert a.expert_mode == "routed", "--capture core implements the routed policy (--expert-mode routed)"
        WMAP = {"gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}                  # ERNIE expert names -> the w1/w2/w3 roles core_capture works with
        with T("capture"):
            fp_out, blk.dgroups, blk.egroups = CC.capture_layer(a.src, li, state, a.bs, store, {blk.pk[p_]: p_ for p_ in blk.paths}, leaf_info, a.min_expert_tokens, log)
        STAGE["capture.forward"] += CC.LAST.get("forward", 0.0); STAGE["capture.hessian"] += CC.LAST.get("hessian", 0.0)
        log(f"stage timing block {li}: capture forward {CC.LAST.get('forward', 0):.1f}s hessian {CC.LAST.get('hessian', 0):.1f}s (quant / transfer: see the STAGES line)")
        check_finite(fp_out, f"block {li} output (core)")
        blk.cap = store
    else:
        fp_out = blk.capture(run, state)
    return fp_out


def step_capture(run, li):
    a = run.a
    t_layer = time.perf_counter()
    state = run.load_state(li - 1)
    blk = Block(run, li)
    fp_out = capture_block(run, blk, li, state)
    meta, store = blk.meta(), blk.cap
    units = unit_list(meta, store, a)
    d = blk_work(run, li)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    mx.save_safetensors(f"{d}/fp_out.safetensors", {"fp_out": fp_out})
    save_spool(store, f"{d}/cap")
    log(f"block {li:2d} captured in {time.perf_counter() - t_layer:.1f}s, spooled {len(units)} units, hessians {store.hessian_bytes() / 2**30:.2f} GiB")
    json.dump({"meta": meta, "units": units}, open(f"{d}/capmeta.json.tmp", "w"))
    os.replace(f"{d}/capmeta.json.tmp", f"{d}/capmeta.json")


def step_units(run, li, budget):
    """Quantise units of block li until `budget` seconds are used. Returns (units done, seconds of unit compute)."""
    a, adapter = run.a, run.adapter
    d = blk_work(run, li)
    cm = json.load(open(f"{d}/capmeta.json"))
    meta, units = cm["meta"], [tuple(u) for u in cm["units"]]
    store, w_of = SpoolStore(f"{d}/cap"), SourceW(run, li)
    os.makedirs(f"{d}/units", exist_ok=True)
    lp = adapter.lp(li)
    t0, n = time.perf_counter(), 0
    for u in units:
        p = unit_file(run, li, u)
        if CS.shard_ok(p):
            continue
        save_unit(p, run_unit(u, meta, store, w_of, adapter, li, lp, a, run.strategy))
        n += 1
        if time.perf_counter() - t0 >= budget:
            break
    return n, time.perf_counter() - t0


def step_advance(run, li):
    t_layer = time.perf_counter()
    d = blk_work(run, li)
    units = [tuple(u) for u in json.load(open(f"{d}/capmeta.json"))["units"]]
    state = run.load_state(li - 1)
    blk = Block(run, li)
    blk.cap.uninstall()
    blk.cf = None
    fp_out = mx.load(f"{d}/fp_out.safetensors")["fp_out"]
    acc = Acc()
    for u in units:
        acc.add(load_unit(unit_file(run, li, u)))
    if blk.leaf_mods:
        log(f"block {li:2d} experts: per-expert rows min {acc.stat()['min_count']} max {acc.stat()['max_count']} topped up {acc.topup} mean proxy {np.mean([r_['proxy'] for r_ in acc.rows]):.4f}")
    finish_block(run, blk, acc, state, fp_out, t_layer)
    shutil.rmtree(d, ignore_errors=True)


def step_head_cap(run):
    state = run.load_state(run.nl - 1)
    Hh, n = head_input(run, state)
    d = f"{run.work}/head"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    mx.save_safetensors(f"{d}/H.tmp.safetensors", {"H": Hh})
    json.dump({"n": n, "shape": [int(v) for v in run.adapter.head_weight(run.W).shape]}, open(f"{d}/n.json", "w"))
    os.replace(f"{d}/H.tmp.safetensors", f"{d}/H.safetensors")


def head_bq(run, w_hf, need_hd=True):
    """The head's BigQuant in the sliced run: state in work/head (stage files, scratch memmap); the shape is read from n.json (written by head_cap)."""
    d = f"{run.work}/head"
    meta = json.load(open(f"{d}/n.json"))
    hd = None
    if need_hd:
        hd = finalize_H(mx.load(f"{d}/H.safetensors")["H"], meta["n"], run.nl, "head input")
    a = run.a
    return BigQuant(w_hf, hd, a.head_bits, run.nl, f"{d}/scratch.npy", a.head_chunk, a.head_sample_width, state_dir=f"{d}/state", shape=tuple(meta["shape"]))


def step_head_prep(run):
    """Bulk step (holds the dequantised head and the fp32 memmap: GBs, not a micro-job)."""
    head_bq(run, run.adapter.head_weight(run.W), need_hd=True).prep()


def step_head_search(run):
    head_bq(run, None, need_hd=False).search()


def step_head_chunks(run, budget):
    """Quant step: LDLQ of pending head column chunks until `budget` seconds are used. Returns (chunks done, seconds)."""
    bq = head_bq(run, None)
    t0, n = time.perf_counter(), 0
    for i in bq.pending_chunks():
        bq.chunk(i)
        n += 1
        if time.perf_counter() - t0 >= budget:
            break
    return n, time.perf_counter() - t0


def step_head_pack(run):
    r = head_bq(run, None, need_hd=False).finish()
    write_head(run, r)
    log(f"head done K{run.a.head_bits} proxy {r['proxy']:.5f}")
    shutil.rmtree(f"{run.work}/head", ignore_errors=True)


def sliced(run, kind, t_start):
    """One invocation of the sliced run. Returns the exit code."""
    a = run.a
    if kind == "bulk":
        mx.set_default_device(mx.cpu if a.bulk_device == "cpu" else mx.gpu)
        step_init(run)
        while True:
            it = next_item(run)
            if it is None:
                return EXIT_DONE
            if it[0] in QUANT_ITEMS:
                return EXIT_QUANT
            t0 = time.perf_counter()
            if it[0] == "capture":
                step_capture(run, it[1])
            elif it[0] == "advance":
                step_advance(run, it[1])
            elif it[0] == "head_cap":
                step_head_cap(run)
            elif it[0] == "head_prep":
                step_head_prep(run)
            elif it[0] == "head_pack":
                step_head_pack(run)
            else:
                write_final(run)
                assemble(run, t_start)
                return EXIT_DONE
            log(f"BULK {it[0]} {it[1:] or ''} {time.perf_counter() - t0:.1f}s")
            run.reload()
            mx.clear_cache()
    mx.set_default_device(mx.gpu)
    it = next_item(run)
    if it is None:
        return EXIT_DONE
    if it[0] not in QUANT_ITEMS:
        return EXIT_BULK
    t_init = time.perf_counter() - _PROC_T0
    t0 = time.perf_counter()
    if it[0] == "units":
        n, comp = step_units(run, it[1], a.slice_seconds)
    elif it[0] == "head_search":
        step_head_search(run)
        n, comp = 1, time.perf_counter() - t0
    else:
        n, comp = step_head_chunks(run, a.slice_seconds)
    wall = time.perf_counter() - _PROC_T0
    log(f"SLICE {it[0]} {it[1:] or ''} units {n} compute {comp:.2f}s init {t_init:.2f}s process {wall:.2f}s overhead {wall - comp:.2f}s peakGB {mem_gb():.2f}")
    nxt = next_item(run)
    return EXIT_QUANT if nxt and nxt[0] in QUANT_ITEMS else (EXIT_DONE if nxt is None else EXIT_BULK)


# ---------------------------------------------------------------------------------------------- one-shot run
def run_oneshot(run, t_start):
    a, adapter = run.a, run.adapter
    state = adapter.embed(run.W, run.ids)
    mx.eval(state)
    check_finite(state, "embedding output")
    run.reload()                                                               # the 1 GiB embedding was evaluated through the old dict
    start = 0
    last = run.last()
    rng = bool(a.start or a.end or a.layer_resume or a.merge_from or a.assemble_only)
    end = min(a.end or run.nl, run.nl)
    if rng:                                                                    # layer ranges: block [start, end) of this run, per-layer resume, shards merged from other runs / machines
        assert a.fp_prefix or a.cache, "--start / --end / --layer-resume need --fp-prefix (the state of a block must not depend on the bits of the earlier ones)"
        assert 0 <= a.start <= end, f"bad range {a.start}..{end}"
        merge_shards(run, a.merge_from)
        have = sorted(int(f[len("state_"):-len(".safetensors")]) for f in os.listdir(run.ck) if f.startswith("state_") and f.endswith(".safetensors") and ".tmp" not in f)
        seed = max([n for n in have if n <= a.start], default=0)               # state_n = after block n-1
        if seed:
            state = run.load_state(seed - 1); mx.eval(state)
            log(f"range {a.start}..{end}: seeded from state after block {seed - 1}")
        start = seed
        if a.assemble_only:
            start = end = run.nl
    elif a.resume and not a.cache and last:
        start = last["li"] + 1
        bad = [run.blk_shard(b_) for b_ in range(start) if not CS.shard_ok(run.blk_shard(b_))]
        assert not bad, f"--resume: finished shards are missing or inconsistent: {bad[:3]}"
        state = run.load_state(last["li"]); mx.eval(state)
        STAGE.update(last.get("stage", {}))
        log(f"resumed after block {last['li']} ({start} shards verified)")
    elif last or os.path.exists(f"{a.out}/conv_done.json"):
        for f in os.listdir(run.ck):                                           # a fresh run: no stale shard of an earlier run may be assembled into this pack
            if f.startswith(("blk", "head", "final", "state_", "last")):
                os.remove(f"{run.ck}/{f}")
        shutil.rmtree(run.work, ignore_errors=True)
    if not (a.resume and last):
        try:
            os.remove(f"{a.out}/timing_blocks.jsonl")
        except FileNotFoundError:
            pass
    pend = None
    global GUARD
    GUARD = Guard(a, start)
    log(f"memory guard: limit {GUARD.limit:.0f} GiB active, restart every {a.restart_every or 'never'} blocks")

    def finish_layer(pd):
        blk_, acc_, fp_out_, w_of_, store_, sp_, t_layer_ = pd
        if sp_ is not None:
            sp_.drain(acc_)
            log(f"block {blk_.li:2d} split: {sp_.close()} frac_now {sp_.frac():.2f} rates {sp_.rate} (overlapped tail)")
        log(f"block {blk_.li:2d} hessians held after quantisation {store_.hessian_bytes() / 2**30:.2f} GiB")
        blk_.cap = None
        mem_log(f"block {blk_.li} quantised")
        if blk_.leaf_mods:
            log(f"block {blk_.li:2d} experts: per-expert rows min {acc_.stat()['min_count']} max {acc_.stat()['max_count']} topped up {acc_.topup} reused expert units {acc_.reused} mean proxy {np.mean([r_['proxy'] for r_ in acc_.rows]):.4f}")
        st_ = finish_block(run, blk_, acc_, fp_out_ if a.fp_prefix else state, fp_out_, t_layer_)
        GUARD.block_end(blk_.li)
        mx.clear_cache()
        run.reload()
        return st_

    for li in range(start, end):
        t_layer = time.perf_counter()
        mem_log(f"block {li} start")
        GUARD.block_start(li)
        blk = Block(run, li)
        mem_log(f"block {li} layer loaded")
        blk.cf = None
        if rng and (li < a.start or CS.shard_ok(run.blk_shard(li))):         # outside the range, or this layer is already done (resume-safe): only the FP forward for the next state
            fp_out = capture_block(run, blk, li, state)
            blk.cap = None
            state = fp_out; mx.eval(state)
            run.save_state(li, state)
            log(f"block {li:2d} " + ("before the range" if li < a.start else "shard present, kept") + f": FP state only {time.perf_counter() - t_layer:.1f}s")
            del blk, fp_out
            mx.clear_cache(); run.reload()
            continue
        if a.cache:
            kk = {p: k_of(run.strategy, blk.lp, li, blk.pk[p], a, blk.fam[p], blk.kdef[p]) for p in sorted(blk.paths)}
            if blk.leaf_mods:
                kk["experts"] = [run.strategy.get(f"L{li}.exp", a.k_expert), a.expert_mode, sorted(expert_bits_of(a.expert_bits_table, li).items())]
                if a.search_width != 1.0 or a.search_width_cold is not None:        # default key unchanged
                    kk["experts"] += [a.search_width, a.search_width_cold, sorted(set(a.cold_table.get("*", ())) | set(a.cold_table.get(str(li), ())))]
            blk.cf = f"{a.cache}/blk{li}_" + block_cache_key(li, run.cal_key, kk, a, adapter, bool(blk.leaf_mods))
            if os.path.exists(blk.cf + ".json"):                               # same block, same bits, same calibration: no capture / quantisation, only the FP forward for the next state
                blk.cap.uninstall()
                state = cached_block(run, blk, state, blk.cf)
                mx.clear_cache()
                del blk
                run.reload()
                continue
        fp_out = capture_block(run, blk, li, state)
        mem_log(f"block {li} captured")
        if pend is not None:                                                       # overlap: close block li-1 now (its tail ran during this capture)
            finish_layer(pend); pend = None
        meta, store = blk.meta(), blk.cap
        units = unit_list(meta, store, a)
        if a.skip_experts:
            units = [u_ for u_ in units if u_[0] != "e" and u_[0] != "eb"]
        log(f"block {li:2d} hessians held {store.hessian_bytes() / 2**30:.2f} GiB, {len(units)} units")
        acc, w_of = Acc(), blk.w_of()
        sp = None
        if (getattr(a, "split_host", None) or getattr(a, "split_config", None)) and blk.leaf_mods and not a.skip_experts:                      # split run: part of the experts is quantised on the workers (tools/expert_split.py)
            import expert_split as ES
            sp = ES.Splitter(sys.modules[__name__], a, li, log)
            t_sp = time.perf_counter()
            n_eps = len([e_ for e_ in sp.eps if not e_.is_down()])
            overlap = a.split_overlap and a.fp_prefix and li + 1 < end and n_eps >= 1     # capture of N+1 runs while the workers (the ROCm box, ~21 MB/s link: Mac idle 60% of the quant stage) finish the tail of N; needs ~10 GB more RAM
            if a.split_overlap and not overlap and a.fp_prefix:
                log(f"block {li:2d}: --split-overlap ignored ({n_eps} live worker(s), needs >= 1)")
            sp.run_units(units, lambda u_: (GUARD.tick(li), run_unit(u_, meta, store, w_of, adapter, li, blk.lp, a, run.strategy))[1],
                         lambda u_: run_expert_unit(u_, meta, store, w_of, adapter, li, blk.lp, a, run.strategy, defer=sp.defer), acc, tail=not overlap)
            a._split_rate = sp.rate
            if not overlap:
                log(f"block {li:2d} split: {sp.close()} frac_now {sp.frac():.2f} rates {sp.rate} {time.perf_counter() - t_sp:.0f}s")
                sp = None
        else:
            for u in units:
                acc.add(run_unit(u, meta, store, w_of, adapter, li, blk.lp, a, run.strategy))
                GUARD.tick(li)
        pend = (blk, acc, fp_out, w_of, store, sp, t_layer)
        if sp is not None:                                                         # overlap: block li+1 is captured (Mac) while the workers still hold the tail of block li
            state = fp_out
            continue
        state = finish_layer(pend)
        pend = None
        del blk, acc, store, w_of, units, fp_out, meta, sp                         # nothing of this block may stay referenced by the loop locals while the next one is built
        GUARD.at_boundary(li, end)
    if pend is not None:
        state = finish_layer(pend)
    # ---- head
    if rng and end < run.nl and not a.assemble_only:
        log(f"range {a.start}..{end} done: shards in {run.ck}; merge with --merge-from on the run that covers the last block")
        return
    if a.assemble_only and not a.no_head and run.nl == adapter.num_layers:
        assert CS.shard_ok(run.shard("head")), "--assemble-only: the head shard must come from a run that covered the last block (--merge-from)"
    if not a.no_head and run.nl == adapter.num_layers and not (rng and CS.shard_ok(run.shard("head"))):
        t_head = time.perf_counter()
        hf = f"{a.cache}/head_K{a.head_bits}_{run.cal_key}_{run.nl}" if a.cache else None
        if hf and os.path.exists(hf + ".json"):                                # fp-prefix: the head input does not depend on the block bits
            t = dict(mx.load(hf + ".safetensors"))
            r = json.load(open(hf + ".json"))
            r = {**r, **{k_[len("lm_head."):]: v for k_, v in t.items()}}
        else:
            Hh, n = head_input(run, state)
            state = None                                                       # the head quantiser needs room: 2 GiB fp32 scratch + chunks
            r = head_quantize(run, Hh, n)
            del Hh
            if hf:
                mx.save_safetensors(hf + ".safetensors", {f"lm_head.{t}": mx.array(r[t]) for t in UNIT_TENSORS})
                json.dump({"proxy": r["proxy"], "g": r["g"]}, open(hf + ".json", "w"))
        write_head(run, r)
        log(f"head done {time.perf_counter() - t_head:.1f}s K{a.head_bits} proxy {r['proxy']:.5f} peakGB {mem_gb():.2f}")
    write_final(run)
    if rng and not a.assemble_only:
        missing = [li_ for li_ in range(run.nl) if not CS.shard_ok(run.blk_shard(li_))]
        if missing:
            log(f"range {a.start}..{end} done; blocks {missing[:6]}{'...' if len(missing) > 6 else ''} are not here yet: no pack written (rerun with --merge-from / --assemble-only)")
            return
    assemble(run, t_start)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--cal", required=True)
    ap.add_argument("--rows", type=int, default=0); ap.add_argument("--cols", type=int, default=0)
    ap.add_argument("--k-attn", type=float, default=3, help="bits of the attention linears (a fraction = that share of the parameters gets the next K)")
    ap.add_argument("--split-host", default=None, help="ssh host of the RTX worker (tools/rtx_split_worker.py); experts are shared between this Mac and the worker. Unset = Mac only")
    ap.add_argument("--split-config", default=None, help="JSON machine list of the split run (endpoints: name/host/root/streams/prior_rate, min_frac); replaces --split-host / --split-remote (tools/expert_split.py)")
    ap.add_argument("--split-min-frac", type=float, default=0.15, help="floor of the share sent out while an endpoint is alive (keeps the rate estimate from collapsing)")
    ap.add_argument("--split-streams", type=int, default=4, help="parallel upload streams per endpoint (single --split-host; measured 1/2/4/8 streams: 11/16/21/28 MB/s on the shared link)")
    ap.add_argument("--split-cipher", default="aes128-gcm@openssh.com", help="ssh cipher of the split link (default chacha20 is ~35 %% slower per stream here); '' = ssh default")
    ap.add_argument("--split-srcup", action="store_true", help="upload each expert in its SOURCE storage (MXFP4 / FP8 / NVFP4 / bf16 codes + scales + 3 small vectors) and let the worker rebuild wr in true f32; NOT byte-identical to Mac-local (quality acceptance: tools/srcup_accept.py)")
    ap.add_argument("--split-remote", default="~/data/ernie_split", help="worker root (inbox / outbox) on the host")
    ap.add_argument("--split-dir", default=os.path.expanduser("~/work/ernie55/split_spool"), help="Mac spool of the split run")
    ap.add_argument("--split-tag", default=None, help="run tag (default: basename of --out)")
    ap.add_argument("--split-frac", type=float, default=0.4, help="initial share of expert units sent out, then tuned from the measured speeds")
    ap.add_argument("--split-max-frac", type=float, default=0.9, help="cap of the share sent out (the Mac keeps capture + prep; 2 GPU workers can take most of the experts)")
    ap.add_argument("--split-hb-max", type=float, default=90.0, help="a worker whose heartbeat file on the ROCm box is older than this (s) counts as down")
    ap.add_argument("--split-overlap", action="store_true", help="pipeline: the Mac captures block N+1 while the workers still finish the tail of block N (needs --fp-prefix; ~10 GB more RAM)")
    ap.add_argument("--split-hcomp", action="store_true", help="ship the LDLQ factor L as a lossless compressed content-addressed blob shared by the jobs with the same factor (tools/hess_wire.py; bit-identical decode; the workers need this tools version)")
    ap.add_argument("--split-hcodec", default="auto", choices=["auto", "zstd", "zlib", "none"], help="codec of --split-hcomp blobs (auto = zstd if the python module `zstandard` is on the Mac, else zlib; a zstd blob needs the module on the workers)")
    ap.add_argument("--split-spool-mb", type=int, default=0, help="cap of the Mac split spool (job files + blobs not yet finished); the prep threads wait above it (0 = unbounded)")
    ap.add_argument("--split-inflight", type=int, default=24, help="max remote units in flight")
    ap.add_argument("--split-late", type=float, default=300.0, help="a remote unit older than this (s) is quantised by the Mac")
    ap.add_argument("--k-mlp", type=float, default=2, help="bits of the dense FFN linears (dense blocks) and, in a MoE block, of the shared-expert / latent-glue linears unless --k-shared is set")
    ap.add_argument("--k-shared", type=float, default=None, help="bits of the shared-expert / latent-glue linears of a MoE block only (a dense block's FFN keeps --k-mlp); default --k-mlp")
    ap.add_argument("--head-bits", type=int, default=6)
    ap.add_argument("--k-expert", type=float, default=2, help="MoE routed experts (every projection of an expert has the same K; a fraction = that share of the experts gets the next K)")
    ap.add_argument("--hessian-weight", choices=["none", "gate", "gate2"], default="none", help="router-affinity weighted routed-expert Hessians (MoEQuant): none = unweighted (default, byte-identical), gate = weight g, gate2 = g^2 (--capture core)")
    ap.add_argument("--route-mass-dir", default=None, help="write per-layer routed token count + gate sum per expert (L<k>.json) here (--capture core); no effect on the pack")
    ap.add_argument("--expert-bits", default=None, help="json file {layer or '*': {expert: K}} (tools/expert_bits_from_census.py): K of single experts, over --k-expert; unlisted experts keep --k-expert")
    ap.add_argument("--search-width", type=float, default=1.0, help="Viterbi beam: share of the 2^(16-K) trellis edges kept per step (1.0 = the full dense search, byte-identical default). EXPERIMENTAL: ~8x fewer transitions at 1/8 for +1-2 %% error, but the Metal beam kernel is slower than the dense one (see tools/conv/SEARCH_WIDTH.md)")
    ap.add_argument("--search-width-cold", type=float, default=None, help="beam share for the experts of --cold-experts only (others keep --search-width)")
    ap.add_argument("--cold-experts", default=None, help="json {layer or '*': [expert, ...]} (tools/conv/cold_experts.py, from --route-mass-dir): the experts --search-width-cold applies to")
    ap.add_argument("--expert-mode", choices=("all", "routed"), default="all", help="expert Hessians from all calibration tokens (default) or from the tokens routed to each expert")
    ap.add_argument("--min-expert-tokens", type=int, default=2048, help="routed mode: an expert with fewer rows is topped up with the scaled all-token Hessian (none: all-token Hessian alone)")
    ap.add_argument("--expert-batch", type=int, default=32, help="all mode: experts per batched gate / up LDLQ")
    ap.add_argument("--force-chunk", type=int, default=256, help="tokens per forced expert call (forced sweep: every token through each forced expert)")
    ap.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float16", help="layer weights / state dtype (adapter-specific)")
    ap.add_argument("--strategy", default=None, help="json {linear name (HF .weight stripped): K}")
    ap.add_argument("--debug-experts", type=int, default=0, help="DRY RUN ONLY: quantise only the first N experts of each group (the pack is not a valid model)")
    ap.add_argument("--start", type=int, default=0, help="layer range: first block of this run (needs --fp-prefix; earlier blocks only run the FP forward unless their state file is already in OUT/ckpt)")
    ap.add_argument("--end", type=int, default=0, help="layer range: end (exclusive) of this run; 0 = last block. A run that stops before the last block writes no pack")
    ap.add_argument("--restart-every", type=int, default=0, help="re-exec this process every N finished blocks (--start <next>, states / shards on disk; needs --fp-prefix): MLX active memory goes back to ~8 GB. 0 = never")
    ap.add_argument("--mem-guard-gb", type=float, default=0.0, help="MLX active GiB limit: 0 = 0.85 x physical RAM, < 0 = off. Between blocks the next block is predicted (active + largest block delta seen) and the process restarts first; inside a block the process restarts at that block before the OS kills it (exit 75 if a fresh process trips it again)")
    ap.add_argument("--skip-experts", action="store_true", help="re-encode only the non-expert tensors (attention, shared experts, latent glue; the head still runs): the routed experts come from --reuse-pack, byte for byte (needs --fp-prefix)")
    ap.add_argument("--expert-key", default="block_sparse_moe.experts.", help="tensor-name infix of the routed experts inside a block (ERNIE default; Qwen: mlp.experts.)")
    ap.add_argument("--reuse-pack", default=None, help="finished pack dir whose routed-expert tensors --skip-experts copies")
    ap.add_argument("--reuse-experts-from", default=None, help="finished pack dir (with conv_report.json): a routed expert whose target K equals the K stored there is copied byte for byte (no Hessian, no Viterbi), the others are quantised; needs --fp-prefix, routed units, no --cache (works with the split workers: reusable units stay on the Mac)")
    ap.add_argument("--layer-resume", action="store_true", help="per-layer resume: a block whose shard verifies against its sidecar is kept (FP forward only), the others are converted")
    ap.add_argument("--merge-from", default="", help="comma list of other --out dirs (or their ckpt): their verified blk / head / final shards are taken before the run; with every block present the pack is assembled")
    ap.add_argument("--assemble-only", action="store_true", help="no conversion: merge shards (--merge-from, or already in OUT/ckpt) and write the pack")
    ap.add_argument("--layers", type=int, default=0, help="only the first N decoder blocks (debug)")
    ap.add_argument("--allow-fp-linears", action="store_true", help="do not stop on linear modules of a class the converter does not hook (quantised / subclassed): they stay as stored")
    ap.add_argument("--capture", choices=("pkg", "core"), default="pkg", help="calibration forward: the old kyojin_mlx.ernie5_5 blocks (pkg) or the verified core/ernie55 graph (core, tools/core_capture.py)")
    ap.add_argument("--no-head", action="store_true")
    ap.add_argument("--bs", type=int, default=8, help="calibration rows per forward batch")
    ap.add_argument("--fp-prefix", action="store_true", help="calibration state advances through the FP block instead of the quantised one (blocks become independent of each other: A/B for pipelining blocks across devices)")
    ap.add_argument("--resume", action="store_true", help="one-shot run: continue after the last finished block of OUT/ckpt (finished shards are verified against their sidecar first)")
    ap.add_argument("--cache", default=None, help="per-block / head result cache dir (implies --fp-prefix): a block whose (layer, K per linear, calibration) key was converted before is loaded, "
                                                  "not re-quantised; also measures the local error per block (attention-only / MLP-only / both quantised, FP input) = the sensitivity the bpw ladder reads")
    ap.add_argument("--head-chunk", type=int, default=16384, help="head columns per LDLQ pass (quantize_big)")
    ap.add_argument("--head-sample-width", type=int, default=1, help="global-scale sample of the head: tiles per diagonal position (3 = exllamav3 rule, 3x the search time for a 0.3 %% different scale, same proxy)")
    ap.add_argument("--shard-output", choices=("auto", "single", "sharded"), default="auto", help="auto: one model.safetensors when the pack is at most --single-max-gib, else shards + index")
    ap.add_argument("--single-max-gib", type=float, default=8.0)
    ap.add_argument("--keep-ckpt", action="store_true", help="keep OUT/ckpt (shards, states) after the pack is written")
    ap.add_argument("--step", choices=("bulk", "quant"), default=None, help="sliced run (tools/conv_sliced_driver.sh): ONE step per process, state on disk. bulk = capture / advance / head input / assembly, "
                                                                          "quant = Viterbi units for --slice-seconds. Exit 11: a quant step is next, 12: a bulk step, 20: finished")
    ap.add_argument("--slice-seconds", type=float, default=45.0, help="quant step: stop starting units after this many seconds (a micro-job is 90 s at most)")
    ap.add_argument("--bulk-device", choices=("gpu", "cpu"), default="gpu", help="sliced run: device of the bulk steps (the Viterbi units always run on the GPU)")
    global _ARGV
    _ARGV = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    assert 0 < a.search_width <= 1 and (a.search_width_cold is None or 0 < a.search_width_cold <= 1), "--search-width(-cold) must be in (0, 1]"
    if a.search_width != 1.0:
        V.CFG["width"] = a.search_width
    if (a.restart_every or a.mem_guard_gb >= 0) and a.step is None and not (a.fp_prefix or a.cache):
        a.restart_every = 0                                                    # restart needs the FP-prefix states; without them the guard only reports
    t_start = time.perf_counter()
    if a.cache:
        a.fp_prefix = True
        assert not a.step, "--cache and the sliced run are separate modes"
        os.makedirs(a.cache, exist_ok=True)
    if a.skip_experts:
        assert a.reuse_pack and a.fp_prefix, "--skip-experts needs --reuse-pack DIR and --fp-prefix"
    a._reuse = None
    if a.reuse_experts_from:
        assert a.fp_prefix and not a.cache and not a.skip_experts, "--reuse-experts-from needs --fp-prefix and excludes --cache / --skip-experts"
        a._reuse = ReusePack(a.reuse_experts_from)
        log(f"reuse-experts-from {a.reuse_experts_from}: {len(a._reuse.shape)} trellis tensors, {len(a._reuse.rows)} rows")
    run = Run(a)
    log(f"src={a.src} rows={run.R} cols={run.C} layers={run.nl} k_attn={a.k_attn} k_mlp={a.k_mlp} k_expert={a.k_expert} head_bits={a.head_bits}" + (f" step={a.step}" if a.step else ""))
    if a.step:
        rc = sliced(run, a.step, t_start)
        log(f"exit {rc}")
        sys.exit(rc)
    run_oneshot(run, t_start)


if __name__ == "__main__":
    main()
