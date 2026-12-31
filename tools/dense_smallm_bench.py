"""Small-M (1..16) dense GEMV microbench on the real Qwen4 shapes: current dense_gemv vs split-K multi-row kernel (weights rotate over a pool so they stream from DRAM).
usage: dense_smallm_bench.py [--ms 1,2,4,8,16] [--pool 48]"""
import argparse, itertools, os, sys
import torch, triton
import triton.language as tl
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.backends import fastops_triton as F


@triton.jit
def _mtsk_k(x_ptr, w_ptr, p_ptr, N, K, K_CHUNK, TN, T: tl.constexpr, TP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    k_start = pid_s * K_CHUNK
    k_end = tl.minimum(k_start + K_CHUNK, K)
    rows = tl.arange(0, TP)
    acc = tl.zeros((TP, BLOCK_N), dtype=tl.float32)
    w_base = w_ptr + offs_n.to(tl.int64)[:, None] * K
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < k_end
        wv = tl.load(w_base + offs_k[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0).to(tl.float32)
        for t in tl.static_range(T):
            xv = tl.load(x_ptr + t * K + offs_k, mask=mk, other=0.0).to(tl.float32)
            part = tl.sum(wv * xv[None, :], axis=1)
            acc = tl.where(rows[:, None] == t, acc + part[None, :], acc)
    tl.store(p_ptr + pid_s.to(tl.int64) * TN + rows.to(tl.int64)[:, None] * N + offs_n[None, :], acc, mask=(rows[:, None] < T) & mask_n[None, :])


@triton.jit
def _dot_k(x_ptr, w_ptr, p_ptr, N, K, K_CHUNK, TN, T: tl.constexpr, MP: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """split-K, M padded to MP (>=16) rows, tl.dot on fp16 inputs (matrix cores), fp32 accumulate"""
    pid_n = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    rows = tl.arange(0, MP)
    k_start = pid_s * K_CHUNK
    k_end = tl.minimum(k_start + K_CHUNK, K)
    acc = tl.zeros((MP, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < k_end
        xv = tl.load(x_ptr + rows[:, None] * K + offs_k[None, :], mask=(rows[:, None] < T) & mk[None, :], other=0.0).to(tl.float16)
        wv = tl.load(w_ptr + offs_n.to(tl.int64)[None, :] * K + offs_k[:, None], mask=mask_n[None, :] & mk[:, None], other=0.0).to(tl.float16)
        acc = tl.dot(xv, wv, acc)
    tl.store(p_ptr + pid_s.to(tl.int64) * TN + rows.to(tl.int64)[:, None] * N + offs_n[None, :], acc, mask=(rows[:, None] < T) & mask_n[None, :])


def run(kind, x, w, bn, bk, split, nw):
    T, K = x.shape
    N = w.shape[0]
    kc = ((triton.cdiv(K, split) + bk - 1) // bk) * bk
    split = triton.cdiv(K, kc)
    part = torch.empty((split, T, N), dtype=torch.float32, device=w.device)
    if kind == "mtsk":
        _mtsk_k[(triton.cdiv(N, bn), split)](x, w, part, N, K, kc, T * N, T=T, TP=triton.next_power_of_2(T), BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)
    else:
        _dot_k[(triton.cdiv(N, bn), split)](x, w, part, N, K, kc, T * N, T=T, MP=max(16, triton.next_power_of_2(T)), BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)
    y = torch.empty((T, N), dtype=torch.float16, device=w.device)
    F._dense_gemv_red_k[(triton.cdiv(T * N, 256),)](part, w, y, T * N, N, SPLIT=split, HAS_BIAS=False, BLOCK=256, num_warps=1)
    return y


def timeit(fn, pool, iters=None):
    """per-call us with the pool's calls captured in one graph (no host launch cost), replayed 5x"""
    n = len(pool)
    for i in range(3):
        fn(pool[i % n])
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(n):
            fn(pool[i])
    g.replay(); torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(5):
        g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / (5 * n) * 1000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ms", default="1,2,4,8,16"); ap.add_argument("--pool", type=int, default=48)
    ap.add_argument("--shapes", default="256x8192:f16,4x8192:f32,512x2048:f32,32x2048:f32,256x2048:f32")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(0)
    for sh in a.shapes.split(","):
        nk, dt = sh.split(":"); N, K = map(int, nk.split("x")); dtype = torch.float16 if dt == "f16" else torch.float32
        pool = [(torch.randn(N, K, device="cuda", dtype=dtype) * 0.05) for _ in range(a.pool)]
        for M in map(int, a.ms.split(",")):
            x = torch.randn(M, K, device="cuda", dtype=dtype)
            ref = x.float() @ pool[0].float().T
            cur = timeit(lambda w: F.dense_gemv(x, w), pool) if M <= 8 else float("nan")
            res = []
            kinds = ["mtsk", "dot"] if M <= 16 else []
            for kind in kinds:
                best = None
                grid = itertools.product((1, 2, 4, 8, 16) if kind == "mtsk" else (16, 32, 64), (128, 256, 512), (1, 2, 4, 8, 16, 32), (1, 2, 4)) if a.sweep else [(4, 256, 8, 4)] if kind == "mtsk" else [(32, 128, 8, 4)]
                for bn, bk, sp, nw in grid:
                    if kind == "mtsk" and M > 8:
                        continue
                    try:
                        us = timeit(lambda w: run(kind, x, w, bn, bk, sp, nw), pool)
                        err = (run(kind, x, pool[0], bn, bk, sp, nw).float() - ref).abs().max().item() / ref.abs().max().item()
                    except Exception as ex:
                        continue
                    if best is None or us < best[0]:
                        best = (us, bn, bk, sp, nw, err)
                if best:
                    res.append("%s %.1fus (bn%d bk%d sp%d nw%d relerr %.1e)" % ((kind,) + best))
            print("N=%d K=%d %s M=%d | cur %.1fus | %s" % (N, K, dt, M, cur, " | ".join(res)), flush=True)


main()
