# SPDX-License-Identifier: MIT
"""KV-format micro-bench of one decode / verify attention call on the real op path, CUDA-graph replayed (us per layer call, KV write included):
  fp16  = the static fp16 store kernels of the CUDA GQA layer (attn_decode_static at T = 1 and cap <= 64K, attn_static_splitk otherwise)
  qcK   = the packed store (KYOJIN_KV_BITS=K,K, kv/qc_static.py)
  tqK   = the TurboQuant store (KYOJIN_TQ=K:K:4:256, kv/tq_static.attend device path -> torch_kv/tq_attn: the native ext kernels)
Stores are filled with random contents (any bit pattern is a valid TQ / packed row); NL layer states are cycled so the KV never sits in L2.
Usage: python tools/bench_tq_decode.py [--shapes 24x4x256,16x2x256] [--ctx 8192,32768,131072] [--T 1,2,4,8] [--fmt fp16,qc4,tq4,tq5,tq6] [--nl 4]"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch  # noqa: E402


def _fill(t):
    if t.dtype == torch.int32:
        t.copy_(torch.randint(-2**31, 2**31 - 1, t.shape, dtype=torch.int32, device=t.device))
    elif t.dtype in (torch.float16, torch.bfloat16, torch.float32):
        if t.dim() >= 3 and t.shape[-1] >= 32:                          # fp16 rows (K / V, sink, ring)
            t.normal_()
        else:                                                           # per-row / per-group scales
            t.uniform_(0.05, 0.25)


def make(fmt, L, T, hq, hk, D, dev):
    """-> (state, call(q, kn, vn, pos)) for one layer"""
    cap = L + 256
    st = {}
    if fmt == "fp16":
        from kyojin_core.backends.triton_gqa import attn_decode_static, attn_static_splitk
        st["kk"] = torch.randn(hk, cap, D, dtype=torch.half, device=dev)
        st["vv"] = torch.randn_like(st["kk"])
        grp = hq // hk

        def call(q, kn, vn, pos):
            K, V = st["kk"], st["vv"]
            if T == 1 and cap <= 65536:
                return attn_decode_static(q, kn, vn, pos, K, V, hq, hk, D, fold=True)
            K.index_copy_(1, pos, kn.reshape(T, hk, D).transpose(0, 1).half())
            V.index_copy_(1, pos, vn.reshape(T, hk, D).transpose(0, 1).half())
            qg = q.reshape(T, hk, grp, D).permute(1, 0, 2, 3).reshape(hk, T * grp, D).half()
            return attn_static_splitk(qg, K, V, pos, grp, CH=512)
        return st, call
    b = int(fmt[-1])
    if fmt.startswith("qc"):
        from kyojin_core.kv import qc_static as QC
        QC.alloc(st, cap, hk, D, b, b, dev)
        for k, t in list(st.items()):
            if torch.is_tensor(t):
                _fill(t)

        def call(q, kn, vn, pos):
            return QC.attend(st, q, kn, vn, pos[:1], n_head=hq, n_kv=hk, head_dim=D)
        return st, call
    from kyojin_core.kv import tq_static as TQ
    TQ.alloc(st, cap, hk, D, (b, b, 4, 256), dev)
    for k, t in list(st.items()):
        if torch.is_tensor(t):
            _fill(t)
    st["n"] = st["tq_hi"] = L - T

    def call(q, kn, vn, pos):
        return TQ.attend(st, q, kn, vn, L - T, n_head=hq, n_kv=hk, head_dim=D, op=None, pos=pos)
    return st, call


def bench(fmt, L, T, hq, hk, D, nl, reps, dev):
    layers = [make(fmt, L, T, hq, hk, D, dev) for _ in range(nl)]
    q = torch.randn(T, hq * D, device=dev) * 0.5
    kn = torch.randn(T, hk * D, device=dev)
    vn = torch.randn(T, hk * D, device=dev)
    pos = torch.arange(L - T, L, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            for _, f in layers:
                f(q, kn, vn, pos)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        outs = [f(q, kn, vn, pos) for _, f in layers]
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    us = a.elapsed_time(e) * 1000 / reps / nl
    ok = all(torch.isfinite(o.float()).all().item() for o in outs)
    del g, layers, outs
    torch.cuda.empty_cache()
    return us, ok


def kv_bytes(fmt, L, hk, D):
    """bytes read per layer call (K + V of L rows)"""
    if fmt == "fp16":
        return 2 * hk * L * D * 2
    b = int(fmt[-1])
    if fmt.startswith("qc"):
        return 2 * hk * L * (D * b // 8 + D // 32 * 2)
    return 2 * hk * L * (D * b // 8 + 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="24x4x256,16x2x256,24x8x128")
    ap.add_argument("--ctx", default="8192,32768,131072")
    ap.add_argument("--T", default="1,2,4,8")
    ap.add_argument("--fmt", default="fp16,qc4,tq4")
    ap.add_argument("--nl", type=int, default=4)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--bw", type=float, default=882.0, help="measured read GB/s (ideal us = bytes / bw)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.manual_seed(0)
    for sh in a.shapes.split(","):
        hq, hk, D = (int(x) for x in sh.split("x"))
        for L in (int(x) for x in a.ctx.split(",")):
            for T in (int(x) for x in a.T.split(",")):
                row = dict(shape=sh, L=L, T=T)
                for fmt in a.fmt.split(","):
                    try:
                        us, ok = bench(fmt, L, T, hq, hk, D, a.nl, a.reps, dev)
                        row[fmt] = round(us, 1)
                        row[fmt + "_bw%"] = round(100 * kv_bytes(fmt, L, hk, D) / 1e3 / a.bw / us, 1)
                        if not ok:
                            row[fmt + "_nan"] = True
                    except Exception as ex:                       # noqa: BLE001
                        row[fmt] = f"ERR {type(ex).__name__}: {str(ex)[:120]}"
                        torch.cuda.empty_cache()
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
