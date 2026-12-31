"""Decode-attention micro-bench on real shapes: fp16 static store (glue attn_decode_static for T = 1, split-K attn_static_splitk for verify rows) vs the
packed store (kv/qc_static.attend: quantize-in + split-K over packed KV), per call, each op captured in a CUDA graph of N calls (launch cost out).
Usage: [--hq 24 --hkv 4 --hd 256 --ctx 8192,32768 --rows 1,4 --bits 4,4] [--out OUT.json]"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def timed(fn, n=20, reps=5):
    fn(); fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    best = 1e9
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        best = min(best, e0.elapsed_time(e1) / n)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", type=int, default=24); ap.add_argument("--hkv", type=int, default=4); ap.add_argument("--hd", type=int, default=256)
    ap.add_argument("--ctx", default="8192,32768"); ap.add_argument("--rows", default="1,4"); ap.add_argument("--bits", default="4,4"); ap.add_argument("--out")
    a = ap.parse_args()
    from kyojin_core.kv import qc_static as QC
    from kyojin_core.backends.cuda import glue_triton as G
    kb, vb = [int(x) for x in a.bits.split(",")]
    Hq, Hk, D = a.hq, a.hkv, a.hd
    grp = Hq // Hk
    res = []
    for ctx in [int(x) for x in a.ctx.split(",")]:
        cap = QC.page_cap(ctx + 64)
        K = torch.randn(Hk, cap, D, device="cuda", dtype=torch.half); V = torch.randn_like(K)
        st = {}
        QC.alloc(st, cap, Hk, D, kb, vb, "cuda")
        ext, tp = QC.kernels()
        qk, sk, qv, sv, bt = QC._paged(st)
        seq0 = torch.zeros(1, dtype=torch.int32, device="cuda")
        for s0 in range(0, ctx, 4096):                                     # fill the packed store with the same rows
            T = min(4096, ctx - s0)
            kq = K[:, s0:s0 + T].permute(1, 0, 2).reshape(1, T, Hk, D).contiguous(); vq = V[:, s0:s0 + T].permute(1, 0, 2).reshape(1, T, Hk, D).contiguous()
            seq0.fill_(s0); ext.quant_cache_paged(kq, qk, sk, vq, qv, sv, seq0, bt, QC.PAGE, T)
        torch.cuda.synchronize()
        for R in [int(x) for x in a.rows.split(",")]:
            q = torch.randn(R, Hq * D, device="cuda"); kn = torch.randn(R, Hk * D, device="cuda"); vn = torch.randn_like(kn)
            pos = torch.arange(ctx, ctx + R, device="cuda")
            row = {"ctx": ctx, "rows": R}
            if R == 1:
                row["fp16_glue_ms"] = timed(lambda: G.attn_decode_static(q, kn, vn, pos, K, V, Hq, Hk, D, fold=True))
            qh = q.reshape(R, Hq, D).transpose(0, 1).half()
            qg = qh.reshape(Hk, grp, R, D).permute(0, 2, 1, 3).reshape(Hk, R * grp, D).contiguous()
            row["fp16_splitk_ms"] = timed(lambda: G.attn_static_splitk(qg, K, V, pos, grp, CH=512))
            st["n"] = ctx
            row["packed_ms"] = timed(lambda: QC.attend(st, q, kn, vn, pos, n_head=Hq, n_kv=Hk, head_dim=D))
            qh4 = q.reshape(1, R, Hq, D).half().contiguous(); seq = torch.full((1,), ctx, dtype=torch.int32, device="cuda")
            row["packed_attn_only_ms"] = timed(lambda: tp.paged_attn_triton_decode(qh4, qk, qv, bt, seq, qc=(sk, sv, kb, vb), n_kv_heads=Hk))
            fp16_bytes = 2 * Hk * ctx * D * 2; pk_bytes = ctx * QC.kv_bytes_per_token(Hk, D, kb, vb)
            row["floor_fp16_ms"] = fp16_bytes / 900e9 * 1e3; row["floor_packed_ms"] = pk_bytes / 900e9 * 1e3
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            res.append(row)
        del K, V, st; torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
