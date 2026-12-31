"""split-K decode attention: cost vs KV capacity at fixed live length, and the live-chunk combine against an fp32 reference.
  splitk_cap.py [--ctx 1024,5120,32768] [--caps live,65536] [--rows 1,4] [--out OUT.json]
cap 'live' = the kv/live.py capacity for ctx + 2048 (what a growing store holds), a number = a fixed-capacity store."""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kvattn_micro import timed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hq", type=int, default=24); ap.add_argument("--hkv", type=int, default=4); ap.add_argument("--hd", type=int, default=256)
    ap.add_argument("--ctx", default="1024,5120,32768"); ap.add_argument("--caps", default="live,65536"); ap.add_argument("--rows", default="1,4"); ap.add_argument("--out")
    a = ap.parse_args()
    from kyojin_core.backends.cuda import glue_triton as G
    from kyojin_core.kv.live import live_cap
    Hq, Hk, D = a.hq, a.hkv, a.hd
    grp = Hq // Hk
    res = []
    for ctx in [int(x) for x in a.ctx.split(",")]:
        for cs in a.caps.split(","):
            cap = live_cap(ctx + 2048) if cs == "live" else int(cs)
            K = torch.randn(Hk, cap, D, device="cuda", dtype=torch.half); V = torch.randn_like(K)
            for R in [int(x) for x in a.rows.split(",")]:
                row = {"ctx": ctx, "cap": cap, "rows": R}
                q = torch.randn(R, Hq * D, device="cuda"); kn = torch.randn(R, Hk * D, device="cuda"); vn = torch.randn_like(kn)
                pos = torch.arange(ctx, ctx + R, device="cuda")
                if R == 1:
                    row["glue_ms"] = timed(lambda: G.attn_decode_static(q, kn, vn, pos, K, V, Hq, Hk, D, fold=True))
                qh = q.reshape(R, Hq, D).transpose(0, 1).half()
                qg = qh.reshape(Hk, grp, R, D).permute(0, 2, 1, 3).reshape(Hk, R * grp, D).contiguous()
                y = G.attn_static_splitk(qg, K, V, pos, grp).float()
                row["splitk_live_ms"] = timed(lambda: G.attn_static_splitk(qg, K, V, pos, grp))
                # exact reference on the live prefix (fp32 math)
                kk, vv = K[:, :ctx + R].float(), V[:, :ctx + R].float()
                s = torch.einsum("hrd,hnd->hrn", qg.float(), kk) * D ** -0.5
                lim = (pos.repeat_interleave(grp)).view(1, -1, 1)
                s = s.masked_fill(torch.arange(ctx + R, device="cuda").view(1, 1, -1) > lim, float("-inf"))
                ex = torch.einsum("hrn,hnd->hrd", s.softmax(-1), vv)
                row["live_vs_fp32_maxabs"] = float((y - ex).abs().max())
                print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                res.append(row)
            del K, V; torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
