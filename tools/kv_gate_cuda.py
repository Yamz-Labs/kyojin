"""KV-format quality gate on CUDA / ROCm, in process on the served session pool (server/batch_engine.BatchGraphEngine, CUDA-graph decode): the
same dump format, metrics and verdict as tools/kv_gate_mlx.py (PPL <= +5 % vs fp16 KV, top-1 >= 95 % teacher forced, pass key at max context).
One process per arm, the KV format is read when the states are built:

  arm fp16 : KYOJIN_TQ / KYOJIN_KV_BITS unset         arm qcK : KYOJIN_KV_BITS=K,K         arm tqK : KYOJIN_TQ=K:K:4:256

  dump PACK OUT.npz [--depths 8192,32768] [--score 256] [--passkey N] [--pk-depth 0.25] [--ctx C]
  cmp REF.npz ARM.npz [ARM2.npz ...] [--ppl 0.05] [--top1 0.95]          (tools/kv_gate_mlx.py cmp)
"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tools.kv_gate_mlx import TEXT, cmp, passkey_prompt  # noqa: E402


def kv_arm() -> str:
    tq, qc = os.environ.get("KYOJIN_TQ", "").strip(), os.environ.get("KYOJIN_KV_BITS", "").strip()
    if tq and tq.lower() not in ("0", "off"):
        return "tq" + tq.split(":")[0]
    if qc and qc.lower() not in ("0", "off", "16"):
        return "qc" + qc.split(",")[0]
    return "fp16"


def kv_states(pool, sid) -> dict:
    """count of the attention states per store (the arm really runs the format it names)"""
    n = {"tq": 0, "qc": 0, "fp16": 0}
    ex = pool.sess[sid]["ex"]
    for st in (getattr(ex, "state", None) or {}).values():
        if not isinstance(st, dict):
            continue
        if "tq_kw" in st:
            n["tq"] += 1
        elif "kk" in st:
            n["qc"] += 1
        elif "k" in st or "kc" in st:
            n["fp16"] += 1
    return n


def dump(a):
    import numpy as np
    import torch
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from kyojin_core.server.graph_engine import load_pack
    depths = [int(x) for x in a.depths.split(",") if x]
    t0 = time.time()
    pk = load_pack(a.pack, "cuda", None)
    enc = lambda s: list(pk.tokenizer.encode(s))
    pk_ids = key = None
    if a.passkey:                                                     # the prompt first: the pool is sized from its real token count
        prompt, key = passkey_prompt(lambda s: len(enc(s)), a.passkey, a.pk_depth)
        pk_ids = enc(prompt)
    need = max([d + a.score for d in depths] + [len(pk_ids) + 16 if pk_ids else 0])
    ctx = max(a.ctx, need + 256)
    eng = BatchGraphEngine.from_pack(pk, ctx, slots=1)
    pool = eng.pool
    pool.close(eng.sid)
    arm = kv_arm()
    print(f"load {time.time() - t0:.1f}s arm {arm} ctx {ctx}", flush=True)
    sid = pool.open()
    warm = enc("Hello, world. " * 600)[:1024]                        # kernels built and graphs captured before any timing
    pool.prefill(sid, warm)
    for t in warm[:6]:
        pool.decode_batch({sid: t})
    print("kv states", json.dumps(kv_states(pool, sid)), flush=True)
    pool.close(sid)
    res = {"arm": arm, "tq": os.environ.get("KYOJIN_TQ", ""), "kv_bits": os.environ.get("KYOJIN_KV_BITS", ""), "cap": ctx, "cells": {}}
    arrays = {}

    def lsm(lg):
        lg = lg.float().reshape(-1, lg.shape[-1])[-1]
        return torch.log_softmax(lg, -1).half().cpu().numpy()

    if depths:
        ids_all = enc(open(a.text, errors="replace").read())
        for d in depths:
            assert d + a.score <= len(ids_all), f"text has {len(ids_all)} tokens < {d + a.score}"
            ids, cont = ids_all[:d], ids_all[d:d + a.score]
            sid = pool.open()
            try:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                prev = pool.prefill(sid, ids)
                torch.cuda.synchronize()
                pf = d / (time.perf_counter() - t1)
                lps, dts = [], []
                for t in cont:                                        # row i scores cont[i] from the logits before it
                    lps.append(lsm(prev))
                    t2 = time.perf_counter()
                    prev = pool.decode_batch({sid: t})[sid]
                    torch.cuda.synchronize()
                    dts.append(time.perf_counter() - t2)
            finally:
                pool.close(sid)
            arrays[f"lp_{d}"], arrays[f"ids_{d}"] = np.stack(lps), np.array(cont, dtype=np.int64)
            med = float(np.median(dts[4:]))
            res["cells"][d] = {"prefill_tps": round(pf, 1), "decode_tps": round(1.0 / med, 2), "decode_tps_mean": round((len(dts) - 4) / sum(dts[4:]), 2)}
            print(json.dumps({"depth": d, **res["cells"][d]}), flush=True)
    arrays["meta"] = np.array(json.dumps(res))
    np.savez(a.out, **arrays)                                         # the depth cells survive a passkey failure (OOM at max context)
    if a.passkey:
        ids = pk_ids
        sid = pool.open()
        try:
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            lg = pool.prefill(sid, ids)
            torch.cuda.synchronize()
            pf = len(ids) / (time.perf_counter() - t1)
            out = []
            for _ in range(12):
                t = int(lg.float().reshape(-1, lg.shape[-1])[-1].argmax())
                out.append(t)
                lg = pool.decode_batch({sid: t})[sid]
        finally:
            pool.close(sid)
        txt = pk.tokenizer.decode(out)
        hit = key in txt.replace(" ", "")
        res["passkey"] = {"tokens": len(ids), "depth": a.pk_depth, "key": key, "reply": txt[:40], "hit": bool(hit), "prefill_tps": round(pf, 1)}
        arrays["passkey"] = np.array(bool(hit))
        print(json.dumps(res["passkey"]), flush=True)
    res["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    arrays["meta"] = np.array(json.dumps(res))
    np.savez(a.out, **arrays)
    print("DUMP", a.out, json.dumps({"peak_gib": res["peak_gib"]}), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dump")
    d.add_argument("pack"); d.add_argument("out")
    d.add_argument("--depths", default="8192,32768"); d.add_argument("--score", type=int, default=256)
    d.add_argument("--passkey", type=int, default=0); d.add_argument("--pk-depth", type=float, default=0.25); d.add_argument("--text", default=TEXT)
    d.add_argument("--ctx", type=int, default=0)
    c = sub.add_parser("cmp")
    c.add_argument("ref"); c.add_argument("arms", nargs="+")
    c.add_argument("--ppl", type=float, default=0.05); c.add_argument("--top1", type=float, default=0.95)
    a = ap.parse_args()
    return dump(a) if a.mode == "dump" else cmp(a)


if __name__ == "__main__":
    sys.exit(main())
