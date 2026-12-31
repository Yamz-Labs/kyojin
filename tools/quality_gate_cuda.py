#!/usr/bin/env python3
"""One command: common quality gate on the CUDA graph paths of a pack (arch from <pack>/config.json).
  python tools/quality_gate_cuda.py PACK OUTDIR [--long-tokens 8192] [--cases spec,batch,tq6] [--machine rtx3090] [--model NAME]
make-ref with the plain T=1 graph decode (--repeat 2: its own noise), then `check` of each case against that reference:
  spec   M-row verify graph + random-keep rewind   |  batch  8 sessions through decode_batch  |  tq6  TQ6 static KV (needs ship/qwen-tqkv)
Writes OUTDIR/ref_plain.npz and OUTDIR/<case>.json (verdict, per-group KL / top-1 / limits / noise floor); exit 0 only when every case passes."""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import quality_gate as qg


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("pack"); ap.add_argument("outdir"); ap.add_argument("--long-tokens", type=int, default=8192)
    ap.add_argument("--cases", default="spec,batch"); ap.add_argument("--machine", default="rtx3090"); ap.add_argument("--model", default=None)
    ap.add_argument("--depth", type=int, default=3); ap.add_argument("--rows", type=int, default=8); ap.add_argument("--skip-ref", action="store_true")
    a = ap.parse_args(argv); os.makedirs(a.outdir, exist_ok=True)
    ref = os.path.join(a.outdir, "ref_plain.npz"); model = a.model or os.path.basename(a.pack.rstrip("/")); ad = "quality_gate_adapters:cuda"
    base = f"pack={a.pack}"; t0 = time.time(); worst = 0
    if not a.skip_ref or not os.path.exists(ref):
        qg.main(["make-ref", "--adapter", ad, "--arg", base + " mode=plain kv=fp16", "--out", ref, "--ctx-long", str(a.long_tokens)])
        print("ref done", round(time.time() - t0), "s", flush=True)
    for c in a.cases.split(","):
        arg = {"spec": f"mode=spec depth={a.depth}", "batch": f"mode=batch rows={a.rows}", "tq6": "mode=plain kv=tq6", "plain": "mode=plain"}[c]
        rc = qg.main(["check", "--adapter", ad, "--arg", f"{base} {arg}", "--ref", ref, "--out", os.path.join(a.outdir, c + ".json"), "--model", model, "--machine", a.machine])
        print("case", c, "rc", rc, round(time.time() - t0), "s", flush=True); worst = max(worst, rc)
    print("DONE", flush=True)
    return worst


if __name__ == "__main__":
    sys.exit(main())
