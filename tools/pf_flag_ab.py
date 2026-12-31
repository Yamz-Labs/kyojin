#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A/B of a per-call prefill flag on ONE model load: chunk wall (T rows at ctx T, min of --reps) and KL of the following decode.
Arm A = env as given, arm B = A + FLAG=VAL (flags read per call). Real text (the repo's markdown, tokenized by the pack tokenizer).
Decode: N steps teacher-forced on arm A's greedy tokens; KL(A||B) per step (the KV / state written by the B prefill is what differs).
--fakeq XB:WB,..  extra arms (int8 dense GEMM design search, KL only): FLAG on, but foreign_pfi8.linear replaced by an mx-ops fake quant with activation
                  blocks XB and weight blocks WB along K (an int or 'k' = whole row), same eligibility (why_not); XB:WB:KMAX = only K <= KMAX.
usage: PYTHONPATH=. python tools/pf_flag_ab.py PACK FLAG VAL [--T 8192] [--N 16] [--reps 2] [--fakeq 128:k,32:128]"""
import argparse, glob, os, sys, time
import numpy as np

os.environ.setdefault("KYOJIN_MAC_SPEC", "0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack"); ap.add_argument("flag"); ap.add_argument("val")
    ap.add_argument("--T", type=int, default=8192); ap.add_argument("--N", type=int, default=16); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--fakeq", default="")
    ap.add_argument("--also", default="", help="extra B arms, ';'-separated 'ENV=V[,ENV=V]' sets added on top of FLAG=VAL (speed + KL each)")
    a = ap.parse_args()
    import mlx.core as mx
    from kyojin_core.engine import state_kinds  # noqa: F401
    from kyojin_core.server.mlx_engine import stepper_builder
    from kyojin_core.server.mlx_meta import load_meta
    from tokenizers import Tokenizer
    meta = load_meta(a.pack)
    tj = os.path.join(meta.path if os.path.isdir(meta.path) else os.path.dirname(meta.path), "tokenizer.json")
    if os.path.isfile(tj):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        text = "\n\n".join(open(f, errors="ignore").read() for f in sorted(glob.glob(os.path.join(root, "**", "*.md"), recursive=True)))
        ids = Tokenizer.from_file(tj).encode(text).ids
    else:                                                    # GGUF-only pack: synthetic ids (stated in the output)
        print("PFAB no tokenizer.json: synthetic ids", flush=True)
        ids = [1000 + (i * 7919) % 30000 for i in range(2 * a.T)]
    assert len(ids) >= 2 * a.T, len(ids)
    ctx_ids, pf_ids = ids[: a.T], ids[a.T: 2 * a.T]
    fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
    s = fac(meta.path, meta.cfg, cap=2 * a.T + a.N + 1024, chunk=a.T)()
    s.prefill(ctx_ids); mx.synchronize()
    snap = s.snapshot()

    def arm(on, teacher=None):
        if on:
            os.environ[a.flag] = a.val
        else:
            os.environ.pop(a.flag, None)
        walls = []
        for _ in range(a.reps):
            s.restore(snap); mx.synchronize(); t0 = time.perf_counter(); s.prefill(pf_ids); mx.synchronize()
            walls.append((time.perf_counter() - t0) * 1e3)
        os.environ.pop(a.flag, None)                 # decode identical in both arms
        rows, t = [], pf_ids[-1]
        toks = []
        for i in range(a.N):
            lg = s.step([t]); lg = lg[0] if isinstance(lg, tuple) else lg
            lg = np.array(mx.array(lg).astype(mx.float32).reshape(-1, lg.shape[-1])[-1])
            rows.append(lg); toks.append(int(lg.argmax()))
            t = teacher[i] if teacher is not None else toks[-1]
        return min(walls), np.stack(rows), toks

    wa, la, ta = arm(False)
    wb, lb, tb = arm(True, teacher=ta)
    wa2, _, _ = arm(False, teacher=ta)

    def lsm(x):
        x = np.nan_to_num(x.astype(np.float64), neginf=-1e30, posinf=1e30); x = x - x.max(-1, keepdims=True)   # masked vocab (-inf) -> 0 mass, no nan
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    pa, pb = lsm(la), lsm(lb)
    kl = (np.exp(pa) * (pa - pb)).sum(-1)
    for extra in [e for e in a.also.split(";") if e]:
        kv = dict(x.split("=", 1) for x in extra.split(","))
        os.environ.update(kv)
        we, le, te = arm(True, teacher=ta)
        for k_ in kv:
            os.environ.pop(k_, None)
        pe = lsm(le); kle = (np.exp(pa) * (pa - pe)).sum(-1)
        print(f"PFAB-ALSO {extra}: {we:.1f} ms ({100 * (min(wa, wa2) / we - 1):+.1f}% speed); KL mean {kle.mean():.3e} max {kle.max():.3e}; "
              f"argmax match {np.mean(np.array(ta) == np.array(te)):.3f}", flush=True)
    if a.fakeq:
        from kyojin_core.ext.mlx import foreign_pfi8 as PI8
        real = PI8.linear

        def q(v, blk):
            n, k = int(v.shape[0]), int(v.shape[1]); b = k if blk == "k" else int(blk)
            v3 = v.astype(mx.float32).reshape(n, k // b, b)
            sc = mx.max(mx.abs(v3), axis=-1, keepdims=True) / 127.0
            sc = mx.where(sc > 0, sc, 1.0)
            return (mx.clip(mx.round(v3 / sc), -127, 127) * sc).reshape(n, k)
        for cfg in a.fakeq.split(","):
            xb, wb_, *kmax = cfg.split(":")
            kmax = int(kmax[0]) if kmax else 1 << 30

            def fake(dev, x2, xb=xb, wb_=wb_, kmax=kmax):
                if PI8.why_not(dev, int(x2.shape[0])) or int(dev.k) > kmax:
                    return None
                full = dev.w if dev.fmt == "dense" else dev.dequant()
                return (q(x2, xb) @ q(full, wb_).T).astype(mx.float16)
            PI8.linear = fake
            _, lf, tf = arm(True, teacher=ta)
            PI8.linear = real
            pf = lsm(lf); klf = (np.exp(pa) * (pa - pf)).sum(-1)
            print(f"PFAB-FAKEQ x{xb}:w{wb_} KL mean {klf.mean():.3e} max {klf.max():.3e}; argmax match {np.mean(np.array(ta) == np.array(tf)):.3f}", flush=True)
    print(f"PFAB {os.path.basename(a.pack.rstrip('/'))} {a.flag}={a.val} T={a.T}: A {wa:.1f} / {wa2:.1f} ms, B {wb:.1f} ms ({100 * (min(wa, wa2) / wb - 1):+.1f}% speed); "
          f"KL mean {kl.mean():.3e} max {kl.max():.3e}; argmax match {np.mean(np.array(ta) == np.array(tb)):.3f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
