"""KV-format quality gate on MLX, in process on the server's own stepper (server/mlx_engine.stepper_builder): one process per arm, because the
KV format (KYOJIN_TQ) is read when the states are built. The gate a format must pass before it goes in weights/ids/traits SERVING `kv_gate`:
PPL <= +5 % vs fp16 KV, top-1 agreement >= 95 % (teacher forced, same ids), pass key found at the max context.

  dump PACK OUT.npz [--depths 8192,32768] [--score 256] [--passkey N] [--pk-depth 0.25]     arm = the environment (KYOJIN_TQ unset = fp16)
  cmp REF.npz ARM.npz [ARM2.npz ...] [--ppl 0.05] [--top1 0.95]                             one JSON line + PASS / FAIL per arm

dump, per depth d: wikitext-2 test text (--text), its first d tokens prefilled from an empty state (timed -> prefill tok/s), then the next
--score tokens teacher forced one row at a time through the compiled T=1 decode step (timed per step -> decode tok/s = 1 / median step) ->
log-probs [score, V] (fp16) + the true next ids. --passkey N: one filler prompt of ~N tokens with a 6-digit key at --pk-depth, greedy
12 tokens, hit when the key appears. cmp: PPL of the true tokens, top-1 agreement and KL(ref || arm) at every depth; PASS when every depth
passes and the arm's pass key (when dumped) hit.
"""
import argparse, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TEXT = os.path.expanduser("~/work/ref_exl3/wikitext-2-raw/wiki.test.raw")


def verdict(ref: dict, arm: dict, ppl_tol: float = 0.05, top1_min: float = 0.95) -> dict:
    """ref / arm: {depth: (lp [n, V] float, ids [n])} + optional arm["passkey"] bool -> per-depth metrics and the verdict (numpy only)"""
    import numpy as np
    out, ok = {}, True
    for d in sorted(k for k in ref if k != "passkey"):
        if d not in arm:
            continue
        (lr, ids), (la, ids_a) = ref[d], arm[d]
        assert np.array_equal(ids, ids_a), f"depth {d}: the arms scored different ids"
        lr, la = lr.astype(np.float32), la.astype(np.float32)
        # renormalise (stored fp16): log-softmax again so both rows are exact distributions
        lr = lr - np.log(np.exp(lr - lr.max(-1, keepdims=True)).sum(-1, keepdims=True)) - lr.max(-1, keepdims=True)
        la = la - np.log(np.exp(la - la.max(-1, keepdims=True)).sum(-1, keepdims=True)) - la.max(-1, keepdims=True)
        n = np.arange(len(ids))
        ppl_r, ppl_a = float(np.exp(-lr[n, ids].mean())), float(np.exp(-la[n, ids].mean()))
        kl = (np.exp(lr) * (lr - la)).sum(-1)
        top1 = float((lr.argmax(-1) == la.argmax(-1)).mean())
        dppl = ppl_a / ppl_r - 1.0
        good = dppl <= ppl_tol and top1 >= top1_min
        ok &= good
        out[int(d)] = {"ppl_ref": round(ppl_r, 4), "ppl": round(ppl_a, 4), "dppl": round(dppl, 4), "top1": round(top1, 4),
                       "kl_mean": float(f"{kl.mean():.3e}"), "kl_p99": float(f"{np.percentile(kl, 99):.3e}"), "n": int(len(ids)), "pass": bool(good)}
    if not out:
        ok = False
    if "passkey" in arm:
        ok &= bool(arm["passkey"])
    return {"depths": out, "passkey": arm.get("passkey"), "pass": bool(ok)}


def passkey_prompt(tok_len, n_tokens: int, depth: float, seed: int = 0) -> tuple:
    """(prompt text, key): numbered filler lines (tools/ctx_passkey.py format) sized to ~n_tokens with tok_len (text -> token count)"""
    import random
    key = "%06d" % random.Random(seed).randrange(10**6)
    line = lambda i: f"Note {i}: the {['red', 'blue', 'green', 'grey'][i % 4]} box number {i * 7 % 1013} stays in room {i % 97}."
    per = tok_len("\n".join(line(i) for i in range(200))) / 200.0
    lines = max(8, int((n_tokens - 48) / per))

    def build(n):
        body = [line(i) for i in range(n)]
        body[min(n - 1, int(depth * n))] = f"The pass key is {key}. Remember it."
        return "\n".join(body) + "\n\nQuestion: what is the pass key? Answer with the 6 digits only.\nAnswer: The pass key is"
    # the first 200 lines carry short numbers: later lines cost more tokens, so the estimate overshoots (260K asked -> > 270K, past the state's
    # capacity); rescale on the measured count until the prompt is within 1 % under n_tokens
    for _ in range(6):
        got = tok_len(build(lines))
        if got <= n_tokens and got >= 0.99 * n_tokens or lines <= 8:
            break
        lines = max(8, int(lines * (n_tokens - 48) / got))
    while lines > 8 and tok_len(build(lines)) > n_tokens:
        lines = max(8, int(lines * 0.995))
    return build(lines), key


def _logits(r):
    """the logits of a stepper call (steppers with MTP taps return (logits, taps))"""
    return r[0] if isinstance(r, tuple) else r


def dump(a):
    import numpy as np
    import mlx.core as mx
    from kyojin_core.server.mlx_engine import stepper_builder
    from kyojin_core.server.mlx_meta import load_meta, kv_format_notes
    meta = load_meta(a.pack)
    enc = lambda s: list(meta.tokenizer.encode(s))
    depths = [int(x) for x in a.depths.split(",") if x]
    need = max([d + a.score for d in depths] + [a.passkey + 64])
    factory, chunk_of = stepper_builder(meta.model_type)
    chunk = int(chunk_of(need))
    cap = need + max(256, chunk)
    for note in kv_format_notes(cfg=meta.cfg):
        print("WARNING", note, flush=True)
    t0 = time.time()
    st = factory(meta.path, meta.cfg, cap, chunk, log=print)()
    print(f"load {time.time() - t0:.1f}s model_type {meta.model_type} KYOJIN_TQ={os.environ.get('KYOJIN_TQ', '')!r} cap {cap}", flush=True)
    ex = getattr(st, "ex", None)
    g = getattr(ex, "g", None) or getattr(getattr(ex, "p", None), "graph", None)
    if g is not None:
        from kyojin_core.backends import mlx_tq_kv
        _, on, off = mlx_tq_kv.graph_states(g, mlx_tq_kv.tq_config())
        print(f"kv states tq {len(on)} fp16 {len(off)}", flush=True)       # the arm really runs the format it names
    empty = st.snapshot()
    warm = enc("Hello, world. " * 600)[:2 * chunk]                  # two prompt pieces + a few compiled steps: kernels built before any timing
    st.prefill(warm)
    for t in warm[:6]:
        mx.eval(_logits(st.step([t])))
    st.restore(empty)
    res = {"model_type": meta.model_type, "tq": os.environ.get("KYOJIN_TQ", ""), "cap": cap, "cells": {}}
    arrays = {}
    if depths:
        ids_all = enc(open(a.text, errors="replace").read())
        for d in depths:
            assert d + a.score <= len(ids_all), f"text has {len(ids_all)} tokens < {d + a.score}"
            ids, cont = ids_all[:d], ids_all[d:d + a.score]
            st.restore(empty)
            t1 = time.perf_counter()
            last = _logits(st.prefill(ids))
            mx.eval(last)
            pf = d / (time.perf_counter() - t1)
            lps, dts = [], []
            prev = last
            for t in cont:                                            # row i scores cont[i] from the logits before it
                lg = prev.reshape(-1, prev.shape[-1])[-1:].astype(mx.float32)
                lp = (lg - mx.logsumexp(lg, axis=-1, keepdims=True)).astype(mx.float16)
                t2 = time.perf_counter()
                prev = _logits(st.step([t]))
                mx.eval(prev, lp)
                dts.append(time.perf_counter() - t2)
                lps.append(lp)
            lp = np.array(mx.concatenate(lps, 0))
            arrays[f"lp_{d}"], arrays[f"ids_{d}"] = lp, np.array(cont, dtype=np.int64)
            med = float(np.median(dts[4:]))
            res["cells"][d] = {"prefill_tps": round(pf, 1), "decode_tps": round(1.0 / med, 2), "decode_tps_mean": round((len(dts) - 4) / sum(dts[4:]), 2)}
            print(json.dumps({"depth": d, **res["cells"][d]}), flush=True)
    if a.passkey:
        st.restore(empty)
        prompt, key = passkey_prompt(lambda s: len(enc(s)), a.passkey, a.pk_depth)
        ids = enc(prompt)
        t1 = time.perf_counter()
        lg = _logits(st.prefill(ids))
        mx.eval(lg)
        pf = len(ids) / (time.perf_counter() - t1)
        out = []
        for _ in range(12):
            t = int(mx.argmax(lg.reshape(-1, lg.shape[-1])[-1]).item())
            out.append(t)
            lg = _logits(st.step([t]))
        txt = meta.tokenizer.decode(out)
        hit = key in txt.replace(" ", "")
        res["passkey"] = {"tokens": len(ids), "depth": a.pk_depth, "key": key, "reply": txt[:40], "hit": bool(hit), "prefill_tps": round(pf, 1)}
        arrays["passkey"] = np.array(bool(hit))
        print(json.dumps(res["passkey"]), flush=True)
    arrays["meta"] = np.array(json.dumps(res))
    np.savez(a.out, **arrays)
    return 0


def load(path):
    import numpy as np
    z = np.load(path)
    r = {int(k[3:]): (z[k], z["ids_" + k[3:]]) for k in z.files if k.startswith("lp_")}
    if "passkey" in z.files:
        r["passkey"] = bool(z["passkey"])
    return r, json.loads(str(z["meta"]))


def cmp(a):
    ref, rmeta = load(a.ref)
    rc = 0
    for p in a.arms:
        arm, ameta = load(p)
        v = verdict(ref, arm, a.ppl, a.top1)
        sp = {d: {k: round(ameta["cells"][str(d)][k] / rmeta["cells"][str(d)][k], 3) for k in ("prefill_tps", "decode_tps")}
              for d in v["depths"] if str(d) in ameta["cells"] and str(d) in rmeta["cells"]}
        print(json.dumps({"arm": os.path.basename(p), "tq": ameta.get("tq"), **v, "speed_vs_ref": sp, "cells": ameta["cells"], "ref_cells": rmeta["cells"]}), flush=True)
        print("PASS" if v["pass"] else "FAIL", os.path.basename(p), flush=True)
        rc |= 0 if v["pass"] else 2
    return rc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("dump")
    d.add_argument("pack"); d.add_argument("out")
    d.add_argument("--depths", default="8192,32768"); d.add_argument("--score", type=int, default=256)
    d.add_argument("--passkey", type=int, default=0); d.add_argument("--pk-depth", type=float, default=0.25); d.add_argument("--text", default=TEXT)
    c = sub.add_parser("cmp")
    c.add_argument("ref"); c.add_argument("arms", nargs="+")
    c.add_argument("--ppl", type=float, default=0.05); c.add_argument("--top1", type=float, default=0.95)
    a = ap.parse_args()
    return dump(a) if a.mode == "dump" else cmp(a)


if __name__ == "__main__":
    sys.exit(main())
