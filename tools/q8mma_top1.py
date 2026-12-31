"""Verify-pass top-1 dump: GraphSpec._pass at R rows over real prompt token windows; writes argmax tokens (compare two runs).
usage: q8mma_top1.py PACK OUT.json [--rows 8] [--ctx 3000] [--wins 48]"""
import argparse, collections, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import spec_round_prof as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("pack"); ap.add_argument("out")
    ap.add_argument("--rows", default="8"); ap.add_argument("--wins", type=int, default=48); ap.add_argument("--ctx", type=int, default=1024); ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.chat import registry
    out = open(a.out + ".log", "w")

    def say(s):
        print(s, flush=True); out.write(s + "\n"); out.flush()
    pk = load_pack(a.pack, "cuda", None)
    fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=getattr(pk, "tok_dir", None) or a.pack)
    enc = lambda s: pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": s}]}).prompt)
    text, q, n = S.corpus(), "\n\nWrite a 300-word story about a lighthouse.", a.ctx * 4
    ids = enc(text[:n] + q)
    while abs(len(ids) - a.ctx) > 64 and n > 100:
        n = int(n * a.ctx / len(ids)); ids = enc(text[:n] + q)
    pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=8192, max_sessions=1)
    if getattr(pk, "spec_head", None) is not None:
        pool.spec_head = pk.spec_head
    sid = pool.open(); gs = pool.decoder(sid)
    if hasattr(gs, "warmup"):
        gs.warmup(enc("Say hello."), extra=2048)
    toks = []
    pool.stream(sid, ids, 6, emit=lambda tt: toks.extend(int(t) for t in tt) or len(toks) >= 4, reserve_ahead=2048)
    p0 = len(ids) + 2
    say(f"ctx {len(ids)} p0 {p0}")
    R = int(a.rows)
    res = []
    for w in range(a.wins):
        o = 50 + w * 37
        tk = [int(x) for x in ids[o:o + R]]
        res.append([int(x) for x in gs._pass(tk, p0)[0]][:R])
    import json; json.dump(res, open(a.out, "w")); say(f"wrote {len(res)} windows")


if __name__ == "__main__":
    main()
