"""Qwen3.8 27B EXL3 CUDA: speculative decode on text classes (prose / code / code EDIT / tool-call JSON / summarisation with quotes; edit + tool also at ~8K ctx).
Modes per prompt (greedy, N new tokens, one executor per mode, identity vs plain):
  plain    T = 1 CUDA graph decode
  mtp      the pack's MTP head, depth 3 (trunk default)
  ngram    prompt lookup only, trunk CopyDrafter (ngrams 3,2), depth 4
  ngram7   prompt lookup only, LookupMixDrafter without head (ngrams 4,3, depth 7)
  mix      MTP head + prompt lookup (LookupMixDrafter), long bucket 8 rows
Usage: PACK [N=256] [OUT.json] [MODES=plain,mtp,ngram,ngram7,mix] [CLASSES=prose,code,edit,tool,summ,edit_long,tool_long] [LONG_TOKENS=8000]"""
import gc, json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "decensor")); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from kyojin_core.graph.exec import Executor
from kyojin_core.spec.graph_spec import GraphSpec, PlainDecode
from kyojin_core.spec.drafters import CopyDrafter
from kyojin_core.spec.lookup_mix import LookupMixDrafter
from kyojin_core.spec.state_iface import reset_states
from kyojin_core.spec.heads.mtp_gqa import pack_mtp_drafter, with_taps
import kyojin_core.backends.cuda.blocks_exl3_gdn_kda  # noqa: F401 (registers the state kinds)
import adapters
import spec_text_prompts

a = sys.argv
pack, N = a[1], int(a[2]) if len(a) > 2 else 256
OUT = a[3] if len(a) > 3 else None
MODES = (a[4] if len(a) > 4 else "plain,mtp,ngram,ngram7,mix").split(",")
CLASSES = (a[5] if len(a) > 5 else "prose,code,edit,tool,summ,edit_long,tool_long").split(",")
LONGT = int(a[6]) if len(a) > 6 else 8000
M = adapters.load("qwen38", pack, "cuda"); dev = "cuda"
EOS = set(M.eos)
chat = lambda c: M.chat_ids([{"role": "user", "content": c}], False)
P = spec_text_prompts.build(os.path.join(HERE, ".."), lambda t: len(chat(t)), LONGT)
ITEMS = [(c, n, chat(q)) for c in CLASSES for n, q in P.get(c, [])]
NEED = max(len(i) for _, _, i in ITEMS) + N + 16
res = {"n": N, "modes": MODES, "ctx": {f"{c}/{n}": len(i) for c, n, i in ITEMS}, "prompts": {}, "replay_ms": {}}


def dump():
    if OUT:
        json.dump(res, open(OUT, "w"))


def first_diff(x, y):
    return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))


def new_ex(taps=False):
    return Executor(with_taps(M.graph) if taps else M.graph, M.backend, M.weights, M.new_state)


def new_dec(mode):
    if mode == "plain":
        ex = new_ex(); return ex, PlainDecode(ex, graph=True)
    if mode == "ngram":
        ex = new_ex(); return ex, GraphSpec(ex, CopyDrafter(), [], depth=4, graph=True)
    if mode == "ngram7":
        ex = new_ex(); dr = LookupMixDrafter(None, max_depth=7); return ex, GraphSpec(ex, dr, [], depth=dr.depth, graph=True)
    ex = new_ex(True)
    head = pack_mtp_drafter(M.graph, M.backend, M.weights, depth=3, graph_mode=True)
    assert head is not None, "pack has no MTP head"
    dr = head if mode == "mtp" else LookupMixDrafter(head, max_depth=int(os.environ.get("MIX_DEPTH", "7")))
    return ex, GraphSpec(ex, dr, list(head.tap_names), depth=dr.depth, graph=True)


def quality(ex, ids, y):
    """teacher-forced plain pass over prompt + output: top-1 agreement with the plain argmax and the mean logit margin of the output tokens"""
    reset_states(ex.state)
    full = list(ids) + list(y[:-1]); keep = []
    for c0 in range(0, len(full), 2048):
        o = ex.run(tokens=torch.as_tensor(full[c0:c0 + 2048], dtype=torch.long, device=dev), pos=torch.arange(c0, min(len(full), c0 + 2048), device=dev), head_rows="all")["logits"]
        o = o.reshape(-1, o.shape[-1]); lo = max(0, len(ids) - 1 - c0)
        if lo < o.shape[0]:
            keep.append(o[lo:].float())
    lg = torch.cat(keep); yt = torch.as_tensor(y, device=dev)
    reset_states(ex.state)
    return {"top1": (lg.argmax(-1) == yt).float().mean().item(), "margin": (lg.max(-1).values - lg.gather(-1, yt[:, None])[:, 0]).mean().item()}


from kyojin_core.backends.cuda.graph_decode import reserve
warm = chat("Hello there, how are you today?")
plain_out = {}
exq = None
for mode in MODES:
    ex, dec = new_dec(mode)
    spec = isinstance(dec, GraphSpec)
    w = (lambda: dec.warmup(warm)) if spec else (lambda: dec.generate(warm, 12))
    w(); reserve(ex, NEED)
    if hasattr(getattr(dec, "dr", None), "reserve"):
        dec.dr.reserve(NEED + 16)
    c = w()
    if spec:
        res["replay_ms"][mode] = {str(k): 1000 * v for k, v in c.items()}
        print("REPLAY ms", mode, res["replay_ms"][mode], flush=True)
    for cls, name, ids in ITEMS:
        a0, d0, r0, v0, t0 = (dec.acc, dec.drafted, dec.rounds, dec.vrounds, dec.t_decode) if spec else (0, 0, 0, 0, dec.t_decode)
        lk0 = getattr(getattr(dec, "dr", None), "n_lookup", 0)
        y = dec.generate(ids, N, EOS); dt = dec.t_decode - t0
        r = {"n": len(y), "tps": (len(y) - 1) / dt}
        if spec:
            vr = dec.vrounds - v0
            r.update(accepted=dec.acc - a0, drafted=dec.drafted - d0, rounds=dec.rounds - r0, verify_rounds=vr,
                     accept_rate=(dec.acc - a0) / max(1, dec.drafted - d0), tok_per_verify=((dec.acc - a0) + vr) / max(1, vr), tok_per_round=(len(y) - 1) / max(1, dec.rounds - r0),
                     lookup_rounds=getattr(dec.dr, "n_lookup", 0) - lk0)
        if mode == "plain":
            plain_out[(cls, name)] = y
            exq = ex
        else:
            x = plain_out.get((cls, name))
            if x is not None:
                r["same"] = x == y; r["first_diff"] = first_diff(x, y)
                if not r["same"] and exq is not None:
                    r["quality"] = quality(exq, ids, y)
        res["prompts"].setdefault(f"{cls}/{name}", {})[mode] = r
        print("ITEM", cls, name, mode, r, flush=True); dump()
    if mode != "plain":
        del dec, ex; gc.collect(); torch.cuda.empty_cache()

# per-class aggregates (time-weighted tok/s)
agg = {}
for key, per in res["prompts"].items():
    cls = key.split("/")[0]
    for mode, r in per.items():
        g = agg.setdefault(cls, {}).setdefault(mode, {"tok": 0, "t": 0.0, "acc": 0, "dr": 0, "vr": 0, "same": 0, "of": 0, "lk": 0, "rounds": 0})
        g["tok"] += r["n"] - 1; g["t"] += (r["n"] - 1) / r["tps"]
        g["acc"] += r.get("accepted", 0); g["dr"] += r.get("drafted", 0); g["vr"] += r.get("verify_rounds", 0); g["lk"] += r.get("lookup_rounds", 0); g["rounds"] += r.get("rounds", 0)
        g["same"] += int(r.get("same", mode == "plain")); g["of"] += 1
res["agg"] = {c: {m: {"tps": g["tok"] / g["t"], "accept": g["acc"] / max(1, g["dr"]), "tok_per_verify": (g["acc"] + g["vr"]) / max(1, g["vr"]), "tok_per_round": g["tok"] / max(1, g["rounds"]),
                       "lookup_rounds": g["lk"], "identical": f"{g['same']}/{g['of']}"} for m, g in ms.items()} for c, ms in agg.items()}
for c, ms in res["agg"].items():
    for m, v in ms.items():
        print("AGG", c, m, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()}, flush=True)
dump(); print("DONE", flush=True)
