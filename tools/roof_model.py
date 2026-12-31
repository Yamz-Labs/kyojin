#!/usr/bin/env python3
"""roof_model: exact per-token bytes and FLOPs of a served model, from its decode graph and its pack headers (CPU only, no weight loaded).

    python3 tools/roof_model.py --model PATH --machine strix|rtx|mac [--ctx 8192] [--kv-fmt bf16] [--rows 4] [--tau 2.6]
                                [--measured-dec TOK_S] [--measured-pf TOK_S] [--json]

Plain decode (1 user): bytes/token = every weight each graph node reads (a looped layer counts once per pass; MoE experts top_k/E of the
stacked tensor; the embedding table one row) + the KV read at --ctx + fixed recurrent/window state. Ceiling tok/s = BW / bytes. A measured
decode above that ceiling is reported as an invariant violation (the byte count or the BW figure is wrong), never as > 100 %.
Spec decode: one verify round of R rows reads the weights once, the union of experts the R rows route to (expected E * (1 - (1 - k/E)^R)),
and the KV; ceiling tok/s = tau * BW / bytes_round with tau the MEASURED mean accepted tokens per round (no tau, no spec ceiling).
Prefill: FLOPs/token = 2 * logical weight elements read (same sharing rules, no embedding) + attention 4 * heads * head_dim * span per
full-attention layer (span = ctx/2, min(window, ctx/2) for sliding layers); ceiling tok/s = peak FLOPS / FLOPs. Standard library + kyojin_core.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

# memory bandwidth (bytes/s) and dense fp16 peak (FLOP/s); vendor figures, override with --bw / --peak
MACHINES = {
    "strix": dict(bw=256e9, peak=59.4e12, src="Radeon 8060S gfx1151: LPDDR5X-8000 x 256-bit 256 GB/s; 59.4 TFLOPS fp16 WMMA dense"),
    "rtx": dict(bw=936e9, peak=142e12, src="RTX 3090: 936 GB/s GDDR6X; 142 TFLOPS fp16 tensor with fp16 accumulate (V2 cutlass s16816 GEMMs)"),
    "mac": dict(bw=1066e9, peak=None, src="M5 Ultra: 1066 GB/s unified; fp16 peak: pass --peak"),
}


def load_config(path: str):
    """-> (engine config dict, HF config dict or None). The graph is built from the engine's own builder config (add.wire.builder_config,
    GGUF metadata included); the KV layout needs the HF config (config.json next to the weights, or the V1 GGUF map when the family opts in)."""
    from kyojin_core.add.source import detect_format, read_config
    from kyojin_core.add.wire import builder_config
    rc = read_config(path, detect_format(path))
    d = path if os.path.isdir(path) else os.path.dirname(path)
    p = os.path.join(d, "config.json")
    hf = json.load(open(p)) if os.path.exists(p) else None
    if hf is None and rc.get("format") == "gguf":
        try:
            from kyojin_core.weights import gguf_foreign as GX
            hf = GX.hf_config(path)
        except Exception:
            hf = None
    return rc, hf


def get_tensor(ws, name: str):
    """(nbytes, shape, fmt, native) of a canonical weight; a stacked expert weight missing as such is summed over its per-expert
    tensors (EXL3 packs store experts one by one: <prefix>.experts.<e>.<rest>). None when absent."""
    try:
        t = ws.get(name)
        return int(t.nbytes), tuple(t.shape), str(t.fmt), str(t.native)
    except KeyError:
        pass
    for part, whole, first in ((".k_b.", ".kv_b.", True), (".v_b.", ".kv_b.", False)):    # MLA absorbed k_b / v_b = halves of kv_b
        if part in name:
            try:
                t = ws.get(name.replace(part, whole))
            except KeyError:
                break
            return (int(t.nbytes) if first else 0), tuple(t.shape), str(t.fmt), str(t.native)
    pre, sep, rest = name.partition(".experts.")
    if not sep:
        return None
    nb, e, one = 0, 0, None
    while True:
        try:
            t = ws.get(f"{pre}.experts.{e}.{rest}")
        except KeyError:
            break
        nb, e, one = nb + int(t.nbytes), e + 1, one or t
    if not e:
        return None
    return nb, (e,) + tuple(one.shape), str(one.fmt), str(one.native)


def _elems(shape) -> int:
    return math.prod(int(x) for x in shape) if shape else 0


PACKED_INT = ("u8", "i8", "u32", "i32")


def logical_elems(fmt: str, native: str, shape) -> tuple:
    """(logical element count, known). Tensor.shape is logical for GGUF / EXL3 / float safetensors; a compressed-tensors FP4 matrix
    (native name *weight_packed, u8) stores 2 values per byte along the input dim. Any other packed integer matrix is not guessed."""
    n = _elems(shape)
    if fmt in PACKED_INT and len(shape) >= 2:
        if native.endswith("weight_packed") and fmt == "u8":
            return 2 * n, True
        return n, False
    return n, True


def account(graph, tensors, rows: int = 1):
    """-> dict of byte and FLOP sums over the decode graph. tensors: name -> (nbytes, shape, fmt, native) or None when missing."""
    out: dict = dict(weight_bytes=0.0, weight_bytes_round=0.0, flop_weights=0.0, expert_bytes=0.0, missing=[], nodes=0,
                     flop_unknown_pack=[], lookup=[])
    top_k = {}
    for n in graph.nodes:
        if n.block == "moe_route":
            top_k[n.id.split(".")[0]] = int(n.params.get("top_k") or 0)
    for n in graph.nodes:
        if not n.weights:
            continue
        out["nodes"] += 1
        for key, w in sorted(set(n.weights.items())):
            if key == "table" and n.block != "embed":        # lookup table (n-gram / engram): a few rows gathered per token, pread
                out["lookup"].append(w)
                continue
            t = tensors.get(w)
            if t is None:
                if key.endswith("scale"):                   # optional scale input (None when the pack stores its scales another way)
                    continue
                out["missing"].append(w)
                continue
            nbytes, shape, fmt, native = t
            share, share_r, flops = 1.0, 1.0, True
            if n.block == "embed":
                share = share_r = 1.0 / max(1, int(shape[0])) if len(shape) >= 2 else 1.0
                flops = False
            elif n.block == "moe_experts" and len(shape) >= 3:
                E = int(shape[0])
                k = top_k.get(n.id.split(".")[0]) or next(iter(top_k.values()), 0)
                if k <= 0:
                    raise ValueError(f"{n.id}: no top_k for stacked experts {w}")
                share = k / E
                share_r = 1.0 - (1.0 - k / E) ** rows
                out["expert_bytes"] += nbytes * share
            out["weight_bytes"] += nbytes * share
            out["weight_bytes_round"] += nbytes * share_r
            if flops and len(shape) >= 2:
                el, known = logical_elems(fmt, native, shape)
                out["flop_weights"] += 2.0 * el * share
                if not known:
                    out["flop_unknown_pack"].append(w)
    return out


def attn_flops_per_token(mc, ctx: int) -> float:
    f = 0.0
    for ly in mc.layers:
        a = ly.attn
        if a.kind.startswith("linear") or not a.n_heads:
            continue
        span = ctx / 2.0 if not a.window else min(float(a.window), ctx / 2.0)
        hd = (a.kv_lora + a.rope_dim) if a.kind in ("mla", "sparse_dsa") else a.head_dim
        if a.index_topk:
            span = min(span, float(a.index_topk))
        f += 4.0 * a.n_heads * hd * span
    return f


def kv_elem_bytes(fmt: str):
    """bytes per KV element: config.KV_BYTES, or the packed qc<b> store of kv/qc_static (b-bit codes + an fp16 scale pair per 32)."""
    from kyojin_core.config import KV_BYTES
    if fmt in KV_BYTES:
        return KV_BYTES[fmt]
    if fmt.startswith("qc") and fmt[2:].isdigit():       # = kv/qc_static.kv_bytes_per_token (imports torch): per 32 elements, b-bit codes
        b = int(fmt[2:])                                # (4 * b bytes for K + V) + 2 fp16 scales -> (8 * b + 4) bytes per 64 elements
        return (4 * 2 * b + 2 * 2) / 64.0
    raise ValueError(f"unknown KV format {fmt!r} (known: {sorted(KV_BYTES)} + qc<bits>)")


def _attn_rope_dim(graph) -> int:
    for n in graph.nodes:
        if n.block.startswith("attn_mla") or n.block == "rope_heads":
            r = n.params.get("rope_dim")
            if r:
                return int(r)
    return 0


def kv_from_states(graph, mc, ctx: int, fmt: str):
    """KV + state bytes a decode step reads at ctx, from the states the graph declares (the engine allocates exactly these).
    -> (bytes or None, unknown kinds). kv GQA: 2 * n_kv * head_dim per token over min(window, ctx); kv MLA: kv_lora + rope_dim per token;
    kpool (indexer): the pooled keys, head_dim / kpool per token (val / gate rows only rebuild the open pool); conv: channels * (k - 1);
    recurrent: the fixed linear-attention state (ModelConfig); ngram: a lookup (rows, ~0). Anything else is unknown, never guessed."""
    e = kv_elem_bytes(fmt)
    rope = _attn_rope_dim(graph)
    idx_hd = next((int(n.params.get("head_dim") or 0) for n in graph.nodes if n.block == "kpool_indexer"), 0)
    lin = None
    if mc is not None:
        lin = sum(k.state_bytes for k in mc.kv_layout("bf16").values() if not k.grows)
    total, unknown, n_rec = 0.0, [], 0
    for name, v in graph.states.items():
        kind = v.get("kind")
        if kind == "kv":
            w = int(v.get("window") or 0)
            span = min(w, ctx) if w else ctx
            if v.get("n_kv"):
                total += 2 * int(v["n_kv"]) * int(v["head_dim"]) * e * span
            elif v.get("kv_lora"):
                total += (int(v["kv_lora"]) + int(v.get("rope_dim") or rope)) * e * span
            else:
                unknown.append(name)
        elif kind == "kpool":
            kp = int(v.get("kpool") or 0)
            if kp and idx_hd:
                total += idx_hd * 2.0 / kp * ctx
            else:
                unknown.append(name)
        elif kind == "conv":
            total += int(v.get("channels") or 0) * (int(v.get("k") or 1) - 1) * 2
        elif kind == "recurrent":
            n_rec += 1
        elif kind in ("ngram",):
            pass
        else:
            unknown.append(name)
    if n_rec:
        if lin is None:
            unknown.append(f"{n_rec} recurrent")
        else:
            total += lin
    return (None if unknown else total), unknown


def kv_read(mc, ctx: int, fmt: str):
    lay = mc.kv_layout("bf16")
    scale = kv_elem_bytes(fmt) / 2.0
    grow = sum(k.bytes_per_token for k in lay.values() if k.grows) * scale
    state = sum(k.state_bytes for k in lay.values())
    return grow * ctx + state


def roof(model: str, machine: str, ctx: int, kv_fmt: str, rows: int, tau=None, bw=None, peak=None, kv_bpt=None) -> dict:
    from kyojin_core.config import ModelConfig
    from kyojin_core.graph.builders import build
    from kyojin_core.add.wire import builder_config, flatten_config, open_ws
    rc, hf = load_config(model)
    ws = open_ws(model, rc)
    # the graph exactly as server/graph_engine.py builds it: builder config + the tensor names (GGUF: canonical AND file names, the
    # builders test presence with blk.N.* names to pick their branch, e.g. MLA q_a/q_b vs plain q)
    gguf = rc.get("format") == "gguf"
    bc = builder_config(rc) if gguf else dict(flatten_config(rc["raw"]), model_type=rc["model_type"])
    names = set(ws.names())
    if gguf:
        names |= {nt for nt in (getattr(ws.get(n), "native", None) for n in list(names)) if nt}
    g = build(bc, names)
    used = {w for n in g.nodes for w in (n.weights or {}).values()}
    sib: dict = {}                                       # X.block_scale / X.amax ... next to X.weight: read with it (same expert share)
    for nm in ws.names():
        if nm not in used and not nm.endswith(".weight"):
            sib.setdefault(nm.rsplit(".", 1)[0], []).append(nm)
    tensors = {}
    for n in g.nodes:
        for w in (n.weights or {}).values():
            if w not in tensors:
                t = get_tensor(ws, w)
                if t is not None and w.endswith(".weight"):
                    extra = 0
                    for s2 in sib.get(w[: -len(".weight")], []):
                        try:
                            extra += int(ws.get(s2).nbytes)
                        except KeyError:
                            pass
                    t = (t[0] + extra,) + t[1:]
                tensors[w] = t
    acc = account(g, tensors, rows)
    mc = None
    if hf is not None:
        try:
            mc = ModelConfig.from_hf(hf)
        except Exception:
            mc = None
    m = dict(MACHINES[machine])
    bw = bw or m["bw"]
    peak = peak or m["peak"]
    kv_unknown = []
    if kv_bpt is not None:
        kv = kv_bpt * ctx
    else:
        kv, kv_unknown = kv_from_states(g, mc, ctx, kv_fmt)
    missing = sorted(set(acc["missing"]))
    ok = not missing and kv is not None      # an unresolved weight or an unknown KV gives no ceiling at all (never a wrong one)
    plain_bytes = acc["weight_bytes"] + (kv or 0.0)
    round_bytes = acc["weight_bytes_round"] + (kv or 0.0)
    flops = acc["flop_weights"] + (attn_flops_per_token(mc, ctx) if mc is not None else 0.0)
    r = dict(model=os.path.basename(model.rstrip("/")), machine=machine, ctx=ctx, kv_fmt=kv_fmt, bw_GBs=bw / 1e9,
             peak_TF=(peak / 1e12 if peak else None), weight_GB_tok=acc["weight_bytes"] / 1e9,
             expert_GB_tok=acc["expert_bytes"] / 1e9, kv_GB_tok=(kv / 1e9 if kv is not None else None), plain_GB_tok=plain_bytes / 1e9,
             ceil_plain_tok_s=(bw / plain_bytes if ok else None), rows=rows, round_GB=round_bytes / 1e9,
             ceil_round_s=(bw / round_bytes if ok else None), ceil_spec_tok_s=(tau * bw / round_bytes) if (tau and ok) else None, tau=tau,
             GFLOP_tok=flops / 1e9, ceil_pf_tok_s=(peak / flops) if (peak and ok) else None, graph_nodes=acc["nodes"],
             complete=ok, kv_known=kv is not None, kv_unknown_states=kv_unknown[:6], missing=missing, flop_unknown_pack=sorted(set(acc["flop_unknown_pack"])),
             src=m["src"])
    return r


def pct(measured, ceiling):
    """% of ceiling; None when unknown. > 100 is returned as is: the caller flags it as an invariant violation."""
    if measured is None or not ceiling:
        return None
    return 100.0 * measured / ceiling


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--machine", required=True, choices=sorted(MACHINES))
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--kv-fmt", default="bf16")
    ap.add_argument("--rows", type=int, default=4, help="verify rows per spec round (draft depth + 1)")
    ap.add_argument("--tau", type=float, default=None, help="MEASURED mean accepted tokens per spec round")
    ap.add_argument("--bw", type=float, default=None, help="bytes/s override")
    ap.add_argument("--peak", type=float, default=None, help="FLOP/s override")
    ap.add_argument("--measured-dec", type=float, default=None, help="measured decode tok/s (plain unless --tau)")
    ap.add_argument("--measured-pf", type=float, default=None, help="measured prefill tok/s")
    ap.add_argument("--kv-bytes-per-token", type=float, default=None,
                    help="KV bytes read per context token, from the engine (when the model has no HF config)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = roof(a.model, a.machine, a.ctx, a.kv_fmt, a.rows, a.tau, a.bw, a.peak, a.kv_bytes_per_token)
    ceil_dec = r["ceil_spec_tok_s"] if a.tau else r["ceil_plain_tok_s"]
    r["pct_dec"] = pct(a.measured_dec, ceil_dec)
    r["pct_pf"] = pct(a.measured_pf, r["ceil_pf_tok_s"])
    r["violation"] = bool(r["pct_dec"] and r["pct_dec"] > 100.0) or bool(r["pct_pf"] and r["pct_pf"] > 100.0)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
        print(f"{r['model']} @{a.machine} ctx {a.ctx} kv {a.kv_fmt}: weights {f(r['weight_GB_tok'], 3)} GB/tok "
              f"(experts {f(r['expert_GB_tok'], 3)}) + kv {f(r['kv_GB_tok'], 3)} = {f(r['plain_GB_tok'], 3)} GB/tok -> plain ceil "
              f"{f(r['ceil_plain_tok_s'])} tok/s | spec R={a.rows}: {f(r['round_GB'], 3)} GB/round, {f(r['ceil_round_s'])} rounds/s, "
              f"ceil {f(r['ceil_spec_tok_s'])} tok/s (tau {f(a.tau, 2)}) | pf {f(r['GFLOP_tok'], 2)} GFLOP/tok -> ceil "
              f"{f(r['ceil_pf_tok_s'], 0)} tok/s | measured dec {f(r['pct_dec'])} %, pf {f(r['pct_pf'])} %"
              + (" | INVARIANT VIOLATION (> 100 %)" if r["violation"] else "")
              + ("" if r["complete"] else " | INCOMPLETE -> NO CEILING")
              + ("" if r["kv_known"] else f" | KV unknown for states {r['kv_unknown_states']} (pass --kv-bytes-per-token)")
              + (f" | MISSING {len(r['missing'])} weights: {r['missing'][:4]}" if r["missing"] else "")
              + (f" | pf FLOPs LOW BOUND: {len(r['flop_unknown_pack'])} packed weights of unknown packing" if r["flop_unknown_pack"] else ""))
    return 0 if r["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
