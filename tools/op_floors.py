#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-op-family floors of one model, from the graph + tensor headers only (CPU, no weight read): the '?' columns of OPS_BREAKDOWN.

decode floor  = bytes read per token / BW   (weights read by each node: dense in full, routed experts x top_k / E, lm_head in full, embed / gather
                tables one row per lookup; + KV / recurrent-state bytes of the attention nodes at ctx; recurrent state is read + written)
prefill floor = max(FLOPs / PEAK, bytes / BW) per family for one chunk of T rows at prior ctx C (keys per query = C + T / 2, window / top-k capped;
                experts: all experts hit at least once by the chunk are read; lm_head runs on the last row only)
Families use the same block -> family map as the breakdown probe (blk-mlx-out/probe_ops_breakdown.py): a block's weights stay in its family
(gdn / kda / attn_mla_dsa carry their own projections -> attn). norm+glue prefill floor = activation traffic (2 x T x width x 2 B per glue node).
Approximations stated in the output: GDN / KDA chunked core = T x heads x (6 dk dv + 128 (dk + dv)) FLOP; MLA with hd/vd = expanded (MHA) form,
without = absorbed; sparse top-k caps keys; DSA ratio r = window + C / r rows.

usage: PYTHONPATH=. python tools/op_floors.py PACK --bw GBPS --peak TFLOPS [--T 8192] [--ctx 8192] [--tail START:ROWS] [--json]
  --tail L:R  prefill: decoder layers >= L run only R rows (chunk tail / CED)."""
from __future__ import annotations

import argparse, collections, glob, json, os, re, struct, sys

FAM = [("moe-router", ("route",)), ("moe-experts", ("moe",)), ("attn", ("attn", "rope", "kpool", "indexer", "dsa", "mla", "swa", "gdn", "kda",
       "linear_attn", "short_conv", "conv", "engram")), ("dense-linear", ("linear", "dense_mlp", "lm_head", "embed", "mlp", "gemv", "proj")),
       ("sampling", ("logit", "sample"))]
FAMS = ("dense-linear", "attn", "moe-experts", "moe-router", "norm+glue", "sampling", "launch/sync")
_LAYER = re.compile(r"(?:^|\.)(?:layers|blk)\.(\d+)\.")
_COMPANION = ("weight_scale", "weight_scale_2", "weight_global_scale", "scales", "biases", "weight_scale_inv", "scale_inv", "input_global_scale")


def fam(block: str) -> str:
    b = block.lower()
    for f, keys in FAM:
        if any(k in b for k in keys):
            return f
    return "norm+glue"


def st_index(path: str) -> dict:
    idx = {}
    base = path if os.path.isdir(path) else os.path.dirname(path)
    for f in sorted(glob.glob(os.path.join(base, "*.safetensors"))):
        with open(f, "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            hdr = json.loads(h.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                a, b = v["data_offsets"]
                idx[k] = b - a
    return idx


class Sizes:
    """canonical weight name -> list of (bytes incl. scale companions, logical shape)"""

    def __init__(self, W, stidx: dict):
        self.W, self.ws, self.st = W, W.ws, stidx
        self.native = {}
        for n in self.ws.names():
            nt = getattr(self.ws.get(n), "native", None)
            if nt:
                self.native[n] = nt

    def _one(self, name):
        t = self.ws.get(name)
        shape, b, fmt = tuple(int(x) for x in t.shape), int(t.nbytes), str(t.fmt).lower()
        if fmt == "u8" and len(shape) >= 2:            # 4-bit payload packed 2 per byte (NVFP4 / MXFP4 / affine-4): logical in-dim x2
            shape = shape[:-1] + (shape[-1] * 2,)
        elif fmt == "u32" and len(shape) >= 2:
            shape = shape[:-1] + (shape[-1] * 8,)
        nat = self.native.get(name) or ""
        if nat and self.st:
            pre = re.sub(r"\.(weight_packed|weight)$", ".", nat)
            b += sum(self.st.get(pre + c, 0) for c in _COMPANION)
        return b, shape

    def get(self, name):
        if name in self.ws:
            return [self._one(name)]
        m = re.match(r"^(.*\.experts)\.(gate|up|down|gate_up)\.weight$", name)
        if m:
            out, e = [], 0
            while f"{m.group(1)}.{e}.{m.group(2)}.weight" in self.ws:
                out.append(self._one(f"{m.group(1)}.{e}.{m.group(2)}.weight")); e += 1
            if out:
                return out
        if name.endswith(".weight"):
            out, i = [], 0
            while f"{name[:-6]}slice.{i}.weight" in self.ws:
                out.append(self._one(f"{name[:-6]}slice.{i}.weight")); i += 1
            if out:
                return out
        return []


def prod(s):
    p = 1
    for x in s:
        p *= x
    return p


def keys_per_query(C, T, window=0, topk=0):
    k = C + (T + 1) / 2.0
    if window:
        k = min(k, window)
    if topk:
        k = min(k, topk)
    return k


def node_cost(n, sz: Sizes, T: int, C: int, rows: int, E_hit):
    """(decode bytes, prefill bytes, prefill flops, note) of one node; rows = prefill rows reaching this node"""
    p, b = n.params, n.block
    fam_ = fam(b)
    dec_b = pf_b = fl = 0.0
    params = 0
    tensors = {r: sz.get(nm) for r, nm in n.weights.items()}
    # ---- weights
    if b in ("moe_experts", "moe_latent"):
        E = int(p.get("n_expert", 0)) or 1
        k = int(n.params.get("top_k", 0)) or E_hit["topk"]
        for r, lst in tensors.items():
            tb = sum(x[0] for x in lst)
            if r in ("gate", "up", "down", "gate_up"):
                # stacked (E, out, in) or per-expert (out, in): mean expert bytes / params
                if len(lst) == 1 and len(lst[0][1]) == 3:
                    pe_b, pe_p = tb / lst[0][1][0], prod(lst[0][1][1:])
                    En = lst[0][1][0]
                else:
                    En = max(1, len(lst)); pe_b = tb / En; pe_p = prod(lst[0][1]) if lst else 0
                kk = min(k, En)
                dec_b += pe_b * kk
                pf_b += tb * (1 - (1 - kk / En) ** rows)
                fl += 2.0 * rows * kk * pe_p
            else:                                   # latent in / out projections (dense per token)
                dec_b += tb; pf_b += tb; fl += 2.0 * rows * sum(prod(x[1]) for x in lst if len(x[1]) >= 2)
        return dec_b, pf_b, fl
    for r, lst in tensors.items():
        for tb, shp in lst:
            if r == "table" or b == "embed":       # gathered rows
                rowb = tb / max(1, shp[0])
                look = int(p.get("ngram", 1)) * int(p.get("heads", 1)) if b.startswith("engram") else 1
                dec_b += rowb * look; pf_b += min(tb, rowb * look * rows)
                continue
            dec_b += tb; pf_b += tb
            if len(shp) >= 2:
                r_ = 1 if b == "lm_head" else rows
                fl += 2.0 * r_ * prod(shp)
    # ---- attention cores (KV / state bytes, score + value flops)
    kv_elt = 2
    if b in ("attn_gqa", "attn_gqa_bias_sink"):
        nh, nkv, hd = int(p["n_head"]), int(p["n_kv"]), int(p["head_dim"])
        w = 0 if (b == "attn_gqa_bias_sink" and p.get("glob")) else int(p.get("window") or 0)
        dec_rows = min(C, w) if w else C
        dec_b += dec_rows * 2 * nkv * hd * kv_elt
        kq = keys_per_query(C, rows, w)
        fl += 4.0 * rows * kq * nh * hd
        pf_b += (C + rows) * 2 * nkv * hd * kv_elt
    elif b == "attn_mla":
        nh, kl, rd = int(p["n_head"]), int(p["kv_lora"]), int(p.get("rope_dim") or 0)
        topk = E_hit.get("idx_topk", 0) if p.get("masked") else 0
        w = int(p.get("window") or 0)
        dec_rows = min(C, topk) if topk else (min(C, w) if w else C)
        dec_b += dec_rows * (kl + rd) * kv_elt
        kq = keys_per_query(C, rows, w, topk)
        if p.get("hd"):                                # expanded MHA form for prefill
            fl += 2.0 * rows * kq * nh * (int(p["hd"]) + rd) + 2.0 * rows * kq * nh * int(p["vd"])
        else:
            fl += 2.0 * rows * kq * nh * (kl + rd) + 2.0 * rows * kq * nh * kl
        pf_b += (C + rows) * (kl + rd) * kv_elt
    elif b in ("attn_swa_pool", "attn_mla_dsa", "attn_sparse_dsa"):
        nh, hd = int(p["n_head"]), int(p["head_dim"])
        w, r = int(p.get("window") or 0), abs(int(p.get("ratio") or 0))
        topk = int(p.get("topk") or 0)
        pooled = C / r if r > 1 else 0
        if topk:
            pooled = min(pooled, topk)
        dec_b += ((min(C, w) if w else C) + pooled) * hd * kv_elt
        kq = (min(w, C + rows / 2) if w else C + rows / 2) + (min((C + rows / 2) / r, topk or 1e18) if r > 1 else 0)
        fl += 4.0 * rows * kq * nh * hd
        pf_b += ((C + rows) / max(1, r) + min(w or C, C)) * hd * kv_elt
    elif b in ("gdn", "kda"):
        h = int(p.get("n_v") or p.get("heads")); dk, dv = int(p["dk"]), int(p["dv"])
        st = h * dk * dv * 4
        dec_b += 2 * st                                  # fp32 state read + write
        fl += rows * h * (6.0 * dk * dv + 128.0 * (dk + dv))
        pf_b += 2 * st
    elif b == "kpool_indexer":
        nh, hd, kp = int(p["n_head"]), int(p["head_dim"]), int(p.get("kpool") or 1)
        dec_b += C / kp * hd * kv_elt
        fl += 2.0 * rows * (C + rows / 2) / kp * nh * hd
        pf_b += (C + rows) / kp * hd * kv_elt
    elif b == "moe_route":
        pass                                             # its router weight is counted above (GEMM rows x E x H)
    return dec_b, pf_b, fl


def glue_bytes(n, rows, H, hc):
    w = H * (hc if n.block.startswith(("hc_", "hyper", "expand", "mean_streams")) else 1)
    return 2.0 * rows * w * 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--bw", type=float, required=True, help="GB/s (1e9)")
    ap.add_argument("--peak", type=float, required=True, help="dense matmul TFLOP/s at prefill shapes")
    ap.add_argument("--T", type=int, default=8192); ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--tail", default="", help="L:R prefill rows for decoder layers >= L")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    os.environ.setdefault("KYOJIN_MAC_SPEC", "0")
    from kyojin_core.server.mlx_meta import load_meta, _BUILDER_ALIAS
    from kyojin_core.weights.names import family_for
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    from kyojin_core.graph import builders
    meta = load_meta(a.pack); cfg = meta.cfg
    mt = cfg.get("model_type") or ""
    bcfg = dict(cfg, model_type=_BUILDER_ALIAS[mt]) if mt in _BUILDER_ALIAS else cfg
    W = MlxPackWeights(meta.path, family=family_for(mt))
    g = builders.build(bcfg, W.names())
    sz = Sizes(W, st_index(meta.path) if getattr(W.ws, "kind", "") == "safetensors" else {})
    topk = max([int(n.params.get("top_k", 0)) for n in g.nodes if n.block == "moe_route"] or [0])
    idx_topk = max([int(n.params.get("top_k", 0)) for n in g.nodes if n.block == "kpool_indexer"] or [0])
    H = int(cfg.get("hidden_size") or cfg.get("embedding_length") or 0)
    if not H:
        for n in g.nodes:
            if n.block == "embed":
                H = sz.get(n.weights["table"])[0][1][1]; break
    hc = max([int(n.params.get("hc", 1)) for n in g.nodes] or [1])
    tl, tr = (int(x) for x in a.tail.split(":")) if a.tail else (10 ** 9, a.T)
    dec = collections.Counter(); pfb = collections.Counter(); pff = collections.Counter()
    layer = 0
    for n in g.nodes:
        for nm in n.weights.values():
            m = _LAYER.search(nm or "")
            if m:
                layer = int(m.group(1)); break
        rows = tr if layer >= tl else a.T
        f = fam(n.block)
        d, pb, fl = node_cost(n, sz, a.T, a.ctx, rows, {"topk": topk, "idx_topk": idx_topk})
        if f == "norm+glue":
            pb += glue_bytes(n, rows, H, hc)
        dec[f] += d; pfb[f] += pb; pff[f] += fl
    bw, pk = a.bw * 1e9, a.peak * 1e12
    out = {"pack": a.pack, "model_type": mt, "bw_gbps": a.bw, "peak_tflops": a.peak, "T": a.T, "ctx": a.ctx, "tail": a.tail, "families": {}}
    for f in FAMS:
        dms = 1e3 * dec[f] / bw
        pms = 1e3 * max(pff[f] / pk, pfb[f] / bw)
        out["families"][f] = {"dec_bytes": dec[f], "dec_ms": dms, "pf_flops": pff[f], "pf_bytes": pfb[f], "pf_ms": pms,
                              "pf_bound": "compute" if pff[f] / pk >= pfb[f] / bw else "bw"}
    out["dec_ms_total"] = sum(v["dec_ms"] for v in out["families"].values())
    out["pf_ms_total"] = sum(v["pf_ms"] for v in out["families"].values())
    if a.json:
        print(json.dumps(out))
    else:
        for f, v in out["families"].items():
            print(f"{f:13s} dec {v['dec_bytes'] / 1e9:8.3f} GB {v['dec_ms']:8.3f} ms | pf {v['pf_flops'] / 1e12:8.2f} TF {v['pf_bytes'] / 1e9:7.2f} GB "
                  f"{v['pf_ms']:9.1f} ms ({v['pf_bound']})")
        print(f"TOTAL dec {out['dec_ms_total']:.3f} ms  pf {out['pf_ms_total']:.1f} ms")


if __name__ == "__main__":
    sys.exit(main())
