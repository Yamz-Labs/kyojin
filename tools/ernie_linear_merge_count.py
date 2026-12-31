"""Dense EXL3 GEMV launches per decode token of the ERNIE graph, before / after the sibling-linear merge (backends/linear_merge.py), from the pack
headers only (no tensor read, no GPU). usage: ernie_linear_merge_count.py <pack dir> [--loose] [--no-hint]
  --loose   : loose grouping (members with another k split merged too)
  --no-hint : a served ext without exl3_dec_gemv_x strips_hint (exl3_dec_gemv_multi only)"""
import glob
import json
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.graph import linear_merge_plan as LP
from kyojin_core.graph.builders import build                   # noqa: E402
from kyojin_core.weights.hc_hybrid_hf import HcHybridWeights          # noqa: E402
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridFormatProbe  # noqa: E402


def headers(d):
    h = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h.update(json.loads(fh.read(n)))
    h.pop("__metadata__", None)
    return h


class ShapeProbe(HcHybridFormatProbe):
    """core weight name -> LP.Desc of a quantised linear (trellis [in/16, out/16, 8*K*2]) through the loader's own name resolver, else a dense marker"""

    def __init__(self, path, cfg, hdr):
        self.hdr = hdr
        super().__init__(path, cfg=cfg)

    def _f8(self, k, dt="bf16"):
        stem = k[:-len(".weight")] if k.endswith(".weight") else k
        t = self.hdr.get(stem + ".trellis")
        if t is None:
            return "bf16"
        s = t["shape"]
        return LP.Desc(s[0] * 16, s[1] * 16, s[2] // 8, mcg=(stem + ".mcg") in self.hdr, dec=(stem + ".mul1") in self.hdr)

    _t = _f8

    def _resolve(self, name):
        if name.endswith((".moe.w1", ".moe.w2", ".moe.w3", ".moe.experts.gate.weight", ".moe.experts.up.weight", ".moe.experts.down.weight")):
            return "experts"
        try:
            return HcHybridWeights._resolve(self, name)
        except Exception:
            return "bf16"


def main():
    pack = sys.argv[1]
    cfg = json.load(open(os.path.join(pack, "config.json")))
    g = build(cfg)
    probe = ShapeProbe(pack, cfg, headers(pack))
    seen = {}

    def desc(name):
        if name not in seen:
            r = probe._resolve(name)
            seen[name] = r if isinstance(r, LP.Desc) else None
        return seen[name]
    r = LP.count_launches(g, desc, exact_mode="--loose" not in sys.argv, hint="--no-hint" not in sys.argv)
    print("dense EXL3 GEMV launches / token: before %d  after %d  saved %d" % (r["before"], r["after"], r["saved"]))
    kinds = {}
    for objs, h in r["groups"]:
        k = " + ".join(o.split(".", 2)[2] for o in objs)
        kinds[k] = kinds.get(k, 0) + 1
    for k, n in sorted(kinds.items(), key=lambda z: -z[1]):
        print("  %3d x  %s" % (n, k))


if __name__ == "__main__":
    main()
