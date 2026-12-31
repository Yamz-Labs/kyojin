"""W4 models-mlx phase 1 (headers only, no model load): per pack: open_weights, config, graph build, MLX blocks missing, graph weight names absent from the source.
  mlx_models_build_check.py NAME=PATH[:family] ...   (PATH = .gguf first shard | HF/EXL3 dir; HF dirs need :family and a config.json)"""
import json, sys, traceback
from kyojin_core.weights import open_weights
from kyojin_core.graph import build, from_gguf_meta, missing_blocks
from kyojin_core.backend import get_backend


def main(args):
    be = get_backend("mlx")
    for a in args:
        name, rest = a.split("=", 1)
        path, _, fam = rest.partition(":")
        print("==", name, path, flush=True)
        try:
            ws = open_weights(path, family=fam or None, header_only=True) if path.endswith(".gguf") else open_weights(path, family=fam or None)
            print(" source", ws.kind, "family", ws.family, "tensors", len(ws.names()), "formats", ws.formats(), "unmapped", len(ws.unmapped()))
            if ws.kind == "gguf":
                cfg = from_gguf_meta({k: (list(v) if hasattr(v, "__iter__") and not isinstance(v, (str, bytes)) else v) for k, v in ws.kv.items()})
            else:
                cfg = json.load(open(path + "/config.json")); cfg = {**cfg, **cfg.get("text_config", {})}
            print(" model_type", cfg["model_type"])
            g = build(cfg, set(ws.names()))
            print(" graph", json.dumps(g.summary())[:300])
            print(" missing mlx blocks", sorted(missing_blocks(g, be)))
            need = g.weight_names()
            absent = sorted(n for n in need if n not in ws)
            print(" weights asked", len(need), "absent", len(absent), absent[:6])
        except Exception as e:
            print(" FAIL", type(e).__name__, str(e)[:400])


if __name__ == "__main__":
    main(sys.argv[1:])
