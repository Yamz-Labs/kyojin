"""Dump the test fixtures of an HF checkpoint: text config + the LOGICAL weight names (name table + EXL3 groups collapsed, experts stacked), no tensors read.
  dump_hf_fixture.py FAMILY MODEL_DIR OUT_PREFIX"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kyojin_core.graph.bind import logical_names
fam, d, out = sys.argv[1:4]
idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
open(out + "_logical.txt", "w").write("\n".join(sorted(logical_names(idx, fam))))
cp = os.path.join(d, "config.json")
if os.path.exists(cp):
    c = json.load(open(cp)); c = {**{k: v for k, v in c.items() if k != "text_config"}, **c.get("text_config", {})}
    json.dump({k: v for k, v in c.items() if not isinstance(v, (dict,)) or k == "rope_parameters"}, open(out + "_config.json", "w"), indent=0)
