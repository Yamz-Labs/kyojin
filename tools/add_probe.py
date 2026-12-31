"""Runner job: what a model lacks, piece by piece (no GPU memory, headers only). Writes OUT/probe.json + prints it.
usage: add_probe.py MODEL_DIR OUT"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kyojin_core import blocks as B  # noqa: E402
from kyojin_core.add import source, wire  # noqa: E402
from kyojin_core.config import ModelConfig  # noqa: E402
from kyojin_core.graph import builders  # noqa: E402

path, out = sys.argv[1], sys.argv[2]
fmt = source.detect_format(path)
cfg = source.read_config(path, fmt)
R = {"model_type": cfg["model_type"], "format": fmt}
try:
    need = sorted(ModelConfig.from_hf(wire.flatten_config(cfg["raw"])).features())
    R["features"] = need
except Exception as e:                                           # noqa: BLE001
    need = []
    R["features_error"] = "%s: %s" % (type(e).__name__, str(e)[:200])
R["missing_per_device"] = {d: sorted(set(need) - wire.WiredCatalog(device=d).available()) for d in ("cuda", "rocm", "mlx")}
R["builders"] = builders.known()
R["builder_for_model_type"] = cfg["model_type"] in R["builders"]
try:
    fam = wire.family_for(cfg["model_type"])
    R["weights_family"] = fam
    ws = wire.open_ws(path, cfg)
    R["formats"] = ws.formats()
    R["tensors"] = len(ws.names())
    un = ws.unmapped()
    R["unmapped"] = len(un)
    R["unmapped_sample"] = un[:12]
    R["names_sample"] = ws.names()[:8]
    R["unreadable_by_torch_dequant"] = {f: n for f, n in ws.formats().items() if f not in wire.DEQUANT_FORMATS}
except Exception as e:                                           # noqa: BLE001
    R["weights_error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
os.makedirs(out, exist_ok=True)
json.dump(R, open(os.path.join(out, "probe.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
