"""Print the step program (spans / bare nodes) the CUDA backend compiles for a pack's graph: one layer in detail + counts per step kind. CPU only.
usage: python tools/prog_dump.py PACK [--layer 5]"""
import argparse, collections, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--layer", type=int, default=5)
a = ap.parse_args()
from kyojin_core.graph import builders  # noqa: E402
from kyojin_core.graph.program import Span, compile_program  # noqa: E402
from kyojin_core.add import source, wire  # noqa: E402
from kyojin_core.backends.cuda.backend import CudaBackend  # noqa: E402

config = source.read_config(a.pack, source.detect_format(a.pack))
ws = wire.open_ws(a.pack, config)
bc = wire.builder_config(config) if config["format"] == "gguf" else dict(wire.flatten_config(config["raw"]), model_type=config["model_type"])
names = set(ws.names())
if config["format"] == "gguf":
    names |= {nt for nt in (getattr(ws.get(n), "native", None) for n in list(names)) if nt}
g = builders.build(bc, names)
prog = compile_program(g, CudaBackend("cpu").fused_patterns())
kinds = collections.Counter()
for s in prog.steps:
    kinds[("span:" + s.pattern) if isinstance(s, Span) else s.block] += 1
print("steps", len(prog.steps), "nodes", len(g.nodes))
for k, v in kinds.most_common():
    print(f"{v:5d}  {k}")
tag = f".{a.layer}."
print(f"--- layer {a.layer}")
for s in prog.steps:
    ids = [n.id for n in s.nodes] if isinstance(s, Span) else [s.id]
    if any(tag in i or i.startswith(f"l{a.layer}.") or f"blk{a.layer}." in i for i in ids):
        print(("SPAN " + s.pattern + " " + " ".join(f"{n.block}({n.id})" for n in s.nodes)) if isinstance(s, Span) else f"node {s.block}({s.id})")
