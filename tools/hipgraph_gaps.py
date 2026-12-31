#!/usr/bin/env python3
"""Which node refuses whole-step hipGraph capture, per pack: python tools/hipgraph_gaps.py PACK_DIR [PACK_DIR ...] (CPU only: config + tensor names, no weights).
Prints `<pack>: capture ok` or `<pack>: refused (<TorchRocmBackend._graph_why>)` for the trunk graph under the current env (KYOJIN_HIP_GRAPH_IDX ...)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def gaps(pack):
    from kyojin_core.add import source, wire
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph import builders
    config = source.read_config(pack, source.detect_format(pack))
    ws = wire.open_ws(pack, config)
    bc = wire.builder_config(config) if config["format"] == "gguf" else dict(wire.flatten_config(config["raw"]), model_type=config["model_type"])
    g = builders.build(bc, set(ws.names()))
    be = TorchRocmBackend("cpu")
    be._mark_head_major = lambda graph: None
    be.plan_graph(g)
    return be._graph_why, getattr(be, "_graph_multi_ok", None)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        try:
            why, multi = gaps(p)
            print(f"{os.path.basename(p.rstrip('/'))}: " + ("capture ok" if why is None else f"refused ({why})") + f" multi={multi}")
        except Exception as e:                                                  # noqa: BLE001
            print(f"{os.path.basename(p.rstrip('/'))}: ERROR {type(e).__name__}: {str(e)[:160]}")
