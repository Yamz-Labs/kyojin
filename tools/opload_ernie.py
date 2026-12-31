"""--loader for op_profile.py on the ERNIE served stack (exl3 k1 weights, TorchRocmBackend): --loader opload_ernie:load"""
import json, os


def load(pack, device, args):
    from kyojin_core.graph.builders import build
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    from kyojin_core.backends.torch_ref import new_state
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    cfg = json.load(open(os.path.join(os.path.expanduser(pack), "config.json")))
    return dict(graph=build(cfg), backend=TorchRocmBackend("cuda"), weights=HcHybridExl3Weights(pack, cfg=cfg, dtype="f32", device="cuda", linear="k1"),
                new_state=new_state, name="ernie55")
