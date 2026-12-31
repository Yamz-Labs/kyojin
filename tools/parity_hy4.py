"""Oracle parity for Hy4-flash: kyojin_core graph (first --layers trunk layers) executed by TorchRef vs the served Hy4Forward (CPU, fp32 dequant), same GGUF.

  parity_hy4.py --gguf G --tree SERVED_TREE [--kcore DIR] [--layers 2] [--ntok 12] [--decode 2] [--out DIR] [--cos 0.99999]

Compared per step: the hyper-connection stream after the last layer (cos / max abs), per-layer stream cosine, and the hyper-head state (the vector the output
projection reads; the vocabulary GEMM is skipped). One prefill of --ntok tokens, then --decode single-token steps (KV, k-pool and engram state across calls).
Exit 7 when a step is below the bar."""
import argparse, json, os, sys, time
import numpy as np
import torch


def cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--tree", required=True)
    ap.add_argument("--kcore", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--layers", type=int, default=2); ap.add_argument("--ntok", type=int, default=12); ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--out", default="parity_out"); ap.add_argument("--cos", type=float, default=0.99999)
    a = ap.parse_args()
    sys.path.insert(0, a.kcore); sys.path.insert(0, os.path.join(a.tree, "tools", "inkling2"))
    import cpu_env
    cpu_env.install(a.tree)
    from exllamav3.loader.gguf_collection import GGUFCollection
    from exllamav3.loader import hy4_forward as HF
    from exllamav3.loader.mla_hy4 import _dense3
    from exllamav3.loader.engram_rows import load_dense, F8Rows
    from kyojin_core.graph import Executor, build, from_gguf_meta
    from kyojin_core.graph.spec import Graph
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    os.makedirs(a.out, exist_ok=True)
    g = GGUFCollection(a.gguf)
    arch = g.meta["general.architecture"]
    meta = {k: (list(v) if hasattr(v, "__iter__") and not isinstance(v, (str, bytes)) else v) for k, v in g.meta.items() if k.startswith(arch + ".") or k == "general.architecture"}
    meta[arch + ".block_count"] = a.layers + int(meta.get(arch + ".nextn_predict_layers", 0))
    graph = build(from_gguf_meta(meta), set(g.infos))
    graph = Graph(graph.model_type, graph.config, graph.inputs, ("hidden",), [n for n in graph.nodes if n.block != "lm_head"], graph.states)
    print("GRAPH", json.dumps(graph.summary()), flush=True)

    rec_fw, rec_g = {}, {}
    fw = HF.Hy4Forward(g, device="cpu", n_layers=a.layers, cache_weights=True, hook=lambda name, il, t: rec_fw.__setitem__(il, t.detach().float().numpy()) if name == "l_out" else None)
    heads = list(meta[arch + ".attention.head_count"])
    table = F8Rows(g)

    class Rows:
        def __init__(s, f): s.f = f
        def rows(s, ids): return s.f(ids)

    class Experts:
        def __init__(s, name):
            s.name = name; ty, dims, _ = g.infos[name]
            s.ty, s.K, s.N, s.n_in = ty, dims[0], dims[1], dims[0]
        def mm(s, e, x): return x @ HF.dq_expert(g.get_tensor(s.name.replace("_exps.weight", f"_exps.e{e}.weight")), s.ty, s.N, s.K, torch.device("cpu")).T

    def weights(name):
        if name == "token_embd.weight":
            return Rows(lambda ids: fw.embed([int(i) for i in torch.as_tensor(ids).reshape(-1)]))
        if name == "per_layer_token_embd.weight":
            return Rows(table.lookup)
        if name.endswith("_exps.weight"):
            return Experts(name)
        if name not in g.infos:
            return None
        if name.endswith(("attn_k_b.weight", "attn_v_b.weight")):
            return _dense3(g, name, heads[int(name.split(".")[1])])
        return load_dense(g, name)

    ex = Executor(graph, TorchRef("cpu"), weights, new_state=new_state,
                  hook=lambda n, v: rec_g.__setitem__(int(n.id.split(".")[0][1:]), v[n.outs[0]].detach().float().numpy()) if n.id.endswith(".res2") else None)
    ids = [1000 + 37 * i for i in range(a.ntok + a.decode)]
    steps = [ids[:a.ntok]] + [[t] for t in ids[a.ntok:]]
    rows, bad, pos = [], 0, 0
    for si, chunk in enumerate(steps):
        rec_fw.clear(); rec_g.clear()
        t0 = time.time(); fw.step(chunk, all_pos=True); t_fw = time.time() - t0
        ref_h = fw.head_state(fw._x).float().numpy()
        t0 = time.time()
        got = ex.run(tokens=chunk, pos=torch.arange(pos, pos + len(chunk)))["hidden"].float().numpy(); t_g = time.time() - t0
        pos += len(chunk)
        c = cos(got, ref_h); mx = float(np.abs(got - ref_h).max())
        per = [(cos(rec_g[il], rec_fw[il]), il) for il in sorted(rec_fw) if il in rec_g]
        worst = min(per) if per else (None, None)
        ok = c >= a.cos
        bad += not ok
        rows.append({"step": si, "T": len(chunk), "cos": c, "max_abs": mx, "worst_layer_cos": worst[0], "worst_layer": worst[1], "s_forward": round(t_fw, 1), "s_graph": round(t_g, 1)})
        print("STEP", json.dumps(rows[-1]), flush=True)
    json.dump({"gguf": a.gguf, "layers": a.layers, "bar_cos": a.cos, "rows": rows, "pass": not bad}, open(os.path.join(a.out, "parity_hy4.json"), "w"), indent=1)
    print("FIRES parity", len(rows), "PASS" if not bad else "FAIL", flush=True)
    sys.exit(0 if not bad and rows else 7)


main()
