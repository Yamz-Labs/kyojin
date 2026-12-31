"""Oracle parity: kyojin_core graph (Inkling 2 Mini) executed by the TorchRef backend vs the served Inkling2Forward torch path, same GGUF.

  parity_inkling.py --gguf G --tree SERVED_TREE [--kcore DIR] [--ntok 16] [--decode 4] [--device cuda] [--out DIR] [--cos 0.99999]

Run WITHOUT any INK_GLUE / INK_RTX / INK_STEP kernel env (this is the plain-torch path); the job sets INK_PF_GLUE=0 INK_PFH=0 INK_PFA=0 INK_PFMIX=0
INK_PFCTL=0 INK_PF=0 so the forward uses no fp16 / fused prefill shortcut. One prefill of --ntok tokens, then --decode single-token steps (state across
calls). Per step: cosine / max abs of the logits and top-1; per application (prefill): cosine of the layer output. Exit 7 on a failed bar."""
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
    ap.add_argument("--ntok", type=int, default=16); ap.add_argument("--decode", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ref", default="forward", choices=["forward", "torch_ref"]); ap.add_argument("--backend", default="torch_ref", choices=["torch_ref", "rocm"]); ap.add_argument("--out", default="parity_out"); ap.add_argument("--cos", type=float, default=0.99999)
    a = ap.parse_args()
    sys.path.insert(0, a.kcore); sys.path.insert(0, os.path.join(a.tree, "tools", "inkling2"))
    import cpu_env
    F = cpu_env.install(a.tree)
    from exllamav3.loader.gguf_collection import GGUFCollection
    from kyojin_core.graph import Executor, build, from_gguf_meta
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    os.makedirs(a.out, exist_ok=True)
    g = GGUFCollection(a.gguf)
    meta = {k: (list(v) if hasattr(v, "__iter__") and not isinstance(v, (str, bytes)) else v) for k, v in g.meta.items() if k.startswith("inkling2.") or k == "general.architecture"}
    graph = build(from_gguf_meta(meta), set(g.infos))
    print("GRAPH", json.dumps(graph.summary()), flush=True)

    rec_fw, rec_g = {}, {}
    fw = F.Inkling2Forward(g, device=a.device, hook=lambda name, il, t: rec_fw.__setitem__(il, t.detach().float().cpu().numpy()) if name == "l_out" else None)
    dev = torch.device(a.device)

    class Rows:
        def __init__(s, name): s.name = name
        def rows(s, ids): return F.read_rows(g, s.name, ids, dev)

    class Experts:
        def __init__(s, name): s.name, s.n_in = name, g.infos[name][1][0]
        def mm(s, e, x): return x @ F.read_expert(g, s.name, e, dev).T

    raw_cache = {}

    def weights(name):
        if name == "token_embd.weight":
            return Rows(name)
        if name.endswith("_exps.weight"):
            if a.backend == "rocm":                                   # raw expert bytes on the device (NVFP4 / Q8_0 as stored), as B3 Tensors would give
                from kyojin_core.backends.torch_rocm import Raw
                if name not in raw_cache:
                    ty, dims, off = g.infos[name]
                    rb = F.row_bytes(ty, dims[0])
                    raw_cache[name] = Raw(F._u8(g, off, dims[2] * dims[1] * rb, dev).reshape(dims[2], dims[1], rb), "q8_0" if ty == 8 else "nvfp4")
                return raw_cache[name]
            return Experts(name)
        return fw.W(name) if fw.has(name) else None

    if a.backend == "rocm":
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        be = TorchRocmBackend(a.device)
    else:
        be = TorchRef(a.device)
    ex = Executor(graph, be, weights, new_state=new_state,
                  hook=lambda n, v: rec_g.__setitem__(n.tags["app"], v[n.outs[0]].detach().float().cpu().numpy()) if n.outs[0].endswith(".out") else None)
    ex_ref = None
    if a.ref == "torch_ref":                                      # oracle = the TorchRef graph itself (same graph, plain fp32 torch), not the served forward
        ex_ref = Executor(graph, TorchRef(a.device), lambda n: Rows(n) if n == "token_embd.weight" else (Experts(n) if n.endswith("_exps.weight") else (fw.W(n) if fw.has(n) else None)), new_state=new_state)
    ids = [1000 + 37 * i for i in range(a.ntok + a.decode)]
    steps = [ids[:a.ntok]] + [[t] for t in ids[a.ntok:]]
    rows, bad, pos = [], 0, 0
    for si, chunk in enumerate(steps):
        rec_fw.clear(); rec_g.clear()
        t0 = time.time(); ref = (fw.step(chunk, all_pos=True) if ex_ref is None else ex_ref.run(tokens=chunk, pos=torch.arange(pos, pos + len(chunk), device=dev))["logits"]).float().cpu().numpy(); t_fw = time.time() - t0
        t0 = time.time()
        got = ex.run(tokens=chunk, pos=torch.arange(pos, pos + len(chunk), device=dev))["logits"].float().cpu().numpy(); t_g = time.time() - t0
        pos += len(chunk)
        c = cos(got, ref); mx = float(np.abs(got - ref).max()); top1 = bool((got.argmax(-1) == ref.argmax(-1)).all())
        worst = min((cos(rec_g[il], rec_fw[il]), il) for il in rec_fw if il in rec_g) if rec_g else (None, None)
        ok = c >= a.cos and top1
        bad += not ok
        rows.append({"step": si, "T": len(chunk), "cos": c, "max_abs": mx, "top1_equal": top1, "worst_layer_cos": worst[0], "worst_layer": worst[1], "s_forward": round(t_fw, 1), "s_graph": round(t_g, 1)})
        print("STEP", json.dumps(rows[-1]), flush=True)
    json.dump({"gguf": a.gguf, "bar_cos": a.cos, "rows": rows, "pass": not bad}, open(os.path.join(a.out, "parity_inkling.json"), "w"), indent=1)
    print("FIRES parity", len(rows), "PASS" if not bad else "FAIL", flush=True)
    sys.exit(0 if not bad and rows else 7)


main()
