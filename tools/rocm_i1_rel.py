"""I1 correctness, RELATIVE bar: core path cos vs the CPU oracle (graph + TorchRef on CPU == served Inkling2Forward) >= served GPU path cos vs the same oracle - 1e-4,
and top-1 equal to the served path. core = rocm backend on the GPU; served = Inkling2Forward on the GPU (this tree, env as in the job). 16-token prefill + 4 decode steps.
  rocm_i1_rel.py --gguf G --tree SERVED_TREE [--kcore DIR] [--ntok 16] [--decode 4] [--out DIR]"""
import argparse, json, os, sys, time
import numpy as np
import torch


def cos(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True); ap.add_argument("--tree", required=True); ap.add_argument("--kcore", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--ntok", type=int, default=16); ap.add_argument("--decode", type=int, default=4); ap.add_argument("--out", default="rel_out")
    a = ap.parse_args()
    sys.path.insert(0, a.kcore); sys.path.insert(0, os.path.join(a.tree, "tools", "inkling2"))
    import cpu_env
    F = cpu_env.install(a.tree)
    from exllamav3.loader.gguf_collection import GGUFCollection
    from kyojin_core.graph import Executor, build, from_gguf_meta
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.backends.torch_rocm import TorchRocmBackend, Raw
    os.makedirs(a.out, exist_ok=True)
    g = GGUFCollection(a.gguf)
    meta = {k: (list(v) if hasattr(v, "__iter__") and not isinstance(v, (str, bytes)) else v) for k, v in g.meta.items() if k.startswith("inkling2.") or k == "general.architecture"}
    graph = build(from_gguf_meta(meta), set(g.infos))
    gpu, cpu = torch.device("cuda"), torch.device("cpu")
    fw_g = F.Inkling2Forward(g, device="cuda")
    fw_c = F.Inkling2Forward(g, device="cpu")

    def mk(fw, dev, raw):
        cache = {}
        class Rows:
            def __init__(s, n): s.n = n
            def rows(s, ids): return F.read_rows(g, s.n, ids, dev)
        class Experts:
            def __init__(s, n): s.n, s.n_in = n, g.infos[n][1][0]
            def mm(s, e, x): return x @ F.read_expert(g, s.n, e, dev).T
        def w(name):
            if name == "token_embd.weight":
                return Rows(name)
            if name.endswith("_exps.weight"):
                if raw:
                    if name not in cache:
                        ty, dims, off = g.infos[name]; rb = F.row_bytes(ty, dims[0])
                        cache[name] = Raw(F._u8(g, off, dims[2] * dims[1] * rb, dev).reshape(dims[2], dims[1], rb), "q8_0" if ty == 8 else "nvfp4")
                    return cache[name]
                return Experts(name)
            return fw.W(name) if fw.has(name) else None
        return w

    ex_c = Executor(graph, TorchRef("cpu"), mk(fw_c, cpu, False), new_state=new_state)
    ex_r = Executor(graph, TorchRocmBackend("cuda"), mk(fw_g, gpu, True), new_state=new_state)
    ids = [1000 + 37 * i for i in range(a.ntok + a.decode)]
    steps = [ids[:a.ntok]] + [[t] for t in ids[a.ntok:]]
    rows, bad, pos = [], 0, 0
    for si, chunk in enumerate(steps):
        t0 = time.time(); orc = ex_c.run(tokens=chunk, pos=torch.arange(pos, pos + len(chunk)))["logits"].float().numpy(); t_c = time.time() - t0
        srv = fw_g.step(chunk, all_pos=True).float().cpu().numpy()
        t0 = time.time(); core = ex_r.run(tokens=chunk, pos=torch.arange(pos, pos + len(chunk), device=gpu))["logits"].float().cpu().numpy(); t_r = time.time() - t0
        pos += len(chunk)
        cs, cc = cos(srv, orc), cos(core, orc)
        top = bool((core.argmax(-1) == srv.argmax(-1)).all())
        ok = cc >= cs - 1e-4 and top
        bad += not ok
        rows.append(dict(step=si, T=len(chunk), cos_served_vs_oracle=cs, cos_core_vs_oracle=cc, cos_core_vs_served=cos(core, srv), top1_core_eq_served=top, ok=ok, s_oracle=round(t_c, 1), s_core=round(t_r, 1)))
        print("REL", json.dumps(rows[-1]), flush=True)
    json.dump(dict(rows=rows, bar="cos_core >= cos_served - 1e-4 and top1 equal", passed=not bad), open(os.path.join(a.out, "rel.json"), "w"), indent=1)
    print("FIRES rel", len(rows), "PASS" if not bad else "FAIL", flush=True)
    sys.exit(0 if not bad else 7)


main()
