"""Work unit of the multi-machine ERNIE conversion = ONE linear (layer, expert, projection) given its Hessian: the host (Mac) does capture, finalize (su, L),
regularize (sv, g, wr); the worker runs only the LDLQ + Viterbi (CUDA / HIP `quantize_tiles` through exllamav3's `ldlq`, or the Metal kernel) and returns the trellis.
  make   SRC OUT.npz --layer 1 --expert 0 --proj w1 --K 3 [--h embed|FILE.npy]   host: build the unit (wr [k,n], L [k,k], su, sv, g)
  local  UNIT.npz RES.npz                                                          Metal ldlq (the host's own share)
  worker UNIT.npz RES.npz                                                          exllamav3 ldlq (CUDA / ROCm torch); runs on the worker
  merge  UNIT.npz RES.npz [REF.npz]                                                host: pack trellis, proxy error, tile agreement with a reference result
Result file = {enc uint16 [k/16, n/16, 256], wq f16 [k, n] (regularised, dequantised), secs}. The host adds su / sv / g and packs (pack_trellis)."""
import argparse, json, os, sys, time
import numpy as np

def make(a):
    import mlx.core as mx
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import conv_generic as C
    from kyojin_mlx import conv_arch
    cfg = json.load(open(f"{a.src}/config.json")); wm = json.load(open(f"{a.src}/model.safetensors.index.json"))["weight_map"]
    lp = f"model.layers.{a.layer}."
    ad = conv_arch.make_adapter(cfg, argparse.Namespace(dtype="float32"))
    W = {}
    for f in sorted({wm[k] for k in wm if k.startswith(lp)} | {wm["model.embed_tokens.weight"]}):
        W.update({k: v for k, v in mx.load(f"{a.src}/{f}").items() if k.startswith(lp) or k == "model.embed_tokens.weight"})
    ad.prepare(W, a.layer)
    path = {"w1": "ffn.switch_mlp.gate_proj", "w3": "ffn.switch_mlp.up_proj", "w2": "ffn.switch_mlp.down_proj"}[a.proj]
    w = ad.unit_weight(W, a.layer, path, a.expert)                              # [n, k] fp32 (HF orientation)
    n, k = w.shape
    if a.h == "embed":                                                         # protocol test only: H of the latent input from layer-embedding-level tokens
        ids = np.array(mx.load(a.cal)["input_ids"]).reshape(-1)[:4096]
        x = ad.embed(W, ids[None, :])[0, :, 0, :].astype(mx.float32)
        nw = mx.array(np.array(W[lp + "post_attention_layernorm.weight"].astype(mx.float32)))
        x = x * mx.rsqrt(mx.mean(x * x, -1, keepdims=True) + 1e-6) * nw
        fc1 = mx.array(ad.unit_weight(W, a.layer, "ffn.fc1_latent_proj")).astype(mx.float32)
        x = x @ fc1.T
        if a.proj == "w2":
            wg = mx.array(ad.unit_weight(W, a.layer, "ffn.switch_mlp.gate_proj", a.expert)); wu = mx.array(ad.unit_weight(W, a.layer, "ffn.switch_mlp.up_proj", a.expert))
            x = mx.sigmoid(x @ wg.T) * (x @ wg.T) * (x @ wu.T)
        Hs, cnt = x.T @ x, x.shape[0]
    else:
        Hs, cnt = mx.array(np.load(a.h)), 1
    mx.eval(Hs)
    hd = C.finalize_H(Hs, cnt, a.layer * 100003 + a.expert)
    rng = np.random.default_rng(777 + a.expert)
    sv_in = np.sign(np.sign(rng.standard_normal(n)) + 1e-5).astype(np.float32)
    wr, su, sv, g = C.regularize(mx.array(w).T.astype(mx.float32), hd["su"], sv_in, a.K)
    mx.eval(wr, hd["L"])
    np.savez(a.out, wr=np.array(wr), L=np.array(hd["L"]), H=np.array(hd["H"]), su=np.array(su.reshape(-1)), sv=np.array(sv.reshape(-1)), g=float(g), K=a.K, k=k, n=n)
    print("unit", a.out, "k", k, "n", n, "tiles", k * n // 256, "K", a.K, "g", float(g), os.path.getsize(a.out) >> 20, "MiB")

def local(a):
    import mlx.core as mx
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import conv_generic as C
    u = np.load(a.unit); K = int(u["K"])
    t0 = time.perf_counter(); wq, enc = C.ldlq(mx.array(u["wr"]), mx.array(u["L"]), K); mx.eval(wq, enc)
    np.savez(a.res, enc=np.array(enc).astype(np.uint16), wq=np.array(wq.astype(mx.float16)), secs=time.perf_counter() - t0)
    print("local secs", time.perf_counter() - t0)

def worker(a):
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import ldlq
    u = np.load(a.unit); K = int(u["K"])
    dev = torch.device("cuda:0")
    W = torch.from_numpy(u["wr"]).to(dev); L = torch.from_numpy(u["L"]).to(dev)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    wq, enc = ldlq(W, L, {"K": K, "devices": [dev], "buf_size_k": 128, "mul1": True})
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    np.savez(a.res, enc=enc.cpu().numpy().astype(np.uint16), wq=wq.half().cpu().numpy(), secs=dt)
    print("worker", torch.cuda.get_device_name(0), "secs", dt, "tiles/s", u["wr"].size / 256 / dt, flush=True)

def merge(a):
    u, r = np.load(a.unit), np.load(a.res)
    H, wr, wq = u["H"], u["wr"], r["wq"].astype(np.float32)
    err = wr - wq
    tr = lambda A: float(np.einsum("ij,ij->", A.T @ H[:A.shape[0], :A.shape[0]] if False else H @ A, A))   # tr(A^T H A)
    proxy = tr(err) / tr(wr)
    out = {"proxy": proxy, "rel_rms": float(np.sqrt((err ** 2).mean() / (wr ** 2).mean())), "secs": float(r["secs"])}
    if a.ref:
        o = np.load(a.ref); out["tiles_equal"] = float((o["enc"] == r["enc"]).all(-1).mean()); out["ref_proxy"] = tr(wr - o["wq"].astype(np.float32)) / tr(wr)
    print(json.dumps(out))

ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
p = sp.add_parser("make"); p.add_argument("src"); p.add_argument("out"); p.add_argument("--layer", type=int, default=1); p.add_argument("--expert", type=int, default=0)
p.add_argument("--proj", default="w1"); p.add_argument("--K", type=int, default=3); p.add_argument("--h", default="embed"); p.add_argument("--cal", default=None); p.set_defaults(f=make)
for nme, f in (("local", local), ("worker", worker)):
    p = sp.add_parser(nme); p.add_argument("unit"); p.add_argument("res"); p.set_defaults(f=f)
p = sp.add_parser("merge"); p.add_argument("unit"); p.add_argument("res"); p.add_argument("ref", nargs="?"); p.set_defaults(f=merge)
a = ap.parse_args(); a.f(a)
