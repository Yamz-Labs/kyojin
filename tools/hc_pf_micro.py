"""Micro-bench of the gated hyper-connection mix (hc_gated_mix: grouped +1 RMSNorm, low-rank SiLU down / sigmoid up stream mix, 2*sigmoid inject)
at prefill rows on CUDA: ms per call and error vs an fp64 reference, for each available implementation. Weights: one site of a real pack
(--pack, safetensors names *hyper_connection*) or random; x: a 16-bit residual stream [T, hc, D].
usage: python tools/hc_pf_micro.py [--pack DIR | --D 2048 --R 256] [--site attn|mlp] [--T 1024,2048,4096] [--dtype fp16|bf16] [--arms ...]
arms: torch_ref, fastops (the backend's selection), pf_kernel (_hc_read + _hc_up_streams), gemm_pair (GEMM + combine pair), + --arms env arms"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _ms(fn, reps):
    import torch
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def _weights(pack, site, dt, dev, D=2048, R=256):
    import torch
    if not pack:
        g = torch.Generator(device=dev).manual_seed(0)
        hc = 4
        return dict(norm=(0.1 * torch.randn(hc * D, device=dev, generator=g)).to(dt),
                    down=(torch.randn(R, hc * D, device=dev, generator=g) / (hc * D) ** 0.5).to(dt),
                    up=(torch.randn(hc * D, R, device=dev, generator=g) / R ** 0.5).to(dt),
                    inject=(torch.randn(hc, hc * D, device=dev, generator=g) / (hc * D) ** 0.5).to(dt)), hc
    from safetensors import safe_open
    idx = json.load(open(os.path.join(pack, "model.safetensors.index.json")))["weight_map"]
    pre = f"model.language_model.layers.0.{site}_hyper_connection."
    names = dict(norm="hc_norm.weight", down="input_mix_weight_down.weight", up="input_mix_weight_up.weight", inject="block_inject_weight.weight")
    out = {}
    for k, n in names.items():
        with safe_open(os.path.join(pack, idx[pre + n]), "pt", device="cpu") as f:
            out[k] = f.get_tensor(pre + n).to(dev)
    return out, out["inject"].shape[0]


def ref64(x, w, hc, eps, use_combine=True):
    """the torch_ref math in fp64"""
    import torch
    T, H, D = x.shape
    xf = x.double()
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * (1.0 + w["norm"].double().reshape(H, D))
    nf = normed.reshape(T, H * D)
    mix = torch.nn.functional.silu(nf @ w["down"].double().T / H)
    up_g = torch.sigmoid(mix @ w["up"].double().T).reshape(T, H, D)
    mixed = (up_g * normed).mean(1)
    inj = 2.0 * torch.sigmoid(nf @ w["inject"].double().T / H)
    return mixed, inj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="")
    ap.add_argument("--site", default="attn")
    ap.add_argument("--T", default="1024,2048,4096")
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--json", default="")
    ap.add_argument("--D", type=int, default=2048, help="random weights: stream width")
    ap.add_argument("--R", type=int, default=256, help="random weights: mixer rank")
    ap.add_argument("--arms", default="",
                    help="extra fastops arms under env 'name:K=V,K=V;name2:...' (e.g. armB:SOME_ENV=0)")
    a = ap.parse_args()
    import torch
    from kyojin_core.backends import fastops_triton as FT
    from kyojin_core.backends.torch_ref import TorchRef
    dev = "cuda"
    xdt = torch.float16 if a.dtype == "fp16" else torch.bfloat16
    w, hc = _weights(a.pack, a.site, xdt, dev, a.D, a.R)
    D = w["down"].shape[1] // hc
    eps = 1e-6
    tr = TorchRef()
    def _sel(on):                                                              # fastops with the prefill selection forced (pf kernel / GEMM + combine pair)
        def run(x):
            real = FT._hc_pf_on
            FT._hc_pf_on = lambda: on
            try:
                return FT.hc_gated_mix(x, hc=hc, eps=eps, use_combine=True, **w)
            finally:
                FT._hc_pf_on = real
        return run
    impls = {"torch_ref": lambda x: tr.hc_gated_mix(x, hc=hc, eps=eps, use_combine=True, **w),
             "fastops": lambda x: FT.hc_gated_mix(x, hc=hc, eps=eps, use_combine=True, **w),
             "pf_kernel": _sel(True), "gemm_pair": _sel(False)}
    def _env_arm(env):                                                         # fastops under extra env (kill knobs): "K=V,K=V"
        kv = dict(e.split("=") for e in env.split(",") if e)
        def run(x):
            old = {k: os.environ.get(k) for k in kv}
            os.environ.update(kv)
            try:
                return FT.hc_gated_mix(x, hc=hc, eps=eps, use_combine=True, **w)
            finally:
                for k, v in old.items():
                    os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        return run
    for arm in a.arms.split(";"):
        if arm:
            name, env = arm.split(":", 1)
            impls[name] = _env_arm(env)
    res = {}
    for T in [int(t) for t in a.T.split(",")]:
        g = torch.Generator(device=dev).manual_seed(T)
        x = (torch.randn(T, hc, D, device=dev, generator=g) * (1.0 + 3.0 * torch.rand(T, hc, 1, device=dev, generator=g))).to(xdt)
        m64, i64 = ref64(x, w, hc, eps)
        for name, fn in impls.items():
            try:
                m, i = fn(x)
            except Exception as e:  # noqa: BLE001
                print(f"T {T} {name}: ERR {type(e).__name__}: {str(e)[:200]}", flush=True)
                continue
            em = float((m.double() - m64).abs().max())
            ei = float((i.double() - i64).abs().max())
            ms = _ms(lambda: fn(x), a.reps)
            res[f"{T}/{name}"] = {"ms": round(ms, 4), "mixed_maxabs": em, "inj_maxabs": ei, "mixed_ref_absmax": float(m64.abs().max()),
                                  "mixed_dtype": str(m.dtype), "inj_dtype": str(i.dtype)}
            print(f"T {T} {name:15s} {ms * 1e3:8.1f} us  mixed maxabs {em:.2e} (|ref| max {float(m64.abs().max()):.2f})  inj maxabs {ei:.2e}  "
                  f"out {m.dtype}/{i.dtype}", flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
