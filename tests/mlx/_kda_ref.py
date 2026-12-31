"""Runner for the kda / mean_streams goldens (tests/mlx/test_mlx_kda.py), one implementation per call, run in the venv that has it:
    python _kda_ref.py <v1|torch|mlx> <in.npz> <out.npz>
in.npz: random fp32 weights in the V2 graph layout (qkv [3P, H], conv [3P, 1, K], f_a / g_a [dk, H], b [heads, H], f_b / g_b [P, dk], A_log [heads],
dt_bias [P], o_norm [dk], o [H, P]), x [T, H], the prefill length n_pre (the rest is decoded one token at a time), and hs [T, n, H] for mean_streams.
v1 = V1 mlx-vlm 0.7.12 glm5_next Glm5NextLinearAttention + ArraysCache (its own weight layout: fbg_a = cat(f_a, b, g_a), conv [3P, K, 1]);
torch = V2 torch_ref.kda; mlx = V2 MLXBackend.kda. Every path runs on the CPU in fp32."""
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, R)


def _v1(d):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.glm5_next.config import TextConfig
    from mlx_vlm.models.glm5_next.language import Glm5NextLinearAttention
    H, heads, dk, K = int(d["H"]), int(d["heads"]), int(d["dk"]), int(d["conv_k"])
    cfg = TextConfig(hidden_size=H, linear_num_heads=heads, linear_head_dim=dk, linear_conv_kernel_dim=K, linear_lower_bound=float(d["lower_bound"]),
                     rms_norm_eps=float(d["eps"]))
    m = Glm5NextLinearAttention(cfg)
    m.train(False)
    a = lambda k: mx.array(d[k])                                                                # noqa: E731
    m.qkv_proj.weight = a("qkv")
    m.qkv_conv.conv.weight = mx.array(np.ascontiguousarray(d["conv"].transpose(0, 2, 1)))     # HF [C, 1, K] -> MLX Conv1d [C, K, 1]
    m.fbg_a_proj.weight = mx.array(np.concatenate([d["f_a"], d["b"], d["g_a"]], 0))
    m.f_b_proj.weight, m.g_b_proj.weight = a("f_b"), a("g_b")
    m.A_log, m.dt_bias, m.o_norm.weight, m.o_proj.weight = a("A_log"), a("dt_bias"), a("o_norm"), a("o")
    c = ArraysCache(size=2)
    x, n = d["x"], int(d["n_pre"])
    outs = [np.array(m(mx.array(x[None, :n]), cache=c)[0])]
    for t in range(n, x.shape[0]):
        outs.append(np.array(m(mx.array(x[None, t:t + 1]), cache=c)[0]))
    hs = mx.array(d["hs"])
    return {"y": np.concatenate(outs, 0), "mean": np.array(hs.mean(axis=-2))}                 # V1 Glm5NextTextModel: h.mean(axis=2) over the streams


def _kw(d):
    k = {n: d[n] for n in ("qkv", "f_a", "f_b", "g_a", "g_b", "b", "conv", "A_log", "dt_bias", "o_norm", "o")}
    p = dict(heads=int(d["heads"]), dk=int(d["dk"]), dv=int(d["dk"]), conv_k=int(d["conv_k"]), eps=float(d["eps"]), lower_bound=float(d["lower_bound"]))
    return k, p


def _torch(d):
    import torch
    from kyojin_core.backends.torch_ref import TorchRef
    be = TorchRef()
    k, p = _kw(d)
    k = {n: torch.from_numpy(np.ascontiguousarray(v)) for n, v in k.items()}
    st, x, n = {}, torch.from_numpy(d["x"]), int(d["n_pre"])
    with torch.no_grad():
        outs = [be.kda(x[:n], state=st, **k, **p)]
        outs += [be.kda(x[t:t + 1], state=st, **k, **p) for t in range(n, x.shape[0])]
        mean = be.mean_streams(torch.from_numpy(d["hs"]))
    return {"y": torch.cat(outs, 0).numpy(), "mean": mean.numpy()}


def _mlx(d):
    import mlx.core as mx
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx import MLXBackend
    be = MLXBackend()
    k, p = _kw(d)
    k = {n: mx.array(v) for n, v in k.items()}
    st, x, n = {}, mx.array(d["x"]), int(d["n_pre"])
    outs = [be.kda(x[:n], state=st, **k, **p)]
    outs += [be.kda(x[t:t + 1], state=st, **k, **p) for t in range(n, x.shape[0])]
    return {"y": np.array(mx.concatenate(outs, 0)), "mean": np.array(be.mean_streams(mx.array(d["hs"])))}


if __name__ == "__main__":
    which, src, dst = sys.argv[1:4]
    d = dict(np.load(src))
    np.savez(dst, **{"v1": _v1, "torch": _torch, "mlx": _mlx}[which](d))
