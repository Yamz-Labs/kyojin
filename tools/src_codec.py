"""Source-storage upload of the split conversion: dequantise a linear from its STORAGE form (MXFP4 / NVFP4 / FP8 block / bf16 / f16 payloads built by the model's weights layer, e.g.
kyojin_mlx.ernie5_5.sanitize.source_payload via adapter.unit_source) and rebuild the regularised LDLQ input `wr` on the worker with the recipe of conv_generic.regularize in true f32.
Dequantisation is exact (powers of two x small codebooks); the Mac checks `dequant_np(payload) == the f32 weight it quantises` bit for bit before sending, else it sends the f32 `wr` as before.
The rebuild is NOT bit-identical to the Mac (Metal matmul is not an exact f32 matmul): accepted on quality (proxy ratio), see LESSBYTES.md."""
import math
import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
HAD = 128


def _e4m3_table():
    t = np.zeros(256, np.float32)
    for c in range(256):
        s = -1.0 if c & 128 else 1.0; e = (c >> 3) & 15; m = c & 7
        t[c] = np.nan if (e == 15 and m == 7) else s * (m / 8.0) * 2.0 ** -6 if e == 0 else s * (1 + m / 8.0) * 2.0 ** (e - 7)
    return t


E4M3 = _e4m3_table()


def hadm():
    h = np.ones((1, 1), np.float32)
    while h.shape[0] < HAD:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(HAD)).astype(np.float32)


def _e8m0(s):
    return np.ldexp(np.float32(1.0), s.astype(np.int32) - 127).astype(np.float32)


def dequant_np(p):
    """payload dict of numpy arrays -> f32 [n, k] (the weight in HF orientation [out, in])."""
    f = str(p["fmt"])
    c = p["c"]
    if f == "mxfp4":
        n, kh = c.shape
        v = np.stack([E2M1[c & 15], E2M1[c >> 4]], -1).reshape(n, kh * 2)
        return (v.reshape(n, -1, 32) * _e8m0(p["s"])[..., None]).reshape(n, kh * 2)
    if f == "nvfp4":
        n, kh = c.shape
        v = np.stack([E2M1[c & 15], E2M1[c >> 4]], -1).reshape(n, kh * 2)
        return (v.reshape(n, -1, 16) * E4M3[p["s"]][..., None]).reshape(n, kh * 2) * np.float32(p["g2"])
    if f == "fp8blk":
        w = E4M3[c]; s = p["s"]
        s = _e8m0(s) if str(p["s_kind"]) == "e8m0" else s.astype(np.float32)
        n, k = w.shape; bn, bk = (int(x) for x in p["blk"])
        return w * np.repeat(np.repeat(s, bn, 0)[:n], bk, 1)[:, :k]
    if f == "raw16":
        u = c.astype(np.uint32) << 16 if int(p["bf"]) else None
        return u.view(np.float32) if u is not None else c.view(np.float16).astype(np.float32)
    raise ValueError(f"unknown source format {f}")


def rebuild_np(w, su, sv, g):
    """regularize() recipe in f32 numpy: w [n, k] (HF) + pre-division vectors su [k], sv [n] + scale g -> wr [k, n]."""
    H = hadm(); n, k = w.shape
    x = w.T.astype(np.float32) / sv[None, :]
    x = (x.reshape(k, n // HAD, HAD) @ H).reshape(k, n)
    x = x / su[:, None]
    x = (H @ x.reshape(k // HAD, HAD, n)).reshape(k, n)
    return x * np.float32(g)


def rebuild_torch(w, su, sv, g, dev):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    H = torch.from_numpy(hadm()).to(dev); n, k = w.shape
    x = torch.from_numpy(np.ascontiguousarray(w)).to(dev).T / torch.from_numpy(sv).to(dev)[None, :]
    x = torch.matmul(x.reshape(k, n // HAD, HAD), H).reshape(k, n)
    x = x / torch.from_numpy(su).to(dev)[:, None]
    x = torch.matmul(H, x.reshape(k // HAD, HAD, n)).reshape(k, n)
    return (x * np.float32(g)).contiguous()


def job_arrays(leaves):
    """leaves: [{"p": payload, "su": f32 [k], "sv": f32 [n], "g": float}] -> flat dict of arrays for np.savez (keys f{i}, c{i}, s{i}, ...)."""
    d = {"nleaf": np.array(len(leaves))}
    for i, lf in enumerate(leaves):
        for k, v in lf["p"].items():
            d[f"p{i}_{k}"] = np.array(v)
        d[f"su{i}"] = np.asarray(lf["su"], np.float32); d[f"sv{i}"] = np.asarray(lf["sv"], np.float32); d[f"g{i}"] = np.array(float(lf["g"]), np.float64)
    return d


def load_leaves(z):
    """npz -> [{"w": f32 [n, k] dequantised on the CPU, "su", "sv", "g"}] (the loader thread of the worker does the dequant)."""
    out = []
    for i in range(int(z["nleaf"])):
        p = {k[len(f"p{i}_"):]: z[k] for k in z.files if k.startswith(f"p{i}_")}
        out.append({"w": dequant_np(p), "su": z[f"su{i}"], "sv": z[f"sv{i}"], "g": float(z[f"g{i}"])})
    return out
