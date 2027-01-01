# SPDX-License-Identifier: MIT
"""graph/vision.py on a pure numpy OpTable (no mlx, no torch): every shared composition against an independent hand-written reference."""
import types

import numpy as np
import pytest

from kyojin_core.graph import vision as V
from kyojin_core.graph import vision_towers as T
from kyojin_core.vision.base import Prepared


class NumpyOps:
    def cast(self, x, dtype): return x.astype("float64" if dtype == "bfloat16" else dtype)     # numpy has no bf16
    def asarray(self, x, dtype=None): return np.asarray(x, dtype)
    def cast_like(self, x, ref): return x.astype(ref.dtype)
    def dtype_of(self, x): return str(x.dtype)
    def permute(self, x, *axes): return x.transpose(axes)
    def concat(self, xs, axis=0): return np.concatenate(xs, axis)
    def stack(self, xs, axis=0): return np.stack(xs, axis)
    def gather(self, x, idx, axis=0): return np.take(x, idx, axis)
    def zeros_like(self, x): return np.zeros_like(x)
    def ssum(self, x, axis=-1): return x.sum(axis, keepdims=True)
    def mean_last(self, x): return x.mean(-1, keepdims=True)
    def rsqrt(self, x): return 1.0 / np.sqrt(x)
    def sigmoid(self, x): return 1.0 / (1.0 + np.exp(-x))
    def silu(self, x): return x / (1.0 + np.exp(-x))
    def gelu_tanh(self, x): return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
    def erf(self, x):
        import math
        return np.vectorize(math.erf, otypes=[x.dtype])(x)
    def clip(self, x, lo, hi): return np.clip(x, lo, hi)
    def linear(self, x, w, bias=None): return x @ w.T if bias is None else x @ w.T + bias
    def rms32(self, x, w, eps): return rms(x, w, eps)
    def softmax(self, x, axis=-1):
        p = np.exp(x - x.max(axis, keepdims=True))
        return p / p.sum(axis, keepdims=True)
    def sdpa(self, q, k, v, mask=None, scale=1.0): return self.softmax(q @ k.swapaxes(-1, -2) * scale) @ v


O = NumpyOps()
RNG = np.random.default_rng(0)


def rand(*shape):
    return RNG.standard_normal(shape) * 0.3


def sdpa(q, k, v):
    s = q @ k.swapaxes(-1, -2) * q.shape[-1] ** -0.5
    p = np.exp(s - s.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True) @ v


def rms(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def half_rot(q, cos, sin):
    a, b = np.split(q, 2, -1)
    return np.concatenate([a, b], -1) * cos + np.concatenate([-b, a], -1) * sin


def ref_attention(q, k, v, segments):
    """q, k, v [N, H, d]: attention inside each row segment"""
    out = np.zeros_like(q)
    for a, b in segments:
        for h in range(q.shape[1]):
            out[a:b, h] = sdpa(q[a:b, h], k[a:b, h], v[a:b, h])
    return out


def test_encoder_layer_order_scale_and_dtype():
    x = rand(4, 6).astype(np.float32)
    got = V.encoder_layer(O, x, norm1=lambda a: a * 2, attend=lambda a: a + 1, norm2=lambda a: a * 3, mlp=lambda a: a - 1,
                          ls1=0.5, ls2=0.25, dt="float32")
    y = x + (2 * x + 1) * 0.5
    np.testing.assert_allclose(got, y + (3 * y - 1) * 0.25, rtol=1e-6)
    assert got.dtype == np.float32


@pytest.mark.parametrize("block", [0, 3, 6, 64])
def test_attention_frames_and_query_blocks(block):
    y, H, d, t = rand(12, 8), 2, 4, 2
    got = V.attention(O, y, qkv=lambda z: (z, z * 0.5, z * 2), rope=lambda z: z,
                      attn=lambda q, k, v: V.query_blocks(O, sdpa, q, k, v, block), proj=lambda a: a, heads=H, hd=d, t=t)
    q = y.reshape(12, H, d)
    np.testing.assert_allclose(got, ref_attention(q, q * 0.5, q * 2, [(0, 6), (6, 12)]).reshape(12, 8), rtol=1e-10)


def test_segment_attn_is_block_diagonal():
    q, k, v = (rand(1, 2, 7, 4) for _ in range(3))
    segs = [(0, 3), (3, 7)]
    got = V.segment_attn(O, sdpa, q, k, v, segs)
    ref = ref_attention(*(a[0].transpose(1, 0, 2) for a in (q, k, v)), segs)
    np.testing.assert_allclose(got[0].transpose(1, 0, 2), ref, rtol=1e-10)


class Lin:
    def __init__(self, w, b=None):
        self.w, self.b, self.nbytes = w, b, w.nbytes

    def __call__(self, x):
        y = x @ self.w.T
        return y if self.b is None else y + self.b


class NumpyVit(V.VitTowerBase):
    o, cd = O, "float64"

    def lin(self, tbl, key, rows=None, bias=None):
        r = slice(*rows) if rows else slice(None)
        b = tbl.get(f"{key}.bias")
        return Lin(tbl[f"{key}.weight"][r], bias if b is None else b[r])

    def dense(self, w, b): return Lin(w, b)
    def norm(self, tbl, key, eps, kind="layer"): return lambda x: rms(x, tbl[f"{key}.weight"], eps)
    def f32(self, a): return a
    keep = f32
    def attn_dtype(self, hd): return self.cd
    def host_patches(self, p): return p
    def trig(self, ang): return np.cos(ang)[:, None], np.sin(ang)[:, None]
    def sdpa(self, q, k, v): return sdpa(q, k, v)
    def flash(self, q): return False
    def tick(self, *arrays): pass


def vit_config(**over):
    from kyojin_core.vision.vit_config import VitConfig
    return VitConfig.from_hf(dict(model_type="qwen3_vl", hidden_size=8, num_heads=2, depth=2, intermediate_size=10, out_hidden_size=6,
                                  patch_size=2, temporal_patch_size=1, spatial_merge_size=2, num_position_embeddings=16,
                                  deepstack_visual_indexes=[0], in_channels=3), norm="rms", **over)


class Table(dict):
    """random weights made on first use; no bias, no separate q / k / v"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg, P, H = cfg, cfg.prefix, cfg.hidden
        self[f"{P}.{cfg.k_patch}.weight"] = rand(H, 3 * cfg.patch * cfg.patch)
        self[f"{P}.{cfg.k_pos}.weight"] = rand(cfg.num_pos_emb, H)

    def __missing__(self, key):
        cfg, H, m = self.cfg, self.cfg.hidden, self.cfg.merge_rows
        if key.endswith(".bias") or ".q_proj." in key:
            raise KeyError(key)
        if "norm" in key:
            w = 1 + rand(H * (m if "deepstack" in key else 1))
        elif f".{cfg.k_qkv}." in key:
            w = rand(3 * H, H)
        elif key.endswith(f"{cfg.k_attn}.{cfg.k_o}.weight"):
            w = rand(H, H)
        elif key.endswith((f"{cfg.k_gate}.weight", f"{cfg.k_up}.weight", f"{cfg.k_fc1}.weight")) and "merger" not in key:
            w = rand(cfg.intermediate, H)
        elif key.endswith((f"{cfg.k_down}.weight", f"{cfg.k_fc2}.weight")) and "merger" not in key:
            w = rand(H, cfg.intermediate)
        else:
            w = rand(cfg.out_hidden, H * m) if key.endswith(f"{cfg.k_mfc1}.weight") else rand(cfg.out_hidden, cfg.out_hidden)
        self[key] = w
        return w

    def get(self, key, default=None):
        if key.endswith(".bias") or ".q_proj." in key:
            return default
        return self[key]


@pytest.mark.parametrize("mlp", ["plain", "swiglu"])
def test_config_vit_forward(mlp):
    cfg = vit_config(mlp=mlp)
    tbl = Table(cfg)
    tower = NumpyVit()
    tower.build(cfg, tbl)
    grid, H, hd = (1, 4, 4), cfg.heads, cfg.head_dim
    patches = rand(16, 3 * cfg.patch * cfg.patch)
    rows, deep = tower.encode(patches, grid)

    from kyojin_core.vision.vit_math import rope_rows_np
    ang = rope_rows_np(grid, hd, 2, cfg.rope_theta, cfg.rope_style, cfg.rope_pos_base, False)
    cos, sin = np.cos(ang)[:, None], np.sin(ang)[:, None]
    P = cfg.prefix
    x = patches @ tbl[f"{P}.{cfg.k_patch}.weight"].T + V.pos_interp(O, tbl[f"{P}.{cfg.k_pos}.weight"], grid, 2, cfg.pos_interp).astype(np.float32)
    act = BM_ACTS[cfg.act]
    taps = []
    for i in range(cfg.depth):
        b = f"{P}.{cfg.k_block}.{i}"
        w = lambda k, b=b: tbl[f"{b}.{k}.weight"]
        z = rms(x, w(cfg.k_norm1), cfg.eps) @ w(f"{cfg.k_attn}.{cfg.k_qkv}").T
        q, k, v = (z[:, j * 8:(j + 1) * 8].reshape(16, H, hd) for j in range(3))
        a = ref_attention(half_rot(q, cos, sin), half_rot(k, cos, sin), v, [(0, 16)])
        x = x + a.reshape(16, 8) @ w(f"{cfg.k_attn}.{cfg.k_o}").T
        y = rms(x, w(cfg.k_norm2), cfg.eps)
        h = act(y @ w(cfg.k_gate).T) * (y @ w(cfg.k_up).T) if mlp == "swiglu" else act(y @ w(cfg.k_fc1).T)
        x = x + h @ w(cfg.k_down if mlp == "swiglu" else cfg.k_fc2).T
        if i == 0:
            taps.append(x)

    def merger(key, rows_in, post):
        nw = tbl[f"{key}.{cfg.k_mnorm}.weight"]
        y = rms(rows_in.reshape(-1, 32), nw, cfg.eps) if post else rms(rows_in, nw, cfg.eps).reshape(-1, 32)
        return act(y @ tbl[f"{key}.{cfg.k_mfc1}.weight"].T) @ tbl[f"{key}.{cfg.k_mfc2}.weight"].T

    np.testing.assert_allclose(rows, merger(f"{P}.{cfg.k_merger}", x, cfg.merger_postshuffle_norm), rtol=1e-8)
    assert len(deep) == 1 and rows.shape == (4, cfg.out_hidden)
    np.testing.assert_allclose(deep[0], merger(f"{P}.{cfg.k_deepstack}.0", taps[0], True), rtol=1e-8)


BM_ACTS = V.BM.vision_acts(O)


def test_patch_merger_tower_forward():
    D, H, m, gh, gw = 8, 2, 2, 4, 2
    hd, N = D // H, gh * gw
    w = {"vision_encoder.patch_conv.weight": rand(D, 12), "vision_encoder.ln_pre.weight": 1 + rand(D),
         "pre_mm_projector_norm.weight": 1 + rand(D), "patch_merger.merging_layer.weight": rand(D, D * m * m),
         "vision_language_adapter.w_in.weight": rand(6, D), "vision_language_adapter.w_out.weight": rand(6, 6)}
    b = "vision_encoder.transformer.layers.0."
    for n in ("wq", "wk", "wv", "wo"):
        w[f"{b}attention.{n}.weight"] = rand(D, D)
    w[b + "attention_norm.weight"], w[b + "ffn_norm.weight"] = 1 + rand(D), 1 + rand(D)
    w[b + "feed_forward.w1.weight"], w[b + "feed_forward.w3.weight"], w[b + "feed_forward.w2.weight"] = rand(10, D), rand(10, D), rand(D, 10)

    class Tower(V.PatchMergerTower):
        o, cd, gelu = O, "float64", "tanh"
        def f32(self, a): return a
        def host(self, a): return a
        def trig(self, ang): return np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        def sdpa(self, q, k, v): return sdpa(q, k, v)
        def flash(self, q): return False
        def tick(self, *arrays): pass

    meta = dict(image_token_id=1, D=D, L=1, heads=H, hd=hd, patch=2, merge=m, max_size=8, theta=100.0, eps=1e-5, eps_out=1e-5, brk=2, end=3)
    t = Tower()
    t.load({}, meta, "id", w.__getitem__, w, None)
    px = rand(N, 12).astype(np.float32)
    got = t.features(px, gh, gw)

    x = rms(px @ w["vision_encoder.patch_conv.weight"].T, w["vision_encoder.ln_pre.weight"], 1e-5)
    cos, sin = t.trig(V._vc.pixtral_rope_angles_np(gh, gw, hd, 100.0))

    def rot(a):
        z = (a.astype(np.float32)[..., 0::2] + 1j * a.astype(np.float32)[..., 1::2]) * (cos + 1j * sin)
        return np.stack([z.real, z.imag], -1).reshape(a.shape)

    h = rms(x, w[b + "attention_norm.weight"], 1e-5)
    q, k, v = ((h @ w[f"{b}attention.{n}.weight"].T).reshape(N, H, hd) for n in ("wq", "wk", "wv"))
    x = x + ref_attention(rot(q), rot(k), v, [(0, N)]).reshape(N, D) @ w[b + "attention.wo.weight"].T
    h = rms(x, w[b + "ffn_norm.weight"], 1e-5)
    x = x + (O.silu((h @ w[b + "feed_forward.w1.weight"].T).astype(np.float32)) * (h @ w[b + "feed_forward.w3.weight"].T)) @ w[b + "feed_forward.w2.weight"].T
    x = rms(x, w["pre_mm_projector_norm.weight"], 1e-5).reshape(gh, gw, D)
    merged = np.stack([x[i:i + m, j:j + m].transpose(2, 0, 1).reshape(-1) for i in range(0, gh, m) for j in range(0, gw, m)])
    y = merged @ w["patch_merger.merging_layer.weight"].T @ w["vision_language_adapter.w_in.weight"].T
    np.testing.assert_allclose(got, O.gelu_tanh(y.astype(np.float32)) @ w["vision_language_adapter.w_out.weight"].T, rtol=1e-4, atol=1e-5)


def test_halfrope_layer():
    N, H, hd = 6, 2, 4
    x, cos, sin = rand(N, 8), np.cos(rand(N, 1, hd // 2)), np.sin(rand(N, 1, hd // 2))
    Wq, Wo, W1, W2 = rand(24, 8), rand(8, 8), rand(12, 8), rand(8, 6)
    got = V.halfrope_layer(O, x, cos=cos, sin=sin, heads=H, hd=hd, norm1=lambda a: a, norm2=lambda a: a, wqkv=Lin(Wq), wo=Lin(Wo),
                           w1=Lin(W1), w2=Lin(W2), attn=sdpa)
    q, k, v = (a.reshape(N, H, hd) for a in np.split(x @ Wq.T, 3, -1))
    c2, s2 = np.tile(cos, 2), np.tile(sin, 2)
    y = x + ref_attention(half_rot(q, c2, s2), half_rot(k, c2, s2), v, [(0, N)]).reshape(N, 8) @ Wo.T
    g, u = np.split(y @ W1.T, 2, -1)
    np.testing.assert_allclose(got, y + (O.silu(g) * u) @ W2.T, rtol=1e-6)    # RoPE runs in fp32


@pytest.mark.parametrize("vh,vw,r", [(6, 6, 3), (5, 7, 3), (1, 4, 3)])
def test_downsample_rows_pads_partial_blocks(vh, vw, r):
    x = rand(vh * vw, 3)
    got = V.downsample_rows(O, x, vh, vw, r)
    ho, wo = -(-vh // r), -(-vw // r)
    grid = np.zeros((ho * r, wo * r, 3))
    grid[:vh, :vw] = x.reshape(vh, vw, 3)
    np.testing.assert_array_equal(got, np.stack([grid[i * r:(i + 1) * r, j * r:(j + 1) * r].transpose(2, 0, 1).reshape(-1) for i in range(ho) for j in range(wo)]))


def test_marker_rows():
    x, start, nl, end = rand(6, 4), rand(4), rand(4), rand(4)
    got = V.marker_rows(O, x, 2, 3, start, nl, end)
    np.testing.assert_array_equal(got, np.stack([start, *x[:3], nl, *x[3:], nl, end]))


def test_window_tower():
    c = dict(heads=2, head_dim=4, hidden=8, eps=1e-5, eps_text=1e-5, merge=2, theta=100.0, layer_types=["window_attention", "full_attention"])
    gh, gw, side, n = 4, 6, 4, 24
    ln = lambda x, w, b, eps: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) * w + b
    lin = O.linear
    leaf = types.SimpleNamespace(o=O, to_dev=lambda a: a, host=lambda a: a, ln=ln, sdpa=sdpa, flash=lambda q: False,
                                 trig=lambda a: (np.cos(a)[:, None, :], np.sin(a)[:, None, :]))
    layer = lambda: {**{f"{p}w": rand(8, 8) for p in "qkvp"}, **{f"{p}b": rand(8) for p in "qkvp"}, "n1w": 1 + rand(8), "n1b": rand(8),
                     "n2w": 1 + rand(8), "n2b": rand(8), "f1w": rand(10, 8), "f1b": rand(10), "f2w": rand(8, 10), "f2b": rand(8)}
    w = dict(patch_w=rand(8, 12), pos=rand(side * side, 8), ln_pre=(1 + rand(8), rand(8)), ln_post=(1 + rand(8), rand(8)),
             layers=[layer(), layer()], fc1=rand(5, 32), fc2=rand(5, 5), proj=rand(7, 5))
    px = rand(n, 12)
    got = V.window_tower(leaf, px, w, c, gh, gw, side)

    idx, wgt = V._vc.pos_taps_np(gh, gw, side)
    x = ln(px @ w["patch_w"].T + (w["pos"][idx] * wgt[:, :, None]).sum(1), *w["ln_pre"], 1e-5)
    perm, lens = V._vc.window_plan_np(gh, gw, side)
    x = x[perm]
    fq = V._vc.rope2d_window_freqs_np(gh, gw, perm, 4, 100.0)
    cos, sin = np.cos(fq)[:, None, :], np.sin(fq)[:, None, :]
    for i, l in enumerate(w["layers"]):
        h = ln(x, l["n1w"], l["n1b"], 1e-5)
        q, k, v = (lin(h, l[f"{p}w"], l[f"{p}b"]).reshape(n, 2, 4) for p in "qkv")
        a = ref_attention(half_rot(q, cos, sin), half_rot(k, cos, sin), v, V._vc.window_segments(lens) if i == 0 else [(0, n)])
        x = x + lin(a.reshape(n, 8), l["pw"], l["pb"])
        h = ln(x, l["n2w"], l["n2b"], 1e-5)
        x = x + lin(O.erf(lin(h, l["f1w"], l["f1b"]) / np.sqrt(2)) * 0.5 * lin(h, l["f1w"], l["f1b"]) + 0.5 * lin(h, l["f1w"], l["f1b"]),
                    l["f2w"], l["f2b"])
    x = ln(x[np.argsort(perm)], *w["ln_post"], 1e-5)
    x = x[V._vc.merge_shuffle_idx(gh, gw, 2)].reshape(6, 4, 8).transpose(0, 2, 1).reshape(6, 32)
    gelu = lambda a: 0.5 * a * (1 + O.erf(a / np.sqrt(2)))
    y = gelu(gelu(x @ w["fc1"].T) @ w["fc2"].T) @ w["proj"].T
    y = y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-5)
    np.testing.assert_allclose(got, y, rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------------------------------------------- graph/vision_towers.py
class NumpyLeaf(T.VisionLeaf):
    o = O
    cos, sin = staticmethod(np.cos), staticmethod(np.sin)
    freed = 0

    def device(self, name): return name
    def host(self, a): return a
    def place(self, a, dtype): return a.astype("float64" if dtype == "bfloat16" else dtype)
    def dense_weight(self, tbl, key): return tbl.get(f"{key}.weight")
    def free(self): self.freed += 1


def test_lin_slices_the_fused_weight_and_prefers_the_table_bias():
    leaf, w, b, x = NumpyLeaf(), rand(12, 4), rand(12), rand(3, 4)
    fused = T.Lin(leaf, {"a.weight": w, "a.bias": b}, "a", "float64", rows=(4, 8))
    np.testing.assert_allclose(fused(x), x @ w[4:8].T + b[4:8].astype(np.float32), rtol=1e-6)
    given = T.Lin(leaf, {"a.weight": w}, "a", "float64", rows=(4, 8), bias=b[:4])          # an already sliced fallback bias
    np.testing.assert_allclose(given(x), x @ w[4:8].T + b[:4].astype(np.float32), rtol=1e-6)
    assert given.fallback == 0 and given.nbytes == w[4:8].nbytes + 16
    with pytest.raises(KeyError):
        T.Lin(leaf, {}, "missing", "float64")


def test_half_rope_tower_encode_and_release():
    from kyojin_core.vision.halfrope_prep import VisionConfig, rope_angles_np
    cfg = VisionConfig(hidden=6, image_token_id=3, layers=2, dim=8, heads=2, inter=10, patch=2, down=2)
    w = {"vision.patch_embed.proj.weight": rand(8, 12), "vision.norm.weight": 1 + rand(8),
         "aligner.w1.weight": rand(6, 32), "aligner.w2.weight": rand(6, 6), "aligner.w2.bias": rand(6),
         "image_start": rand(6), "image_newline": rand(6), "image_end": rand(6)}
    for i in range(2):
        p = f"vision.blocks.{i}."
        w.update({p + "norm1.weight": 1 + rand(8), p + "norm2.weight": 1 + rand(8), p + "attn.wqkv.weight": rand(24, 8),
                  p + "attn.wo.weight": rand(8, 8), p + "mlp.w1.weight": rand(20, 8), p + "mlp.w2.weight": rand(8, 10)})

    class Tower(NumpyLeaf, T.HalfRopeTower):
        pass

    t = Tower("dir", cfg, "weights")
    t._tower = w
    px, (vh, vw) = rand(12, 12), (3, 4)
    got = t.encode(Prepared(px, (1, vh, vw), 8, b""))

    ang = rope_angles_np(vh, vw, 2, cfg.rope_theta)
    cos, sin = np.tile(np.cos(ang)[:, None], 2), np.tile(np.sin(ang)[:, None], 2)
    x = px @ w["vision.patch_embed.proj.weight"].T
    for i in range(2):
        g = lambda n, i=i: w[f"vision.blocks.{i}.{n}.weight"]
        q, k, v = (a.reshape(12, 2, 4) for a in np.split(rms(x, g("norm1")) @ g("attn.wqkv").T, 3, -1))
        x = x + ref_attention(half_rot(q, cos, sin), half_rot(k, cos, sin), v, [(0, 12)]).reshape(12, 8) @ g("attn.wo").T
        a, b = np.split(rms(x, g("norm2")) @ g("mlp.w1").T, 2, -1)
        x = x + (O.silu(a) * b) @ g("mlp.w2").T
    x = V.downsample_rows(O, rms(x, w["vision.norm.weight"]), vh, vw, 2) @ w["aligner.w1.weight"].T
    x = 0.5 * x * (1.0 + O.erf(x / np.sqrt(2.0))) @ w["aligner.w2.weight"].T + w["aligner.w2.bias"]
    want = V.marker_rows(O, x, 2, 2, w["image_start"], w["image_newline"], w["image_end"])
    np.testing.assert_allclose(got.rows, want, rtol=1e-5, atol=1e-6)                        # RoPE runs in fp32
    t.release()
    assert t._tower is None and t.freed == 1


# ---------------------------------------------------------------------------------------------------------------- image rows in the trunk
ROUTER = np.eye(4)
ROUTE_KW = dict(top_k=1, score="sigmoid", norm=True, scale=1.0)


def np_route(x, *, router, bias, top_k, **_):
    sel = np.argsort(-(x @ router.T + bias), axis=-1, kind="stable")[:, :top_k]
    return sel, np.ones(sel.shape) * bias[sel]


def np_experts(x, sel, w, **_):
    return x + sel[:, :1]


class Ex:
    """the two members of graph.exec.Executor the hook reads"""
    def __init__(self, block, weights, tables):
        node = types.SimpleNamespace(id="l0.moe", block=block, weights=weights)
        self.g, self.w = types.SimpleNamespace(nodes=[node]), tables.get
        self.be = types.SimpleNamespace(moe_route=np_route, moe_experts=np_experts)


def span(start, end, row_bias=True):
    tower = types.SimpleNamespace(ROW_BIAS=row_bias)
    return types.SimpleNamespace(start=start, end=end, vision=types.SimpleNamespace(tower=tower))


BIAS, BIAS_VL = np.array([9.0, 0, 0, 0]), np.array([0, 9.0, 0, 0])
TABLES = {"l0.router.bias": BIAS, "l0.router.bias_vl": BIAS_VL}


@pytest.mark.parametrize("rows,image", [(6, (2, 3)), (3, (0,))])      # the whole chunk / its tail rows only
def test_image_rows_route_with_the_image_bias(rows, image):
    from kyojin_core.vision.graph_hook import route_wraps
    ex = Ex("moe_route", {"bias": "l0.router.bias"}, TABLES)
    wrap = route_wraps(ex, [span(102, 104)], 100, 6)["l0.moe"]      # chunk rows 2, 3 are image rows
    x = np.zeros((rows, 4))
    sel, w = wrap(None, (x,), dict(ROUTE_KW, router=ROUTER, bias=BIAS))
    assert sel[:, 0].tolist() == [1 if i in image else 0 for i in range(rows)]
    assert np.array_equal(w, np.full((rows, 1), 9.0))


def test_fused_decode_site_routes_the_image_rows():
    from kyojin_core.vision.graph_hook import route_wraps
    ex = Ex("moe_decode", {"bias": "l0.router.bias"}, TABLES)
    wrap = route_wraps(ex, [span(1, 3)], 0, 4)["l0.moe"]
    x = np.zeros((4, 4))
    sel, _, y = wrap(None, (x,), dict(ROUTE_KW, router=ROUTER, bias=BIAS, experts="moe_experts"))
    assert sel[:, 0].tolist() == [0, 1, 1, 0] and y[:, 0].tolist() == [0, 1, 1, 0]


def test_missing_image_bias_is_loud_only_for_towers_that_need_it():
    from kyojin_core.vision.base import VisionError
    from kyojin_core.vision.graph_hook import route_wraps
    ex = Ex("moe_route", {"bias": "l0.router.bias"}, {"l0.router.bias": BIAS})
    assert route_wraps(ex, [span(0, 2, row_bias=False)], 0, 4) == {}
    with pytest.raises(VisionError, match="bias_vl"):
        route_wraps(ex, [span(0, 2)], 0, 4)


def test_executor_around_replaces_one_block_call():
    from kyojin_core.graph.exec import Executor
    from kyojin_core.graph.spec import Graph, Node
    g = Graph("t", {}, ("x", "y"), ("z",), [Node("a", "add", ("x", "y"), ("z",), {}, {})])
    be = types.SimpleNamespace(add=lambda a, b: a + b, name="np")
    ex = Executor.__new__(Executor)
    ex.be, ex.w, ex.patch, ex.hook, ex.capture, ex._node_aware = be, {}.get, {}, None, set(), False
    ex.g = g
    vals = {"x": np.ones(2), "y": np.ones(2)}
    ex._run_node(g.nodes[0], vals)
    assert vals["z"].tolist() == [2, 2]
    ex.around = {"a": lambda call, ins, kw: call(*ins) * 10}
    ex._run_node(g.nodes[0], vals)
    assert vals["z"].tolist() == [20, 20]
