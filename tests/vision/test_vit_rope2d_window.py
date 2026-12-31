"""Vision tower vit_rope2d_window (vision_config.model_type "muse_glimmer_vision"): aspect-grid preprocess rule, window permutation,
bilinear position taps (reference values from the pack processor / transformers vision_utils), and a tiny seeded tower run on CPU
against an independent dense reference (explicit attention mask, no shared code with the tower), both torch and MLX when present."""
import json
import os
import struct

import numpy as np
import pytest

from kyojin_core.vision import preprocess as P
from kyojin_core.vision import vit_common as C

# (h, w, resized_h, resized_w): the reference processor's get_aspect_ratio_preserving_size at factor 28, max_tokens 4096
ASPECT = [(1024, 1024, 1036, 1036), (768, 1024, 756, 1008), (480, 640, 476, 644), (224, 224, 224, 224),
          (100, 37, 84, 28), (1, 1, 28, 28), (4000, 3000, 2044, 1540)]


@pytest.mark.parametrize("case", ASPECT)
def test_aspect_resize_reference(case):
    h, w, rh, rw = case
    assert P.aspect_resize(h, w, 28, 4096) == (rh, rw)
    assert (rh // 28) * (rw // 28) <= 4096


def test_aspect_config_from_processor_dict():
    cfg = P.PreprocessConfig.from_dicts({"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "patch_size": 14,
                                         "temporal_patch_size": 2, "merge_size": 2, "max_image_tokens": 4096, "resample": 1})
    assert (cfg.resize, cfg.max_tokens, cfg.min_tokens, cfg.resample) == ("aspect", 4096, 0, 1)
    assert b'"aspect"' in cfg.identity()
    assert P.grid(480, 640, cfg) == ((1, 34, 46), 34 * 46 // 4)


def test_window_plan_reference():
    perm, lens = C.window_plan_np(5, 3, 2)
    assert perm.tolist() == [0, 1, 3, 4, 2, 5, 6, 7, 9, 10, 8, 11, 12, 13, 14]
    assert lens.tolist() == [4, 2, 4, 2, 2, 1]
    perm, lens = C.window_plan_np(4, 4, 2)
    assert perm.tolist() == [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15]
    assert lens.tolist() == [4, 4, 4, 4]


def test_bilinear_taps_match_reference():
    # upsampling the 32-wide table onto 3 patches: interior, ORACLE lo [4, 15, 26], hi [5, 16, 27], frac[0] 0.833333
    taps, wgt = C.axis_taps_np(np.arange(3), 3, 32)
    assert taps[:, 0].tolist() == [4, 15, 26] and taps[:, 1].tolist() == [5, 16, 27]
    assert abs(float(wgt[0, 1]) - 0.833333) < 1e-5 and np.allclose(wgt.sum(1), 1.0)
    # downsampling onto 64 patches: the first lo and last hi corners fall outside the table: clamped index, ZERO weight
    taps, wgt = C.axis_taps_np(np.arange(64), 64, 32)
    assert taps[0, 0] == 0 and wgt[0, 0] == 0.0 and wgt[0, 1] > 0.0
    assert taps[63, 1] == 31 and wgt[63, 1] == 0.0 and wgt[63, 0] > 0.0
    idx, w = C.pos_taps_np(6, 10, 32)
    assert idx.shape == (60, 4) and w.shape == (60, 4) and np.allclose(w.sum(1), 1.0)


# ---------------------------------------------------------------------------------------------------------------- tiny tower
VC = dict(model_type="muse_glimmer_vision", hidden_size=8, num_attention_heads=2, num_hidden_layers=2, intermediate_size=16,
          hidden_act="gelu", layer_norm_eps=1e-5, patch_size=2, patch_temporal=2, merge_size=2, pos_emb_height=2, pos_emb_width=2,
          rope_parameters={"rope_theta": 10000.0, "rope_type": "axial"}, layer_types=["window_attention", "full_attention"])
TEXT = {"rms_norm_eps": 1e-5, "hidden_size": 12}
PP = {"image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5], "patch_size": 2, "temporal_patch_size": 2, "merge_size": 2,
      "max_image_tokens": 16, "resample": 1, "do_normalize": True, "do_rescale": True, "rescale_factor": 1 / 255}
PREFIX = "model.vision_tower."


def _weights(seed=0):
    r = np.random.default_rng(seed)
    H, I, L = VC["hidden_size"], VC["intermediate_size"], VC["num_hidden_layers"]
    n = lambda *s: (r.standard_normal(s) * 0.2).astype(np.float32)     # noqa: E731
    w = {PREFIX + "patch_embedder.patch_embedding.weight": n(H, 2 * 3 * 2 * 2),
         PREFIX + "patch_embedder.position_embedding_table.weight": n(4, H),
         PREFIX + "ln_pre.weight": 1 + n(H), PREFIX + "ln_pre.bias": n(H),
         PREFIX + "ln_post.weight": 1 + n(H), PREFIX + "ln_post.bias": n(H)}
    for i in range(L):
        p = f"{PREFIX}layers.{i}."
        for k in ("q_proj", "k_proj", "v_proj", "proj"):
            w[p + f"attn.{k}.weight"], w[p + f"attn.{k}.bias"] = n(H, H), n(H)
        w[p + "mlp.fc1.weight"], w[p + "mlp.fc1.bias"] = n(I, H), n(I)
        w[p + "mlp.fc2.weight"], w[p + "mlp.fc2.bias"] = n(H, I), n(H)
        for k in ("norm1", "norm2"):
            w[p + f"{k}.weight"], w[p + f"{k}.bias"] = 1 + n(H), n(H)
    w["model.vision_adapter.fc1.weight"] = n(8, 4 * H)
    w["model.vision_adapter.fc2.weight"] = n(8, 8)
    w["model.vision_projection.weight"] = n(TEXT["hidden_size"], 8)
    return w


def _save(path, arrays):
    head, off, blobs = {}, 0, []
    for k, v in arrays.items():
        b = np.ascontiguousarray(v, np.float32).tobytes()
        head[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _pack(tmp_path, weights=None):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "vision_config": VC, "text_config": TEXT,
                                                      "out_hidden_size": 4 * VC["hidden_size"], "projector_hidden_size": 8,
                                                      "projector_hidden_act": "gelu", "image_token_id": 200092}))
    (tmp_path / "processor_config.json").write_text(json.dumps(PP))
    _save(str(tmp_path / "model.safetensors"), weights or _weights())
    return str(tmp_path)


def _image(seed=1):
    r = np.random.default_rng(seed)
    return r.integers(0, 256, (10, 14, 3), dtype=np.uint8)


def _reference(pack_dir, image):
    """independent fp32 reference of the same tower (explicit per-layer masks; no shared helpers)"""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(0)
    w = {k: torch.tensor(v) for k, v in _weights().items()}
    cfg = P.PreprocessConfig.from_dicts(PP)
    cfg = P.PreprocessConfig(**{**cfg.__dict__, "patch_order": "tc", "raster_order": True})
    prep = P.preprocess(image, cfg)
    px = torch.tensor(prep.pixels)
    t, gh, gw = prep.grid_thw
    H, nh, hd = VC["hidden_size"], VC["num_attention_heads"], VC["hidden_size"] // VC["num_attention_heads"]
    x = px @ w[PREFIX + "patch_embedder.patch_embedding.weight"].T
    # bilinear position grid (align_corners=False, zeros): F.interpolate on the 2x2 table
    tab = w[PREFIX + "patch_embedder.position_embedding_table.weight"].T.reshape(1, H, 2, 2)
    interp = F.interpolate(tab.float(), size=(gh, gw), mode="bilinear", align_corners=False,
                           ).permute(0, 2, 3, 1).reshape(gh * gw, H)
    # zero-padding instead of border clamp: zero the taps outside [0, side-1] by masking the border cells that clamp
    side = 2
    src = (torch.arange(gh, dtype=torch.float32) + 0.5) * side / gh - 0.5
    srcw = (torch.arange(gw, dtype=torch.float32) + 0.5) * side / gw - 0.5

    def awk(idx, n, s):
        fl = torch.floor(idx)
        raw = fl[:, None] + torch.tensor([0.0, 1.0])
        taps = raw.long().clamp(0, s - 1)
        wg = (1 - (idx[:, None] - fl[:, None] - torch.tensor([0.0, 1.0])).abs()).clamp(min=0) * ((raw >= 0) & (raw <= s - 1))
        return taps, wg
    ht, hw = awk(src, gh, side)
    wt, ww = awk(srcw, gw, side)
    tab2 = w[PREFIX + "patch_embedder.position_embedding_table.weight"].reshape(side, side, H)
    pos = torch.zeros(gh * gw, H)
    for r in range(gh):
        for c in range(gw):
            acc = 0
            for a in range(2):
                for b in range(2):
                    acc = acc + tab2[ht[r, a], wt[c, b]] * (hw[r, a] * ww[c, b])
            pos[r * gw + c] = acc
    x = x + pos
    x = F.layer_norm(x, (H,), w[PREFIX + "ln_pre.weight"], w[PREFIX + "ln_pre.bias"], VC["layer_norm_eps"])
    # window order: 2x2 windows over the 5x7 patch grid -> simply per-patch attention mask
    win = 2
    hidx = torch.arange(gh * gw) // gw
    widx = torch.arange(gh * gw) % gw
    same_win = (hidx[:, None] // win == hidx[None, :] // win) & (widx[:, None] // win == widx[None, :] // win)
    inv = 1.0 / (VC["rope_parameters"]["rope_theta"] ** (torch.arange(0, hd // 2, 2, dtype=torch.float32) / (hd // 2)))
    ph = torch.tensor((hidx + 1).numpy(), dtype=torch.float32)
    pw = torch.tensor((widx + 1).numpy(), dtype=torch.float32)
    fr = torch.cat([pw[:, None] * inv[None], ph[:, None] * inv[None]], -1)
    fr = torch.cat([fr, fr], -1)
    cos, sin = fr.cos()[:, None], fr.sin()[:, None]

    def rh(v):
        h = v.shape[-1] // 2
        return torch.cat([-v[..., h:], v[..., :h]], -1)
    for i, lt in enumerate(VC["layer_types"]):
        p = f"{PREFIX}layers.{i}."
        yn = F.layer_norm(x, (H,), w[p + "norm1.weight"], w[p + "norm1.bias"], 1e-5)
        q = (yn @ w[p + "attn.q_proj.weight"].T + w[p + "attn.q_proj.bias"]).reshape(-1, nh, hd)
        k = (yn @ w[p + "attn.k_proj.weight"].T + w[p + "attn.k_proj.bias"]).reshape(-1, nh, hd)
        v = (yn @ w[p + "attn.v_proj.weight"].T + w[p + "attn.v_proj.bias"]).reshape(-1, nh, hd)
        q = q * cos + rh(q) * sin
        k = k * cos + rh(k) * sin
        q, k, v = q.permute(1, 0, 2), k.permute(1, 0, 2), v.permute(1, 0, 2)
        sc = (q @ k.transpose(1, 2)) * (hd ** -0.5)
        mask = None if lt == "full_attention" else (~same_win)[None]
        if mask is not None:
            sc = sc.masked_fill(mask, float("-inf"))
        attn = torch.softmax(sc, -1) @ v
        y = attn.permute(1, 0, 2).reshape(-1, H)
        x = x + (y @ w[p + "attn.proj.weight"].T + w[p + "attn.proj.bias"])
        zn = F.layer_norm(x, (H,), w[p + "norm2.weight"], w[p + "norm2.bias"], 1e-5)
        x = x + ((F.gelu(zn @ w[p + "mlp.fc1.weight"].T + w[p + "mlp.fc1.bias"]) @ w[p + "mlp.fc2.weight"].T) + w[p + "mlp.fc2.bias"])
    x = F.layer_norm(x, (H,), w[PREFIX + "ln_post.weight"], w[PREFIX + "ln_post.bias"], VC["layer_norm_eps"])
    m = VC["merge_size"]
    out = []
    for bh in range(gh // m):
        for bw in range(gw // m):
            v = torch.cat([x[(bh * m + a) * gw + bw * m + b] for a in range(m) for b in range(m)])
            out.append(v)
    y = torch.stack(out).reshape(len(out), m * m, H).transpose(1, 2).reshape(len(out), m * m * H)
    y = F.gelu(y @ w["model.vision_adapter.fc1.weight"].T)
    y = F.gelu(y @ w["model.vision_adapter.fc2.weight"].T)
    y = y @ w["model.vision_projection.weight"].T
    y = y * torch.pow(y.pow(2).mean(-1, keepdim=True) + TEXT["rms_norm_eps"], -0.5)
    return y


def test_tiny_tower_matches_reference(tmp_path):
    torch = pytest.importorskip("torch")
    from kyojin_core.vision.base import VisionOut
    pack = _pack(tmp_path)
    from kyojin_core.backends.torch_vision import towers as V
    t = V.Rope2dWindowTower.from_pack(pack, "cpu")
    assert t is not None and t.image_token_id == 200092
    assert t._hw is None                                     # nothing decoded on the host before the first image
    img = _image()
    prep = t.prepare(img)
    assert prep.grid_thw == (1, 6, 8) and prep.pixels.shape[0] == 48 and prep.n_tokens == 12
    o = t.encode(prep)
    assert isinstance(o, VisionOut) and tuple(o.rows.shape) == (prep.n_tokens, TEXT["hidden_size"])
    o2 = t.encode(prep)
    assert torch.equal(o.rows, o2.rows)
    ref = _reference(pack, img)
    got = o.rows.float()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert cos > 0.999 and rel < 2e-2, (cos, rel)


def test_tiny_tower_mlx_matches_torch(tmp_path):
    torch = pytest.importorskip("torch")
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_vision import towers as M
    pack = _pack(tmp_path)
    img = _image()
    from kyojin_core.backends.torch_vision import towers as V
    t = V.Rope2dWindowTower.from_pack(pack, "cpu")
    m = M.MlxRope2dWindowTower.from_pack(pack, "mlx")
    assert m is not None and m.image_token_id == t.image_token_id
    pm, pt = m.prepare(img), t.prepare(img)
    assert pm.grid_thw == pt.grid_thw and np.array_equal(pm.pixels, pt.pixels)
    ot = t.encode(pt).rows.float().numpy()
    om = np.asarray(m.encode(pm).rows, np.float32)
    assert om.shape == ot.shape
    cos = float((om * ot).sum() / (np.linalg.norm(om) * np.linalg.norm(ot)))
    rel = float(np.linalg.norm(om - ot) / np.linalg.norm(ot))
    assert cos > 0.9999 and rel < 2e-2, (cos, rel)


def test_tower_encodes_again_after_release(tmp_path):
    """vision.base calls release() after each chunk's images: the next image must still encode (torch drops the placed copies)"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_vision import towers as V
    t = V.Rope2dWindowTower.from_pack(_pack(tmp_path), "cpu")
    prep = t.prepare(_image())
    first = t.encode(prep).rows
    t.release()
    assert torch.equal(t.encode(prep).rows, first)
