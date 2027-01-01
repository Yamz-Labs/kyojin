# SPDX-License-Identifier: MIT
"""Backend-neutral (pure Python / NumPy) vision tower helpers shared by the torch and MLX towers.

Holds config parsing & validation, patch grid math, 2-D RoPE angle/frequency tables, window permutation &
segment boundaries, bilinear position-table resampling, spatial merge/unmerge indices, weight-name lookup,
quantized dense row decoding (NVFP4 / MXFP8 / BF16 / F32 / F16), and pack metadata helpers.
No torch or mlx imports.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kyojin_core.vision.base import VisionError, VisionOut, drive, image_token_id, pack_config, vision_config
from kyojin_core.vision.vit_config import VitConfig
from kyojin_core.vision.vit_math import src_coords
from kyojin_core.weights import mxfp8, nvfp4
from kyojin_core.vision.tables import sidecar_files
from kyojin_core.weights.safetensors import open_set, raw

ROPE2D_WIN_PREFIXES = ("vision_tower.", "vision_adapter.", "vision_projection.")


# ---------------------------------------------------------------------------------------------------------------- grid & spatial merge
def merge_shuffle_idx(gh: int, gw: int, merge: int, grouped: bool = False) -> np.ndarray:
    """Patch permutation into (gh // merge, gw // merge, merge, merge) block-grouped order."""
    idx = np.arange(gh * gw).reshape(gh // merge, merge, gw // merge, merge).transpose(0, 2, 1, 3)
    return idx.reshape(-1, merge * merge) if grouped else idx.reshape(-1)


def check_still_grid(grid_thw, merge: int) -> tuple[int, int, int]:
    """Validate still-image grid (t == 1) and merge divisibility; return (t, gh, gw)."""
    t, gh, gw = (int(v) for v in grid_thw)
    if t != 1:
        raise VisionError("vision tower encodes still images (t=1)")
    if gh % merge or gw % merge:
        raise VisionError(f"patch grid {(gh, gw)} not a multiple of merge {merge}")
    return t, gh, gw


# ---------------------------------------------------------------------------------------------------------------- generic ViT (Qwen / GLM / CLIP)
def rope_angles_merge_np(grid, head_dim: int, merge: int, theta: float) -> np.ndarray:
    """Per patch (merge-group order) the (row, col) rotary angles [N, head_dim / 2] float32."""
    t, h, w = (int(v) for v in grid)
    hp = np.broadcast_to(np.arange(h)[:, None], (h, w)).reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    wp = np.broadcast_to(np.arange(w)[None, :], (h, w)).reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
    ids = np.tile(np.stack([hp, wp], -1), (t, 1))
    dim = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    freqs = np.outer(np.arange(max(h, w), dtype=np.float32), inv)
    return freqs[ids].reshape(ids.shape[0], -1).astype(np.float32)


def pos_embed_idx_np(n_table: int, grid, merge: int, mode: str = "linspace") -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(4 gather indexes, 4 weights) of the bilinear resample of a side x side table to (h, w), merge-group order."""
    t, h, w = (int(v) for v in grid)
    side = int(round(n_table ** 0.5))
    hi, wi = src_coords(h, side, mode), src_coords(w, side, mode)
    hf, wf = np.minimum(hi.astype(np.int32), side - 1), np.minimum(wi.astype(np.int32), side - 1)
    hc, wc = np.minimum(hf + 1, side - 1), np.minimum(wf + 1, side - 1)
    dh, dw = hi - hf, wi - wf
    bh, bhc = hf * side, hc * side
    idx = [(bh[:, None] + wf[None]).ravel(), (bh[:, None] + wc[None]).ravel(),
           (bhc[:, None] + wf[None]).ravel(), (bhc[:, None] + wc[None]).ravel()]
    wts = [((1 - dh)[:, None] * (1 - dw)[None]).ravel(), ((1 - dh)[:, None] * dw[None]).ravel(),
           (dh[:, None] * (1 - dw)[None]).ravel(), (dh[:, None] * dw[None]).ravel()]

    def order(a):
        return np.tile(a, t).reshape(t, h // merge, merge, w // merge, merge).transpose(0, 1, 3, 2, 4).reshape(-1)

    return [order(i) for i in idx], [order(x) for x in wts]


def vit_pack_files(pack_dir: str, prefix: str) -> list[str]:
    """Sorted safetensors shard names in `pack_dir` that hold keys starting with `prefix.`."""
    idx = os.path.join(pack_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        body = sorted({f for k, f in wm.items() if k.startswith(prefix + ".")})
    else:
        body = sorted(f for f in os.listdir(pack_dir) if f.endswith(".safetensors") and f.startswith("model"))
    side = sidecar_files(pack_dir)
    return side + [f for f in body if f not in side]


def vit_contract_meta(pack_dir: str):
    """from_pack metadata of the config-driven ViT: (cfg, vcfg, base, tid, pp, mrope) or None."""
    from kyojin_core.vision.preprocess import PreprocessConfig
    vc = vision_config(pack_dir)
    if not vc:
        return None
    base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
    cfg = pack_config(pack_dir)
    vcfg = VitConfig.from_hf(vc)
    tid = image_token_id(pack_dir, cfg)
    if tid is None:
        return None
    from kyojin_core.graph.mrope import section
    return cfg, vcfg, base, tid, PreprocessConfig.for_tower(pack_dir, vc, vcfg), section(cfg) is not None


def qkv_key_specs(tbl, attn_prefix: str, k_qkv: str, hidden: int, qkv_bias_from_fused: bool) -> list[tuple]:
    """Return 3 (key, rows_slice_or_None, bias_slice_or_None) tuples for split q/k/v or fused qkv."""
    if tbl.get(f"{attn_prefix}.q_proj.weight") is not None or tbl.get(f"{attn_prefix}.q_proj.trellis") is not None:
        fb = tbl.get(f"{attn_prefix}.{k_qkv}.bias") if qkv_bias_from_fused else None
        return [(f"{attn_prefix}.{n}", None, None if fb is None else fb[j * hidden:(j + 1) * hidden])
                for j, n in enumerate(("q_proj", "k_proj", "v_proj"))]
    return [(f"{attn_prefix}.{k_qkv}", (j * hidden, (j + 1) * hidden), None) for j in range(3)]


# ---------------------------------------------------------------------------------------------------------------- Pixtral (Mistral 5 / NemoChonk)
def pixtral_rope_angles_np(h: int, w: int, head_dim: int, theta: float) -> np.ndarray:
    """[h * w, head_dim / 2] float32: row angles on even frequencies, column angles on odd ones (precompute_freqs_cis_2d)."""
    fr = (1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))).astype(np.float32)
    ah = np.outer(np.arange(h, dtype=np.float32), fr[::2]).astype(np.float32)
    aw = np.outer(np.arange(w, dtype=np.float32), fr[1::2]).astype(np.float32)
    return np.concatenate([np.broadcast_to(ah[:, None, :], (h, w, ah.shape[1])),
                           np.broadcast_to(aw[None, :, :], (h, w, aw.shape[1]))], -1).reshape(h * w, -1)


def parse_pixtral_config(vc: dict, image_token_id: int, tok_rows: dict | None) -> dict:
    """Parse and validate Pixtral vision_config metadata shared by torch and MLX towers."""
    D, L = int(vc["hidden_size"]), int(vc["num_hidden_layers"])
    heads = int(vc["num_attention_heads"])
    merge = int(vc.get("spatial_merge_size", 1))
    if merge > 1 and vc.get("mm_projector_id", "patch_merge") != "patch_merge":
        raise VisionError(f"vision: mm_projector_id {vc.get('mm_projector_id')!r} is not supported")
    brk = int(vc.get("image_break_token_id", -1))
    end = int(vc.get("image_end_token_id", -1))
    rows = tok_rows or {}
    if brk not in rows or end not in rows:
        raise VisionError("vision: the BREAK / END token embedding rows are missing")
    return dict(
        image_token_id=int(image_token_id), D=D, L=L, heads=heads, hd=D // heads,
        patch=int(vc["patch_size"]), merge=merge,
        max_size=int(vc.get("max_image_size") or vc.get("image_size")),
        theta=float(vc.get("rope_theta", 10000.0)), eps=1e-5,
        eps_out=float(vc.get("norm_eps", 1e-5)),
        gelu_tanh=bool(vc.get("projector_gelu_tanh_approximate")),
        brk=brk, end=end,
    )


# ---------------------------------------------------------------------------------------------------------------- rope2d-window (muse_glimmer_vision)
def filter_vision_infos(infos: dict) -> dict:
    """{key from `vision_tower.` / `vision_adapter.` / `vision_projection.` on: StInfo} (drops optional `model.` prefix)."""
    out = {}
    for k, info in infos.items():
        i = k.find("vision_")
        if i >= 0 and (s := k[i:]).startswith(ROPE2D_WIN_PREFIXES):
            out[s] = info
    return out


def axis_taps_np(index: np.ndarray, size: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear taps + weights along one axis of a `side`-long table resampled to `size` (align_corners=False, zero padding)."""
    src = (index.astype(np.float32) + np.float32(0.5)) * np.float32(side) / np.float32(size) - np.float32(0.5)
    floor = np.floor(src)
    off = np.array([0, 1], np.int64)
    raw_taps = floor.astype(np.int64)[:, None] + off
    taps = np.clip(raw_taps, 0, side - 1)
    dist = np.abs(src[:, None] - floor[:, None] - off.astype(np.float32))
    w = np.clip(np.float32(1.0) - dist, 0.0, None) * ((raw_taps >= 0) & (raw_taps <= side - 1))
    return taps, w.astype(np.float32)


def pos_taps_np(gh: int, gw: int, side: int) -> tuple[np.ndarray, np.ndarray]:
    """(indices int64 [N, 4], weights float32 [N, 4]) bilinear resample of a `side` x `side` position table to (gh, gw)."""
    n = gh * gw
    i = np.arange(n)
    ht, hw = axis_taps_np(i // gw, gh, side)
    wt, ww = axis_taps_np(i % gw, gw, side)
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(n, 4)
    wgt = (hw[:, :, None] * ww[:, None, :]).reshape(n, 4)
    return idx.astype(np.int64), wgt


def window_plan_np(gh: int, gw: int, win: int) -> tuple[np.ndarray, np.ndarray]:
    """(perm int64 [N], lengths int64 [n_win]): token order grouped by 2-D win x win blocks in row-major order."""
    perm, lens = [], []
    for h0 in range(0, gh, win):
        for w0 in range(0, gw, win):
            hh, ww = min(win, gh - h0), min(win, gw - w0)
            perm.append(((np.arange(h0, h0 + hh)[:, None] * gw) + np.arange(w0, w0 + ww)[None, :]).reshape(-1))
            lens.append(hh * ww)
    return np.concatenate(perm).astype(np.int64), np.array(lens, np.int64)


def window_segments(lens) -> list[tuple[int, int]]:
    """Convert window lengths to contiguous (start, end) slice tuples."""
    segs, a = [], 0
    for ln in (lens.tolist() if hasattr(lens, "tolist") else lens):
        segs.append((a, a + ln))
        a += ln
    return segs


def rope2d_window_freqs_np(gh: int, gw: int, perm: np.ndarray, head_dim: int, theta: float) -> np.ndarray:
    """2-D axial RoPE frequencies [N, head_dim] float32 in window-permuted order: (h, w) -> (w + 1, h + 1), duplicated to head_dim."""
    n = gh * gw
    inv = (1.0 / (theta ** (np.arange(0, head_dim // 2, 2, dtype=np.float32) / (head_dim // 2)))).astype(np.float32)
    ar = np.arange(n)
    pos_ids = np.stack([((ar % gw) + 1).astype(np.float32), ((ar // gw) + 1).astype(np.float32)], -1)[perm]
    fq = (pos_ids[:, :, None] * inv[None, None, :]).reshape(n, -1)
    return np.concatenate((fq, fq), axis=-1).astype(np.float32)


def parse_rope2d_window_config(cfg: dict, vc: dict) -> dict:
    """Parse and validate config.json / vision_config for the axial 2-D RoPE window/full ViT tower."""
    hidden = int(vc["hidden_size"])
    heads = int(vc["num_attention_heads"])
    head_dim = int(vc.get("head_dim") or hidden // heads)
    n_layers = int(vc["num_hidden_layers"])
    inter = int(vc["intermediate_size"])
    patch = int(vc["patch_size"])
    temporal = int(vc.get("patch_temporal", 2))
    merge = int(vc.get("merge_size", 2))
    if str(vc.get("hidden_act", "gelu")) != "gelu":
        raise VisionError(f"vision hidden_act {vc.get('hidden_act')!r} (only exact gelu)")
    side = int(vc["pos_emb_height"])
    if side != int(vc.get("pos_emb_width", side)):
        raise VisionError("vision position table is not square")
    theta = float((vc.get("rope_parameters") or {}).get("rope_theta", 10000.0))
    layer_types = list(vc.get("layer_types") or [])
    if len(layer_types) != n_layers:
        raise VisionError(f"vision layer_types has {len(layer_types)} entries for {n_layers} layers")
    for t in layer_types:
        if t not in ("window_attention", "full_attention"):
            raise VisionError(f"vision layer type {t!r}")
    eps = float(vc.get("layer_norm_eps", 1e-5))
    text_cfg = cfg.get("text_config") or {}
    adapter_in = int(cfg.get("out_hidden_size", merge * merge * hidden))
    proj_hidden = int(cfg["projector_hidden_size"])
    text_hidden = int(text_cfg.get("hidden_size", adapter_in))
    if str(cfg.get("projector_hidden_act", "gelu")) != "gelu":
        raise VisionError(f"projector_hidden_act {cfg.get('projector_hidden_act')!r} (only exact gelu)")
    eps_text = float(text_cfg.get("rms_norm_eps", 1e-5))
    return dict(
        hidden=hidden, heads=heads, head_dim=head_dim, n_layers=n_layers, inter=inter,
        patch=patch, temporal=temporal, merge=merge, side=side, theta=theta, eps=eps,
        adapter_in=adapter_in, proj_hidden=proj_hidden, text_hidden=text_hidden,
        eps_text=eps_text, layer_types=layer_types,
    )


def rope2d_window_preprocess(base: str, vc: dict):  # PreprocessConfig of the rope2d-window tower (raster order, channel-major temporal patches, aspect resize); shared torch / MLX
    from dataclasses import replace
    from kyojin_core.vision.preprocess import PreprocessConfig
    pp = replace(PreprocessConfig.from_pack(base, vc), patch_order="tc", raster_order=True, resize="aspect")
    if pp.max_tokens <= 0:
        raise VisionError("vision pack without max_image_tokens in processor_config.json")
    return pp


def vision_out(rows, prepared, deep=None, deep_layers=()) -> VisionOut:  # the one rows-vs-tokens contract check + VisionOut of every tower encode (torch and MLX)
    if rows.shape[0] != prepared.n_tokens:
        raise VisionError(f"vision tower returned {rows.shape[0]} rows for {prepared.n_tokens} tokens")
    return VisionOut(rows, deep or None, deep_layers if deep else ())


def bf16_bits(a: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bit patterns (round to nearest even, matching torch.bfloat16)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def weight_encoding(idx: dict, name: str) -> str | None:
    """how decode_weight_bf16_np reads the matrix `name` ("nvfp4", "mxfp8" or its dense dtype); None: it does not"""
    base = name[:-len(".weight")]
    if base + ".weight_scale" in idx and base + ".weight_scale_2" in idx:
        return "nvfp4"
    sk = base + ".weight_scale_inv"
    if idx[name].fmt == "f8_e4m3" and sk in idx and idx[sk].fmt == "u8":
        return "mxfp8"
    return idx[name].fmt if idx[name].fmt in ("bf16", "f32", "f16") else None


def window_reads(idx: dict, name: str) -> bool:
    """what load_rope2d_window_weights_np decodes: the matrices in any encoding of decode_weight_bf16_np, the position table and the rest dense"""
    if name.endswith(".weight") and len(idx[name].shape) == 2 and not name.endswith(".position_embedding_table.weight"):
        return weight_encoding(idx, name) is not None
    return idx[name].fmt in ("bf16", "f32", "f16")


def decode_weight_bf16_np(idx: dict, name: str) -> np.ndarray:
    """Decode one 2-D vision weight to host BF16 bits (uint16 [N, K]) from NVFP4, MXFP8, or dense BF16/F32/F16."""
    wi = idx[name]
    if len(wi.shape) != 2:
        raise VisionError(f"vision weight {name}: shape {wi.shape}")
    n = int(wi.shape[0])
    base = name[:-len(".weight")]
    enc = weight_encoding(idx, name)
    if enc == "nvfp4":
        k = int(wi.shape[1]) * 2
        w, s = raw(wi), raw(idx[base + ".weight_scale"])
        g = float(np.frombuffer(raw(idx[base + ".weight_scale_2"])[:4].tobytes(), np.float32)[0])
        if w.shape != (n, k // 2) or s.shape != (n, k // 16):
            raise VisionError(f"vision weight {name}: nvfp4 parts {w.shape} {s.shape} do not match {(n, k)}")
        out = np.empty((n, k), np.uint16)
        for lo in range(0, n, 1024):
            hi = min(n, lo + 1024)
            out[lo:hi] = bf16_bits(nvfp4.dense_rows(w, s, g, lo, hi))
        return out
    sk = base + ".weight_scale_inv"
    if enc == "mxfp8":
        k = int(wi.shape[1])
        q, s = raw(wi), raw(idx[sk])
        if s.shape != (n, k // 32):
            raise VisionError(f"vision weight {name}: mxfp8 scale {s.shape} do not match {(n, k)} (group 32)")
        out = np.empty((n, k), np.uint16)
        for lo in range(0, n, 1024):
            hi = min(n, lo + 1024)
            out[lo:hi] = bf16_bits(mxfp8.dense_rows(q, s, lo, hi))
        return out
    b = raw(wi).tobytes()
    if enc == "bf16":
        return np.frombuffer(b, np.uint16).reshape(wi.shape).copy()
    if enc in ("f32", "f16"):
        return bf16_bits(np.frombuffer(b, np.float32 if wi.fmt == "f32" else np.float16).astype(np.float32).reshape(wi.shape))
    raise VisionError(f"vision weight {name}: unsupported encoding {wi.fmt}")


def decode_dense_np(idx: dict, name: str, dtype: str = "f32") -> np.ndarray:
    """Decode one dense tensor (BF16 / F32 / F16) as numpy float32 (dtype='f32') or uint16 BF16 bits (dtype='bf16')."""
    info = idx[name]
    b = raw(info).tobytes()
    if info.fmt == "bf16":
        u = np.frombuffer(b, np.uint16).reshape(info.shape)
        if dtype == "bf16":
            return u.copy()
        return (u.astype(np.uint32) << 16).view(np.float32).copy()
    if info.fmt in ("f32", "f16"):
        a = np.frombuffer(b, np.float32 if info.fmt == "f32" else np.float16).astype(np.float32).reshape(info.shape)
        return bf16_bits(a) if dtype == "bf16" else a.copy()
    raise VisionError(f"vision tensor {info.name}: dense dtype {info.fmt}")


DECODE_THREADS = 4                  # the matrices of one layer are decoded side by side (numpy frees the GIL)


def rope2d_window_weight_steps(idx: dict, c: dict):
    """load_rope2d_window_weights_np as a generator: a yield after each transformer layer, the host arrays returned. Decoding quantized
    weights takes seconds, and the engine thread decodes text between two yields."""
    P = "vision_tower."
    g = lambda k: decode_weight_bf16_np(idx, k)
    v = lambda k: decode_dense_np(idx, k, "f32")
    hw = dict(
        patch_w=g(P + "patch_embedder.patch_embedding.weight"),
        pos=decode_dense_np(idx, P + "patch_embedder.position_embedding_table.weight", "bf16"),
        ln_pre=(v(P + "ln_pre.weight"), v(P + "ln_pre.bias")),
        ln_post=(v(P + "ln_post.weight"), v(P + "ln_post.bias")),
        layers=[],
    )
    mats = (("qw", "attn.q_proj"), ("kw", "attn.k_proj"), ("vw", "attn.v_proj"), ("pw", "attn.proj"), ("f1w", "mlp.fc1"), ("f2w", "mlp.fc2"))
    with ThreadPoolExecutor(min(DECODE_THREADS, os.cpu_count() or 1)) as pool:
        for i in range(c["n_layers"]):
            yield
            pre = f"{P}layers.{i}."
            lyr = dict(zip((k for k, _ in mats), pool.map(g, (pre + m + ".weight" for _, m in mats))))
            lyr.update({k[:-1] + "b": v(pre + m + ".bias") for k, m in mats})
            lyr.update(n1w=v(pre + "norm1.weight"), n1b=v(pre + "norm1.bias"), n2w=v(pre + "norm2.weight"), n2b=v(pre + "norm2.bias"))
            hw["layers"].append(lyr)
    yield
    hw.update(fc1=g("vision_adapter.fc1.weight"), fc2=g("vision_adapter.fc2.weight"), proj=g("vision_projection.weight"))
    h, t, p, m = c["hidden"], c["temporal"], c["patch"], c["merge"]
    if hw["patch_w"].shape != (h, t * 3 * p * p):
        raise VisionError(f"vision patch embedding {hw['patch_w'].shape} != {(h, t * 3 * p * p)}")
    if hw["pos"].shape != (c["side"] * c["side"], h):
        raise VisionError(f"vision position table {hw['pos'].shape} != {(c['side'] * c['side'], h)}")
    if hw["fc1"].shape != (c["proj_hidden"], c["adapter_in"]) or c["adapter_in"] != m * m * h:
        raise VisionError(f"vision adapter fc1 {hw['fc1'].shape} != {(c['proj_hidden'], m * m * h)}")
    if hw["fc2"].shape != (c["proj_hidden"], c["proj_hidden"]):
        raise VisionError(f"vision adapter fc2 {hw['fc2'].shape} != {(c['proj_hidden'], c['proj_hidden'])}")
    if hw["proj"].shape != (c["text_hidden"], c["proj_hidden"]):
        raise VisionError(f"vision projection {hw['proj'].shape} != {(c['text_hidden'], c['proj_hidden'])}")
    return hw


def load_rope2d_window_weights_np(idx: dict, c: dict) -> dict:
    """Load and shape-check all rope2d-window tower weights as host numpy arrays (BF16 uint16 mats, F32 vecs)."""
    return drive(rope2d_window_weight_steps(idx, c))
