# SPDX-License-Identifier: MIT
"""Vision tower forwards written ONCE over the OpTable (graph/ops.py): the encoder layer and attention every tower runs, then the
config-driven ViT (Qwen-VL / GLM / CLIP-like), the patch-merger tower (2-D complex RoPE), the window / full axial-RoPE tower and the
half-split-RoPE tower with its downsample aligner. No framework import here.

Each forward is a generator that yields after every transformer block (vision/base.Stepped), so a server can run other requests between two
blocks. No mode (no_grad / inference_mode) is held across a yield: a backend wraps encode_steps with a decorator that enters it per step.

`o` = OpTable; the other leaves (device placement, kernels, weight loading) are the VisionLeaf of graph/vision_towers.py, where the
towers' weights and lifecycle live.
"""
from __future__ import annotations

import numpy as np

from kyojin_core.graph import block_math as BM
from kyojin_core.vision import pixtral_prep, vit_common as _vc
from kyojin_core.vision.base import Prepared, Stepped, VisionOut, drive
from kyojin_core.vision.vit_math import rope_rows_np


_SCORE_ELEMS = 1 << 25                                              # score elements of one ViT attention call (fp16: 64 MiB, fp32: 128)
FLASH_BLOCK = 1024                                                  # query rows of one call when no score matrix exists (still blocked)


# ---------------------------------------------------------------------------------------------------------------- shared layer
def encoder_layer(o, x, *, norm1, attend, norm2, mlp, ls1=None, ls2=None, dt=None):
    """x += attend(norm1(x)) [* ls1]; x += mlp(norm2(x)) [* ls2]; the residual is cast back to `dt` when given"""
    for norm, body, ls in ((norm1, attend, ls1), (norm2, mlp, ls2)):
        y = body(norm(x))
        x = x + (y if ls is None else y * ls)
        if dt is not None:
            x = o.cast(x, dt)
    return x


def attention(o, y, *, qkv, rope, attn, proj, heads, hd, t=1, cd=None, qk_norm=None):
    """rows y [N, C] (t frames of N / t rows): qkv(y) -> [qk norm] -> rope on q, k -> attn on [t, H, N / t, hd] -> proj [N, H * hd]"""
    N = y.shape[0]
    q, k, v = (z.reshape(N, heads, hd) for z in qkv(y))
    if qk_norm is not None:
        q, k = qk_norm[0](q), qk_norm[1](k)
    q, k, v = (o.permute(z.reshape(t, N // t, heads, hd), 0, 2, 1, 3) for z in (rope(q), rope(k), v))
    if cd is not None:
        q, k, v = (o.cast(z, cd) for z in (q, k, v))
    return proj(o.permute(attn(q, k, v), 0, 2, 1, 3).reshape(N, heads * hd))


def query_blocks(o, attn, q, k, v, block):
    """attention in query blocks of `block` rows (same result; the score memory stays H * block * n)"""
    n = q.shape[2]
    if not block or n <= block:
        return attn(q, k, v)
    return o.concat([attn(q[:, :, a:a + block], k, v) for a in range(0, n, block)], 2)


def bounded_attn(o, attn, q, k, v, max_block: int = 0, flash: bool = False):
    """query-blocked attention (same result, bounded transient memory): frames * heads * rows * keys <= _SCORE_ELEMS, or FLASH_BLOCK rows when
    `flash` (attn materializes no score matrix). A smaller `max_block` wins."""
    t, heads, n = q.shape[:3]
    rows = FLASH_BLOCK if flash else _SCORE_ELEMS // max(1, t * heads * k.shape[2])
    return query_blocks(o, attn, q, k, v, max(1, min(max_block or n, rows)))


def segment_attn(o, attn, q, k, v, segments):
    """block-diagonal attention: each (start, end) row segment attends inside itself"""
    parts = [attn(q[:, :, a:b], k[:, :, a:b], v[:, :, a:b]) for a, b in segments]
    return parts[0] if len(parts) == 1 else o.concat(parts, 2)


# ---------------------------------------------------------------------------------------------------------------- config-driven ViT
def _key(*parts) -> str:
    return ".".join(p for p in parts if p)


def pos_interp(o, table, grid, merge, mode="linspace"):
    """the learned side x side position table bilinearly resampled to (h, w), merge-group order (mode: vit_math.src_coords)"""
    idx, wts = _vc.pos_embed_idx_np(table.shape[0], grid, merge, mode)
    return sum(table[o.asarray(i)] * o.cast_like(o.asarray(a), table)[:, None] for i, a in zip(idx, wts))


class Merger:
    """spatial merge (merge^2 consecutive patch rows -> one token) + 2-layer MLP; norm before (per patch) or after (per token) the merge"""

    def __init__(self, tower, cfg, tbl, key, postshuffle):
        o = tower.o
        self.cfg, self.post = cfg, postshuffle
        self.norm = tower.norm(tbl, f"{key}.{cfg.k_mnorm}", cfg.eps) if cfg.k_mnorm else (lambda x: o.cast(x, "float32"))
        self.fc1, self.fc2 = (tower.lin(tbl, _key(key, k)) for k in (cfg.k_mfc1, cfg.k_mfc2))
        self.act = BM.vision_acts(o)[cfg.merger_act or cfg.act]
        self.lins = (self.fc1, self.fc2)

    def __call__(self, x):
        m = self.cfg.merge_rows
        y = self.norm(x.reshape(-1, x.shape[-1] * m)) if self.post else self.norm(x).reshape(-1, x.shape[-1] * m)
        return self.fc2(self.act(self.fc1(y)))


class DownMerger:
    """merge = one linear over merge^2 merge-major rows (a k = s = merge Conv2d [out, hidden, m, m]) -> proj -> LayerNorm -> act -> swiglu"""

    def __init__(self, tower, cfg, tbl, key):
        o, P = tower.o, cfg.prefix
        w = tbl[f"{P}.{cfg.k_downsample}.weight"]
        self.o, self.cfg = o, cfg
        self.merge = tower.dense(o.permute(w, 0, 2, 3, 1).reshape(w.shape[0], -1), tbl.get(f"{P}.{cfg.k_downsample}.bias"))
        self.proj = tower.lin(tbl, f"{key}.{cfg.k_mproj}")
        self.norm = tower.norm(tbl, f"{key}.{cfg.k_mnorm}", cfg.merger_eps)
        self.gate, self.up, self.down = (tower.lin(tbl, f"{key}.{k.split('.')[-1]}") for k in (cfg.k_gate, cfg.k_up, cfg.k_down))
        self.lins = (self.merge, self.proj, self.gate, self.up, self.down)
        self.act = BM.vision_acts(o)[cfg.merger_act or cfg.act]

    def __call__(self, x):
        o, c = self.o, self.cfg
        y = self.act(self.norm(self.proj(self.merge(x.reshape(-1, x.shape[-1] * c.merge_rows)))))
        return self.down(BM.swiglu_clamped(o, self.gate(y), self.up(y), o.silu, c.merger_limit, c.merger_clamp))


_NOT_LIN = ("n1", "n2", "qn", "kn", "ls1", "ls2")


class ConvNewlineMerger:
    """norm -> a k = s = merge conv over the patch grid (rows in raster order) -> act -> 1 x 1 conv; a learned newline token closes every row"""

    def __init__(self, tower, cfg, tbl, key):
        o = tower.o
        self.o, self.cfg = o, cfg
        self.norm = tower.norm(tbl, f"{key}.{cfg.k_mnorm}", cfg.eps, "rms")
        w1, w2 = tbl[f"{key}.{cfg.k_mfc1}.weight"], tbl[f"{key}.{cfg.k_mfc2}.weight"]
        self.fc1 = tower.dense(w1.reshape(w1.shape[0], -1), tbl.get(f"{key}.{cfg.k_mfc1}.bias"))
        self.fc2 = tower.dense(w2.reshape(w2.shape[0], -1), tbl.get(f"{key}.{cfg.k_mfc2}.bias"))
        self.newline = tower.f32(tbl[f"{key}.image_newline"]).reshape(1, 1, -1)
        self.lins = (self.fc1, self.fc2)
        self.act = BM.vision_acts(o)[cfg.merger_act or cfg.act]

    def __call__(self, x, h, w):
        o, m = self.o, self.cfg.spatial_merge
        hm, wm, c = h // m, w // m, x.shape[-1]
        y = self.norm(x).reshape(hm, m, wm, m, c)
        y = o.permute(y, 0, 2, 4, 1, 3).reshape(hm * wm, c * m * m)
        y = self.fc2(self.act(self.fc1(y))).reshape(hm, wm, -1)
        nl = o.cast_like(self.newline, y)
        return o.concat([y, o.concat([nl] * hm, 0)], 1).reshape(hm * (wm + 1), -1)


class VitTowerBase(Stepped):
    """load once from a weights table, encode(patches [N, C*Tp*P*P], grid (t, h, w)) -> (rows [N / merge^2, out_hidden] fp32, [deepstack rows]).
    Extra leaves: lin(tbl, key, rows=None, bias=None), dense(w, b), norm(tbl, key, eps, kind), f32(a), keep(a), host_patches(p); self.cd = matmul dtype"""

    def build(self, cfg, tbl):
        o, P = self.o, cfg.prefix
        self.cfg = cfg
        pw = tbl[f"{P}.{cfg.k_patch}.weight"]
        if cfg.patch_in == "ppc" and len(pw.shape) == 2:    # Linear over channels-last [p, p, C] pixels -> the C, p, p order
                                                            # (a conv [out, C, p, p] weight, GGUF mmproj, is in it already)
            pw = o.permute(pw.reshape(pw.shape[0], cfg.patch, cfg.patch, cfg.in_channels), 0, 3, 1, 2)
        self.patch = self.dense(pw.reshape(pw.shape[0], -1), tbl.get(f"{P}.{cfg.k_patch}.bias"))   # Conv3d(kernel = stride) == linear
        self.pos = None
        if cfg.num_pos_emb:
            pos = tbl.get(f"{P}.{cfg.k_pos}.weight")
            self.pos = self.keep(tbl[f"{P}.{cfg.k_pos}"] if pos is None else pos)    # a bare parameter (no .weight) in some packs
            if cfg.pos_skip:
                self.pos = self.f32(self.pos[cfg.pos_skip:])              # resampled in fp32, as the reference does
        self.cls = None
        if cfg.k_cls:
            self.cls = self.f32(tbl[f"{P}.{cfg.k_cls}"]).reshape(1, -1)
            if cfg.k_cls_pos:
                self.cls = self.cls + self.f32(tbl[f"{P}.{cfg.k_cls_pos}"]).reshape(1, -1)
        self.pre_norm = self.norm(tbl, f"{P}.{cfg.k_pre_norm}", cfg.eps, cfg.norm) if cfg.k_pre_norm else None
        self.blocks = []
        for i in range(cfg.depth):
            b = f"{P}.{cfg.k_block}.{i}"
            a = f"{b}.{cfg.k_attn}"
            qkv = [self.lin(tbl, k, rows=r, bias=fb) for k, r, fb in _vc.qkv_key_specs(tbl, a, cfg.k_qkv, cfg.hidden, cfg.qkv_bias_from_fused)]
            blk = dict(n1=self.norm(tbl, f"{b}.{cfg.k_norm1}", cfg.eps, cfg.norm), qkv=qkv, o=self.lin(tbl, f"{a}.{cfg.k_o}"),
                       n2=self.norm(tbl, f"{b}.{cfg.k_norm2}", cfg.eps, cfg.norm))
            if cfg.qk_norm:
                blk["qn"], blk["kn"] = (self.norm(tbl, f"{a}.{n}", cfg.eps, "rms") for n in ("q_norm", "k_norm"))
            for n, k in (("ls1", cfg.k_ls1), ("ls2", cfg.k_ls2)):
                if k:
                    blk[n] = self.f32(tbl[f"{b}.{k}"])
            names = ("gate", "up", "down") if cfg.mlp == "swiglu" else ("fc1", "fc2")
            blk.update({n: self.lin(tbl, f"{b}.{getattr(cfg, 'k_' + n)}") for n in names})
            self.blocks.append(blk)
        self.act = BM.vision_acts(o)[cfg.act]
        self.post_norm = self.norm(tbl, f"{P}.{cfg.k_post_norm}", cfg.eps, cfg.norm) if cfg.k_post_norm else None
        self.taps = {i: Merger(self, cfg, tbl, f"{P}.{cfg.k_deepstack}.{k}", True) for k, i in enumerate(cfg.deepstack)}
        self.merger = (ConvNewlineMerger(self, cfg, tbl, _key(P, cfg.k_merger)) if cfg.merger == "conv_newline" else
                       DownMerger(self, cfg, tbl, _key(P, cfg.k_merger)) if cfg.merger == "downsample"
                       else Merger(self, cfg, tbl, _key(P, cfg.k_merger), cfg.merger_postshuffle_norm))

    def block_lins(self) -> list:
        return [l for b in self.blocks for k, v in b.items() if k not in _NOT_LIN for l in (v if k == "qkv" else (v,))]

    def all_lins(self) -> list:
        return [self.patch, *self.block_lins(), *(l for m in (self.merger, *self.taps.values()) for l in m.lins)]

    def weight_bytes(self) -> int:
        return sum(l.nbytes for l in self.all_lins()) + sum(a.nbytes for a in (self.pos, self.cls) if a is not None)

    def attend(self, q, k, v):
        """the attention of one query block"""
        return self.sdpa(q, k, v)

    def attn(self, q, k, v):
        """query blocks of at most cfg.attn_block rows, sized by bounded_attn for the kernel that serves these queries"""
        return bounded_attn(self.o, self.attend, q, k, v, self.cfg.attn_block, self.flash(q))

    def _mlp(self, b, y):
        if "gate" in b:
            return b["down"](BM.swiglu_clamped(self.o, b["gate"](y), b["up"](y), self.act, self.cfg.mlp_limit, self.cfg.mlp_clamp))
        return b["fc2"](self.act(b["fc1"](y)))

    def run_blocks(self, x, t, cos, sin):
        o, cfg = self.o, self.cfg
        rot = (lambda _o, z, _c, _s: z) if cfg.rope_style == "none" else BM.rot_pairs if cfg.rope_style == "pairs_wh" else BM.rot_neox
        deep = []
        for i, b in enumerate(self.blocks):
            x = encoder_layer(
                o, x, norm1=b["n1"], norm2=b["n2"], ls1=b.get("ls1"), ls2=b.get("ls2"), mlp=lambda y: self._mlp(b, y),
                attend=lambda y: attention(o, y, qkv=lambda z: [p(z) for p in b["qkv"]], rope=lambda z: rot(o, z, cos, sin),
                                           attn=self.attn, proj=b["o"], heads=cfg.heads, hd=cfg.head_dim, t=t, cd=self.attn_dtype(cfg.head_dim),
                                           qk_norm=(b["qn"], b["kn"]) if "qn" in b else None))
            if i in self.taps:
                deep.append(self.taps[i](x))
            self.tick(x)
            yield
        return x, deep

    def encode_steps(self, patches, grid):
        o, cfg = self.o, self.cfg
        t, h, w = (int(v) for v in grid)
        assert patches.shape[0] == t * h * w, f"vision: {patches.shape[0]} patches for grid {grid}"
        x = self.patch(self.host_patches(patches))
        if self.pos is not None:
            x = x + o.cast(pos_interp(o, self.pos, (t, h, w), 1 if cfg.pp_raster else cfg.spatial_merge, cfg.pos_interp), "float32")
        seq = h * w + (self.cls is not None)                            # rows per frame the blocks see (class row first)
        if self.cls is not None:
            x = o.concat([o.stack([self.cls] * t, 0), x.reshape(t, h * w, -1)], 1).reshape(t * seq, -1)
        if self.pre_norm is not None:
            x = self.pre_norm(x)
        cos, sin = (None, None) if cfg.rope_style == "none" else self.trig(rope_rows_np((t, h, w), cfg.head_dim, cfg.spatial_merge, cfg.rope_theta, cfg.rope_style, cfg.rope_pos_base,
                                          self.cls is not None))
        x, deep = yield from self.run_blocks(x, t, cos, sin)
        if self.post_norm is not None:
            x = self.post_norm(x)
        if self.cls is not None:                                        # the class rows do not reach the LLM
            x = x.reshape(t, seq, -1)[:, 1:].reshape(t * h * w, -1)
        rows = self.merger(x, h, w) if cfg.merger == "conv_newline" else self.merger(x)
        self.tick(rows, *deep)
        return rows, deep


# ---------------------------------------------------------------------------------------------------------------- patch-merger tower
class PatchMergerTower(Stepped):
    """linear patches -> RMSNorm -> L x (attention with 2-D complex RoPE, SwiGLU) -> RMSNorm -> m x m patch merge -> GELU adapter; then the
    BREAK / END rows. Extra leaves: self.cd = compute dtype, self.gelu = the adapter's GELU form, self.f32(a)"""

    def load(self, vc: dict, meta: dict, identity, g, tbl, tok_rows):
        """g(key) -> the weight on the device in the compute dtype"""
        o = self.o
        self.vc, self.identity = vc, identity
        for k in ("image_token_id", "D", "L", "heads", "hd", "patch", "merge", "max_size", "theta", "eps", "eps_out", "brk", "end"):
            setattr(self, k, meta[k])
        opt = lambda k: g(k) if k in tbl else None
        self.patch_w = g("vision_encoder.patch_conv.weight").reshape(self.D, -1)
        self.ln_pre = g("vision_encoder.ln_pre.weight")
        self.blocks = []
        for i in range(self.L):
            b = f"vision_encoder.transformer.layers.{i}."
            self.blocks.append(dict(
                an=g(b + "attention_norm.weight"), fn=g(b + "ffn_norm.weight"),
                qkv=o.concat([g(b + f"attention.{n}.weight") for n in ("wq", "wk", "wv")], 0), wo=g(b + "attention.wo.weight"),
                w13=o.concat([g(b + f"feed_forward.{n}.weight") for n in ("w1", "w3")], 0), w2=g(b + "feed_forward.w2.weight")))
        self.pre_norm, self.merger = opt("pre_mm_projector_norm.weight"), opt("patch_merger.merging_layer.weight")
        self.w_in, self.w_out = g("vision_language_adapter.w_in.weight"), g("vision_language_adapter.w_out.weight")
        self.b_in, self.b_out = opt("vision_language_adapter.w_in.bias"), opt("vision_language_adapter.w_out.bias")
        self.tok_rows = {int(k): self.f32(v) for k, v in (tok_rows or {}).items()}              # id -> [dim]

    def arrays(self) -> list:
        own = (self.patch_w, self.ln_pre, self.pre_norm, self.merger, self.w_in, self.w_out, self.b_in, self.b_out)
        return [v for b in self.blocks for v in b.values()] + [v for v in own if v is not None] + list(self.tok_rows.values())

    def _swiglu(self, gu, w2):
        o, F = self.o, gu.shape[-1] // 2
        return o.cast(o.silu(o.cast(gu[:, :F], "float32")), self.cd) * gu[:, F:] @ w2.T

    def features(self, pixels, h: int, w: int):
        return drive(self.feature_steps(pixels, h, w))

    def feature_steps(self, pixels, h: int, w: int):
        """patches [h * w, 3 * p * p] -> LLM rows [h * w / m^2, dim] float32 (no break / end rows)"""
        o = self.o
        rms = lambda a, wt, eps=self.eps: BM.rms_norm(o, a, wt, eps)
        x = o.cast(self.host(np.asarray(pixels, np.float32)), self.cd)
        x = rms(x @ self.patch_w.T, self.ln_pre)
        cos, sin = self.trig(_vc.pixtral_rope_angles_np(h, w, self.hd, self.theta))
        N, H, hd = x.shape[0], self.heads, self.hd

        def qkv(y, wt):
            z = (y @ wt.T).reshape(N, 3, H, hd)
            return z[:, 0], z[:, 1], z[:, 2]

        for b in self.blocks:
            x = encoder_layer(
                o, x, norm1=lambda a: rms(a, b["an"]), norm2=lambda a: rms(a, b["fn"]), mlp=lambda y: self._swiglu(y @ b["w13"].T, b["w2"]),
                attend=lambda y: attention(o, y, qkv=lambda z: qkv(z, b["qkv"]), rope=lambda z: BM.rope_apply_pairs(o, z, cos, sin),
                                           attn=lambda q, k, v: bounded_attn(o, self.sdpa, q, k, v, flash=self.flash(q)),
                                           proj=lambda a: a @ b["wo"].T, heads=H, hd=hd))
            self.tick(x)
            yield
        if self.pre_norm is not None:
            x = rms(x, self.pre_norm, self.eps_out)
        if self.merger is not None:
            idx = self.host(_vc.merge_shuffle_idx(h, w, self.merge, grouped=True))
            x = o.permute(x[idx], 0, 2, 1).reshape(idx.shape[0], -1) @ self.merger.T                  # channel-major, like F.unfold
        y = x @ self.w_in.T
        if self.b_in is not None:
            y = y + self.b_in
        y = o.cast(BM.gelu(o, o.cast(y, "float32"), self.gelu), self.cd) @ self.w_out.T
        return o.cast(y if self.b_out is None else y + self.b_out, "float32")

    def prepare(self, image):
        pix, (h, w), n, dig = pixtral_prep.prepare(image, self.identity, self.patch, self.merge, self.max_size)
        return Prepared(pix, (1, h, w), n, dig)

    def encode_steps(self, prepared):
        """features + the BREAK / END rows"""
        _, h, w = prepared.grid_thw
        feats = yield from self.feature_steps(prepared.pixels, h, w)
        return VisionOut(BM.patch_merger_encode_tail(self.o, feats, self.tok_rows[self.brk], self.tok_rows[self.end],
                                                     h // self.merge, w // self.merge, prepared.n_tokens))

    def positions(self, ids, spans):
        return None                                                    # 1-D positions


# ---------------------------------------------------------------------------------------------------------------- window / full tower
def window_tower(leaf, pixels, w: dict, c: dict, gh: int, gw: int, side: int):
    return drive(window_tower_steps(leaf, pixels, w, c, gh, gw, side))


def window_tower_steps(leaf, pixels, w: dict, c: dict, gh: int, gw: int, side: int):
    """window / full axial-RoPE tower: patches + resampled position table -> LN -> window order -> blocks -> original order -> pixel-shuffle
    adapter. `w` = the weight dict; leaves: ln(x, w, b, eps), to_dev(a) (streams host weights), host, trig, sdpa"""
    o, n, dt = leaf.o, gh * gw, "bfloat16"
    nh, hd, eps, mv = c["heads"], c["head_dim"], c["eps"], leaf.to_dev
    x = o.linear(o.cast(leaf.host(np.ascontiguousarray(pixels)), dt), mv(w["patch_w"]))
    idx, wgt = _vc.pos_taps_np(gh, gw, side)
    pos = o.cast(mv(w["pos"]), "float32")[leaf.host(idx)] * leaf.host(np.asarray(wgt, np.float32))[:, :, None]
    x = o.cast(x + o.cast(o.ssum(pos, 1).reshape(n, -1), dt), dt)
    x = o.cast(leaf.ln(x, mv(w["ln_pre"][0]), mv(w["ln_pre"][1]), eps), dt)

    perm, lens = _vc.window_plan_np(gh, gw, int(side))
    x = o.gather(x, leaf.host(perm), axis=0)
    cos, sin = (o.cast(o.cast(a, dt), "float32")
                for a in leaf.trig(_vc.rope2d_window_freqs_np(gh, gw, perm, hd, c["theta"])))
    segments = _vc.window_segments(lens)
    for i, lyr in enumerate(w["layers"]):
        cur = {k: mv(v) for k, v in lyr.items()}
        window = c["layer_types"][i] == "window_attention"
        full = lambda q, k, v: bounded_attn(o, leaf.sdpa, q, k, v, flash=leaf.flash(q))
        x = window_layer(o, x, cur, cos, sin, nh=nh, hd=hd, eps=eps, dt=dt, ln=leaf.ln, lin=o.linear,
                         attn=(lambda q, k, v: segment_attn(o, leaf.sdpa, q, k, v, segments)) if window else full)
        yield
    x = o.gather(x, leaf.host(np.argsort(perm)), axis=0)

    merge, hidden = c["merge"], c["hidden"]
    x = o.cast(leaf.ln(x, mv(w["ln_post"][0]), mv(w["ln_post"][1]), eps), dt)
    x = o.gather(x, leaf.host(_vc.merge_shuffle_idx(gh, gw, merge)), axis=0)
    nb = (gh // merge) * (gw // merge)
    x = o.permute(x.reshape(nb, merge * merge, hidden), 0, 2, 1).reshape(nb, merge * merge * hidden)
    for k in ("fc1", "fc2"):
        x = BM.gelu(o, o.linear(x, mv(w[k])), "none")
    yf = o.cast(o.linear(x, mv(w["proj"])), "float32")
    y = o.cast(yf * o.rsqrt(o.mean_last(yf * yf) + c["eps_text"]), dt)          # weightless RMSNorm
    return o.cast(y, "float32")


def window_layer(o, x, lyr, cos, sin, *, nh, hd, eps, dt, ln, lin, attn):
    """one axial-RoPE block: biased q / k / v, rotate-half RoPE in fp32, biased projections and a GELU MLP; residual in `dt`"""
    rope = lambda z: o.cast(BM.rot_neox(o, o.cast(z, "float32"), cos, sin), dt)
    return encoder_layer(
        o, x, dt=dt, mlp=lambda h: lin(BM.gelu(o, lin(h, lyr["f1w"], lyr["f1b"]), "none"), lyr["f2w"], lyr["f2b"]),
        norm1=lambda a: o.cast(ln(a, lyr["n1w"], lyr["n1b"], eps), dt), norm2=lambda a: o.cast(ln(a, lyr["n2w"], lyr["n2b"], eps), dt),
        attend=lambda h: attention(o, h, qkv=lambda z: [lin(z, lyr[f"{p}w"], lyr[f"{p}b"]) for p in "qkv"], rope=rope, attn=attn,
                                   proj=lambda a: lin(a, lyr["pw"], lyr["pb"]), heads=nh, hd=hd))


# ---------------------------------------------------------------------------------------------------------------- half-split-RoPE tower
def halfrope_layer(o, x, *, cos, sin, heads, hd, norm1, norm2, wqkv, wo, w1, w2, attn):
    """one block: fused wqkv, half-split RoPE (cos / sin [N, 1, hd / 2]) in fp32, fused gate / up SwiGLU"""
    cos2, sin2 = o.concat([cos, cos], -1), o.concat([sin, sin], -1)
    rope = lambda z: o.cast(BM.rot_neox(o, o.cast(z, "float32"), cos2, sin2), o.dtype_of(z))

    def qkv(y):
        z = wqkv(y).reshape(y.shape[0], 3, heads * hd)
        return z[:, 0], z[:, 1], z[:, 2]

    def mlp(y):
        gu = w1(y)
        F = gu.shape[-1] // 2
        return w2(o.silu(gu[:, :F]) * gu[:, F:])

    return encoder_layer(o, x, norm1=norm1, norm2=norm2, mlp=mlp,
                         attend=lambda y: attention(o, y, qkv=qkv, rope=rope, attn=attn, proj=wo, heads=heads, hd=hd))


def downsample_rows(o, x, vh: int, vw: int, r: int):
    """rows [vh * vw, d] -> [ceil(vh / r) * ceil(vw / r), d * r * r], a partial trailing block zero-padded"""
    ho, wo = -(-vh // r), -(-vw // r)
    x = x.reshape(vh, vw, -1)
    for axis, pad in ((0, ho * r - vh), (1, wo * r - vw)):
        if pad:
            x = o.concat([x] + [o.zeros_like(x[:1] if axis == 0 else x[:, :1])] * pad, axis)
    d = x.shape[-1]
    return o.permute(x.reshape(ho, r, wo, r, d), 0, 2, 4, 1, 3).reshape(ho * wo, d * r * r)


def marker_rows(o, x, nh: int, nw: int, start, newline, end):
    """START, each of the nh rows of nw tokens followed by NEWLINE, END -> [(nw + 1) * nh + 2, dim]"""
    parts = [start[None]]
    for i in range(nh):
        parts += [x[i * nw:(i + 1) * nw], newline[None]]
    return o.concat(parts + [end[None]], 0)


# ---------------------------------------------------------------------------------------------------------------- image rows in the trunk
def route_image_rows(route, x, kw: dict, bias_vl, segments, copy=None):
    """moe_route(x, **kw) with the router's image bias on the rows of `segments` [(i, j)) of x: both routes, then the image rows of the
    second one replace those of the first. `copy` duplicates an output whose framework edits in place (None: arrays are values)."""
    sel, w = route(x, **kw)
    sel_vl, w_vl = route(x, **{**kw, "bias": bias_vl})
    if copy is not None:
        sel, w = copy(sel), copy(w)
    for i, j in segments:
        sel[i:j], w[i:j] = sel_vl[i:j], w_vl[i:j]
    return sel, w
