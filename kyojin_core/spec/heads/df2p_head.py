# SPDX-License-Identifier: MIT
"""DFlash2 block drafter over a target pack: pack weights -> block head arguments, the DF2P context rule, the drafter and the binder."""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional

import numpy as np

from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import block_draft as BD
from kyojin_core.spec.dflash2_pack import DFlash2Pack, DFlash2PackError
from kyojin_core.spec.heads.dflash2 import DFlash2Config
from kyojin_core.spec.heads.block_drafter import BlockDraftHead, df2p_weights


def df2p_setup(pack, put, target_embed=None, target_head=None, target_pack=None, cap=None) -> dict:
    """the block head's constructor arguments for a DF2P pack over its target: graph embed / lm_head nodes of `target_pack`, or the two
    matrices given. put(fp32 numpy, is_f32) -> the backend's array."""
    pk = DFlash2Pack(str(pack)) if isinstance(pack, (str, os.PathLike)) else pack
    c = DFlash2Config.from_pack(pk)
    cfg, raw = df2p_weights(pk, put)
    if target_pack is not None:
        g, be, W = target_pack.graph, target_pack.backend, target_pack.weights
        n_embed = next((n for n in g.nodes if n.block == "embed"), None)
        n_head = next((n for n in g.nodes if n.block == "lm_head"), None)
        if n_embed is None or n_head is None or n_embed.weights.get("table") is None:
            raise DFlash2PackError("target graph has no embed / lm_head node for the DFlash2 head")
        vocab = n_head.params.get("vocab")
        if vocab is not None and int(vocab) < c.vocab:
            raise DFlash2PackError(f"target head vocab {int(vocab)} < drafter vocab {c.vocab}")
    else:
        g, be, W = SimpleNamespace(nodes=[]), None, None
        for key, x, what in (("embed_tokens.weight", target_embed, "target embedding"), ("lm_head.weight", target_head, "target head")):
            if tuple(getattr(x, "shape", ())) != (c.vocab, c.hidden):
                raise DFlash2PackError(f"{what} shape {tuple(getattr(x, 'shape', ()))} != ({c.vocab}, {c.hidden})")
            raw[key] = put(np.array(x.float().cpu() if hasattr(x, "float") else x, dtype=np.float32), False)
    return {"ddir": str(getattr(pk, "path", "") or "dflash2"), "g": g, "be": be, "W": W, "cap": int(cap or (c.window + 64)),
            "loaded": (cfg, raw), "taps": tuple(f"dflash2.tap{int(t)}" for t in c.target_layers)}


def df2p_finish(head, cfg: dict, softcap=None) -> None:
    """DF2P context semantics (the numpy reference, spec/heads/dflash2): one anchor-relative window for every row and layer, over a ring of
    `cap` rows (a rewind keeps a full window)"""
    head.ctx_window = int(cfg["sliding_window"]) - 1
    for ly in head.layers:
        ly.window, ly.R = None, head.cap
    head.softcap = float(softcap or 0.0)


class DFlash2BlockHead(BlockDraftHead):
    """the block head over one DF2P pack on a target (df2p_setup): the target's taps checked, ties to the lowest token id"""
    bound_kind = "dflash2"

    def __init__(self, pack, target_embed=None, target_head=None, *, kind: str = "torch", device=None, dtype=None, softcap=None, cap=None,
                 target_pack=None, log=lambda *a: None):
        o = get_ops(kind)
        dev = o.draft_device(None, device)

        def put(a, f32):
            return o.to(o.cast(o.asarray(a), "float32" if f32 else dtype or "bfloat16"), dev)

        kw = df2p_setup(pack, put, target_embed, target_head, target_pack, cap)
        super().__init__(kind, dev=dev, log=log, **kw)
        df2p_finish(self, kw["loaded"][0], softcap)

    def observe(self, st, taps, pos0: Optional[int] = None) -> None:
        o = get_ops(self.OPS)
        t = taps if o.is_tensor(taps) else o.asarray(np.asarray(taps, dtype=np.float32))
        t = t.reshape(1, -1) if t.ndim < 2 else t.reshape(t.shape[0], -1)
        if t.shape[1] != self.n_taps * self.D:
            raise DFlash2PackError(f"taps width {int(t.shape[1])} != {self.n_taps * self.D}")
        super().observe(st, o.to(o.cast(t, self.dt), self.dev), pos0)

    def _topk(self, x, k):
        return get_ops(self.OPS).top_idx(x, k)                       # ties: the lowest token id (the reference's order)


def target_tap_names(cfg: DFlash2Config, g) -> tuple[str, ...]:
    """Target graph output names for the pack's layer list (`cfg.taps`), generic by topology:
    on a stream (mHC / hyper-connection) graph, the hidden-width mix the next site reads after layer i
    (`hc_gated_mix` first output, same as DFlash capture); on a plain graph, the layer output itself."""
    return BD.graph_tap_names(cfg.taps, g, DFlash2PackError, " for a DFlash2 tap")


def df2p_head(kind: str, path, target, log=print) -> DFlash2BlockHead:
    """the head of the DF2P pack at `path` over a loaded target (`graph / backend / weights`), its taps named in the target's graph"""
    pk = DFlash2Pack(str(path))
    cfg = DFlash2Config.from_pack(pk)
    taps = target_tap_names(cfg, target.graph)
    head = DFlash2BlockHead(pk, target_pack=target, kind=kind, log=log)
    head.taps, head.n_taps = taps, len(taps)
    head.desc = {"max_draft": head.max_draft, "block": head.block, "tap_layers": [int(t) for t in cfg.taps]}
    log(f"[kyojin] DFlash2 pack {os.path.basename(str(path))}: layers {list(cfg.taps)} -> taps {list(taps)}")
    return head
