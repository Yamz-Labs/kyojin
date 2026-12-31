# SPDX-License-Identifier: MIT
"""numpy reference forward of the DFlash2 block drafter (test oracle of spec/heads/df2p_head).

Format and math follow GSQ-RCO-fork `qwen4exp_engine/dflash2.cpp` (v0.42.0-gsq-rco.4, MIT, gufo contributors), numpy only."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kyojin_core.engine.state_iface import DraftHeadIface
from kyojin_core.spec import head_ops as HO
from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.block_math import NP_OPS
from kyojin_core.spec.dflash2_pack import BlockLayout, DFlash2Pack, DFlash2PackError, Magic, PackTypes, Version, expected_nbytes
from kyojin_core.spec.heads.dflash2 import DFlash2Config


@dataclass
class DFlash2State:
    n_ctx: int = 0
    first: int = 0
    k: List[np.ndarray] = field(default_factory=list)
    v: List[np.ndarray] = field(default_factory=list)
    p: List[np.ndarray] = field(default_factory=list)


# Logical names used by DFlash2 code -> names stored in the pack file.
# (The C++ PackTensorName maps the logical/GGUF name to the stored name.)
PackTensorNames = {
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
}
LayerPackTensorNames = {
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
}


def pack_tensor_name(name: str) -> str:
    """Logical DFlash2 name (e.g. `blk.0.attn_q.weight`) -> name in the pack."""
    if name in PackTensorNames:
        return PackTensorNames[name]
    if not name.startswith("blk."):
        return name
    split = name.find(".", 4)
    if split < 0:
        return name
    layer = name[4:split]
    tail = name[split + 1:]
    mapped = LayerPackTensorNames.get(tail)
    if mapped is None:
        return name
    return f"layers.{layer}.{mapped}"


class NamedPack:
    """a DFlash2Pack read by the logical names of the C++ reference"""

    def __init__(self, pack: DFlash2Pack):
        self.pack = pack

    def matrix(self, name: str, rows: int, cols: int) -> np.ndarray:
        return self.pack.tensor(pack_tensor_name(name), (rows, cols))

    def vector(self, name: str, n: int) -> np.ndarray:
        """a 1-D F32 tensor (the C++ loader requires f32 for norms)"""
        quant = self.pack.tensors[pack_tensor_name(name)].quant
        if quant != "f32":
            raise DFlash2PackError(f"unexpected tensor {name} (f32 norm expected, got {quant})")
        return self.pack.tensor(pack_tensor_name(name), (n,))


class DFlash2DraftHead(HO.DraftTokens, DraftHeadIface):
    """CPU reference forward of the DFlash2 block drafter (selector kind)."""

    OPS = "mlx"                                     # rows go to the head at once: no lazy queue over numpy rows
    kind = "selector"
    drafter_name = "block:selector"

    def __init__(self, pack: DFlash2Pack, target_embed: np.ndarray, target_head: np.ndarray,
                 *, softcap: float | None = None):
        self.pack = pack
        self.cfg = DFlash2Config.from_pack(pack)
        self.block = self.cfg.block
        self.max_draft = self.cfg.max_draft
        self.depth = self.max_draft
        self.theta = float(self.cfg.rope_theta)
        self.eps = float(self.cfg.eps)
        self.window = int(self.cfg.window)
        self.softcap = float(self.cfg.softcap if softcap is None else softcap)
        self.mask_id = int(self.cfg.mask_token)
        self.Q = self.cfg.heads * self.cfg.head_dim
        self.KV = self.cfg.kv_heads * self.cfg.head_dim
        self.feature = len(self.cfg.taps) * self.cfg.hidden
        self.groups = self.cfg.hidden // self.cfg.conv_group
        self.conv_coef = 2 * self.cfg.conv_kernel * self.groups
        self.NH = self.cfg.heads
        self.NKV = self.cfg.kv_heads
        self.HD = self.cfg.head_dim
        self.E = self.cfg.hidden
        self.FF = self.cfg.inter
        self.rank = self.cfg.rank
        self.top_k = self.cfg.top_k
        self.vocab = self.cfg.vocab
        self.head_rows = self.vocab
        self.cap = self.window + 64
        embed = np.asarray(target_embed, dtype=np.float32)
        head = np.asarray(target_head, dtype=np.float32)
        if embed.ndim != 2 or embed.shape != (self.vocab, self.E):
            raise DFlash2PackError(f"target embedding shape {embed.shape} != ({self.vocab}, {self.E})")
        if head.ndim != 2 or head.shape != (self.vocab, self.E):
            raise DFlash2PackError(f"target head shape {head.shape} != ({self.vocab}, {self.E})")
        self.target_embed = np.ascontiguousarray(embed, dtype=np.float32)
        self.target_head = np.ascontiguousarray(head, dtype=np.float32)
        # DFlash2 target features are the target's mixed HC reads; tap names are
        # filled by the binder when the target graph exposes them.
        self.taps: Tuple[str, ...] = tuple(f"dflash2.tap{int(t)}" for t in self.cfg.target_layers)
        self.n_taps = len(self.taps)
        self._w: Optional[Dict[str, object]] = None

    # -- weights (lazy: real packs are ~220 MB on disk) ----------------------
    def _weights(self) -> Dict[str, object]:
        if self._w is not None:
            return self._w
        p, c = NamedPack(self.pack), self.cfg
        w: Dict[str, object] = {}
        w["fc"] = p.matrix("fc.weight", c.hidden, self.feature)
        w["enc_norm"] = p.vector("enc.output_norm.weight", c.hidden)
        w["out_norm"] = p.vector("output_norm.weight", c.hidden)
        w["sel_hidden"] = p.matrix("selector_hidden.weight", c.rank, c.hidden)
        w["pcb"] = p.matrix("selector_predecessor.weight", c.vocab, c.rank)
        w["scb"] = p.matrix("selector_successor.weight", c.vocab, c.rank)
        layers = []
        for l in range(c.layers):
            b = f"blk.{l}."
            layer: Dict[str, object] = {}
            layer["attn_norm"] = p.vector(b + "attn_norm.weight", c.hidden)
            layer["ffn_norm"] = p.vector(b + "ffn_norm.weight", c.hidden)
            layer["q_norm"] = p.vector(b + "attn_q_norm.weight", c.head_dim)
            layer["k_norm"] = p.vector(b + "attn_k_norm.weight", c.head_dim)
            layer["wq"] = p.matrix(b + "attn_q.weight", self.Q, c.hidden)
            layer["wk"] = p.matrix(b + "attn_k.weight", self.KV, c.hidden)
            layer["wv"] = p.matrix(b + "attn_v.weight", self.KV, c.hidden)
            layer["wo"] = p.matrix(b + "attn_output.weight", c.hidden, self.Q)
            layer["wg"] = p.matrix(b + "ffn_gate.weight", c.inter, c.hidden)
            layer["wu"] = p.matrix(b + "ffn_up.weight", c.inter, c.hidden)
            layer["wd"] = p.matrix(b + "ffn_down.weight", c.hidden, c.inter)
            layer["abase"] = p.vector(b + "attn_conv_base", 2 * c.conv_kernel * c.hidden).reshape(2, c.conv_kernel, c.hidden)
            layer["fbase"] = p.vector(b + "ffn_conv_base", 2 * c.conv_kernel * c.hidden).reshape(2, c.conv_kernel, c.hidden)
            layer["aproj"] = p.matrix(b + "attn_conv_proj.weight", self.conv_coef, c.hidden)
            layer["fproj"] = p.matrix(b + "ffn_conv_proj.weight", self.conv_coef, c.hidden)
            layers.append(layer)
        w["layers"] = layers
        self._w = w
        return w

    # -- contract hooks --------------------------------------------------------
    def new_state(self) -> DFlash2State:
        c = self.cfg
        k = [np.zeros((self.cap, self.NKV, self.HD), dtype=np.float32) for _ in range(c.layers)]
        v = [np.zeros((self.cap, self.NKV, self.HD), dtype=np.float32) for _ in range(c.layers)]
        p = [np.full(self.cap, -1, dtype=np.int64) for _ in range(c.layers)]
        return DFlash2State(n_ctx=0, first=0, k=k, v=v, p=p)

    def clear(self, st: DFlash2State) -> None:
        fresh = self.new_state()
        st.n_ctx, st.first = 0, 0
        st.k, st.v, st.p = fresh.k, fresh.v, fresh.p

    def truncate(self, st: DFlash2State, cached: int) -> None:
        c = int(cached)
        for pp in st.p:
            pp[pp >= c] = -1
        st.n_ctx = c
        st.first = min(st.first, c)

    def _rope(self, x: np.ndarray, pos: np.ndarray) -> np.ndarray:
        half = self.HD // 2
        inv = self.theta ** (-2.0 * np.arange(half, dtype=np.float64) / float(self.HD))
        ang = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
        cs = np.cos(ang).astype(np.float32)[:, None, :]
        sn = np.sin(ang).astype(np.float32)[:, None, :]
        x0 = x[..., :half]
        x1 = x[..., half:]
        return np.concatenate((x0 * cs - x1 * sn, x1 * cs + x0 * sn), axis=-1).astype(np.float32)

    def _conv(self, x: np.ndarray, base: np.ndarray, coef: np.ndarray, side: int) -> np.ndarray:
        """Two-tap (generic conv_kernel) grouped dynamic convolution over block rows."""
        bsz, embd = x.shape
        gs = self.cfg.conv_group
        ksz = self.cfg.conv_kernel
        out = np.zeros_like(x, dtype=np.float32)
        for t in range(bsz):
            acc = np.zeros(embd, dtype=np.float32)
            for tap in range(ksz):
                if t - tap < 0:
                    continue
                cf = np.repeat(coef[t, side, tap], gs)
                acc += (base[side, tap] + cf) * x[t - tap]
            out[t] = acc
        return out

    def _conv_prepare(self, h: np.ndarray, base: np.ndarray, proj: np.ndarray):
        bsz = h.shape[0]
        coef = (h @ proj.T).reshape(bsz, 2, self.cfg.conv_kernel, self.groups).astype(np.float32)
        return coef, self._conv(h, base, coef, 0)

    # -- context encoding ------------------------------------------------------
    def observe(self, st: DFlash2State, taps: np.ndarray, pos0: int | None = None) -> None:
        a = np.asarray(taps, dtype=np.float32)
        if a.size == 0:
            return
        if a.ndim == 1:
            a = a.reshape(1, -1)
        elif a.ndim != 2:
            a = a.reshape(a.shape[0], -1)
        if a.shape[1] != self.feature:
            raise DFlash2PackError(f"taps width {a.shape[1]} != {self.feature}")
        n = int(a.shape[0])
        p0 = int(st.n_ctx if pos0 is None else pos0)
        if p0 > st.n_ctx or p0 < st.first or st.n_ctx - p0 > self.cap - self.window:
            st.first = p0
        skip = max(0, n - self.cap)
        if skip:
            st.first = max(st.first, p0 + skip)
        rows = a[skip:]
        start = p0 + skip
        m = int(rows.shape[0])
        if m <= 0:
            st.n_ctx = p0 + n
            return
        w = self._weights()
        fc = w["fc"]
        enc_norm = w["enc_norm"]
        c = _BM.rms_norm(NP_OPS, np.asarray(rows @ fc.T, dtype=np.float32), enc_norm, self.eps, cast_f32=True, mul_in_x_dtype=False)  # type: ignore[operator]
        positions = np.arange(start, start + m, dtype=np.int64)
        for li, layer in enumerate(w["layers"]):  # type: ignore[arg-type]
            kraw = c @ layer["wk"].T
            vraw = c @ layer["wv"].T
            k = _BM.rms_norm(NP_OPS, np.asarray(kraw.reshape(m, self.NKV, self.HD), dtype=np.float32), layer["k_norm"], self.eps, cast_f32=True, mul_in_x_dtype=False)
            k = self._rope(k, positions)
            v = vraw.reshape(m, self.NKV, self.HD)
            slots = positions % self.cap
            st.k[li][slots] = k
            st.v[li][slots] = v
            st.p[li][slots] = positions
        st.n_ctx = p0 + n
        st.first = max(st.first, max(0, st.n_ctx - self.cap))

    # -- block forward ---------------------------------------------------------
    def block_logits(self, st: DFlash2State, anchor: int, pos: int):
        """-> (logits [block-1, vocab], final hidden rows [block-1, hidden])."""
        w = self._weights()
        bsz, embd, nh, nkv, hd = self.block, self.E, self.NH, self.NKV, self.HD
        ids = np.full(bsz, self.mask_id, dtype=np.int64)
        ids[0] = int(anchor)
        x = self.target_embed[ids].astype(np.float32, copy=True)  # [B, E]
        pos_i = int(pos)
        qpos = np.arange(pos_i, pos_i + bsz, dtype=np.int64)
        jj = np.arange(bsz)
        g = nh // nkv
        for li, layer in enumerate(w["layers"]):  # type: ignore[arg-type]
            res = x
            h = _BM.rms_norm(NP_OPS, np.asarray(x, dtype=np.float32), layer["attn_norm"], self.eps, cast_f32=True, mul_in_x_dtype=False)
            coef, hc = self._conv_prepare(h, layer["abase"], layer["aproj"])
            q = (hc @ layer["wq"].T).reshape(bsz, nh, hd)
            k = (hc @ layer["wk"].T).reshape(bsz, nkv, hd)
            v = (hc @ layer["wv"].T).reshape(bsz, nkv, hd)
            q = self._rope(_BM.rms_norm(NP_OPS, np.asarray(q, dtype=np.float32), layer["q_norm"], self.eps, cast_f32=True, mul_in_x_dtype=False), qpos)
            k = self._rope(_BM.rms_norm(NP_OPS, np.asarray(k, dtype=np.float32), layer["k_norm"], self.eps, cast_f32=True, mul_in_x_dtype=False), qpos)
            cp = st.p[li]
            lo = max(int(st.first), max(0, pos_i - (self.window - 1)))
            idx = np.nonzero((cp >= lo) & (cp < pos_i))[0]
            if idx.size:
                idx = idx[np.argsort(cp[idx], kind="stable")]
                kc = np.repeat(st.k[li][idx], g, axis=1)
                vc = np.repeat(st.v[li][idx], g, axis=1)
            else:
                kc = np.zeros((0, nh, hd), dtype=np.float32)
                vc = np.zeros((0, nh, hd), dtype=np.float32)
            kb = np.repeat(k, g, axis=1)
            vb = np.repeat(v, g, axis=1)
            kcat = np.concatenate((kc, kb), axis=0)
            vcat = np.concatenate((vc, vb), axis=0)
            scores = np.einsum("bhd,khd->bhk", q, kcat) * (hd ** -0.5)
            allowed = np.ones((bsz, kcat.shape[0]), dtype=bool)
            if self.cfg.causal:
                allowed[:, kc.shape[0]:] = jj[None, :] <= jj[:, None]
            scores = np.where(allowed[:, None, :], scores, -np.inf)
            peak = np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores - peak)
            probs = ex / np.sum(ex, axis=-1, keepdims=True)
            out = np.einsum("bhk,khd->bhd", probs, vcat).reshape(bsz, nh * hd)
            o = out @ layer["wo"].T
            o = self._conv(o, layer["abase"], coef, 1)
            x = res + o
            res = x
            h = _BM.rms_norm(NP_OPS, np.asarray(x, dtype=np.float32), layer["ffn_norm"], self.eps, cast_f32=True, mul_in_x_dtype=False)
            coef2, hc2 = self._conv_prepare(h, layer["fbase"], layer["fproj"])
            gate = hc2 @ layer["wg"].T
            up = hc2 @ layer["wu"].T
            act = (gate / (1.0 + np.exp(-gate))) * up
            o = act @ layer["wd"].T
            o = self._conv(o, layer["fbase"], coef2, 1)
            x = res + o
        hid = _BM.rms_norm(NP_OPS, np.asarray(x, dtype=np.float32), w["out_norm"], self.eps, cast_f32=True, mul_in_x_dtype=False)  # type: ignore[operator]
        rows = hid[1:]
        logits = rows @ self.target_head.T
        return logits.astype(np.float32, copy=False), rows.astype(np.float32, copy=False)

    def draft_conf(self, st: DFlash2State, anchor: int, pos: int, depth: int):
        n = min(int(depth), self.max_draft)
        if n <= 0 or int(pos) != int(st.n_ctx):
            return [], []
        logits, rows = self.block_logits(st, anchor, pos)
        w = self._weights()
        hp = (rows @ w["sel_hidden"].T).astype(np.float32)  # type: ignore[operator]
        pcb, scb = w["pcb"], w["scb"]
        prev = int(anchor)
        toks: List[int] = []
        probs: List[float] = []
        rmax = min(n, int(rows.shape[0]))
        for r in range(rmax):
            row = logits[r]
            cand = np.argsort(-row, kind="stable")[:self.top_k]
            vals = row[cand].astype(np.float32)
            pred = pcb[prev]  # type: ignore[index]
            succ = scb[cand]  # type: ignore[index]
            sc = vals + (pred[None, :] * hp[r][None, :] * succ).sum(axis=-1)
            if self.softcap > 0:
                sc = self.softcap * np.tanh(sc / self.softcap)
            best = int(np.argmax(sc))
            prev = int(cand[best])
            peak = float(np.max(sc))
            ex = np.exp(sc.astype(np.float64) - peak)
            pr = ex / np.sum(ex)
            toks.append(prev)
            probs.append(float(pr[best]))
        return toks[:n], probs[:n]


def pack_bytes(config: dict, tensors: list, align: int = 0) -> bytes:
    """Serialize a DF2P pack (reference helper; tensors are raw bytes)."""
    header = []
    for k, v in config.items():
        header.append(f"cfg {k} {v}")
    offset = 0
    body = bytearray()
    for name, quant, shape, raw in tensors:
        if align:
            pad = (-offset) % align
            if pad:
                body.extend(b"\0" * pad)
                offset += pad
        if quant not in PackTypes:
            raise DFlash2PackError(f"unsupported DFlash2 pack tensor type {quant}")
        d0, d1 = int(shape[0]), int(shape[1])
        elements = d0 * d1
        expected = expected_nbytes(quant, elements)
        if quant in BlockLayout and elements % 32 != 0:
            raise DFlash2PackError(f"bad tensor bytes for {name}")
        if len(raw) != expected:
            raise DFlash2PackError(f"bad tensor bytes for {name}")
        header.append(f"t {name} {quant} {d0} {d1} {offset} {len(raw)}")
        body.extend(raw)
        offset += len(raw)
    header.append("end")
    hb = ("\n".join(header) + "\n").encode("utf-8")
    return Magic + struct.pack("<II", Version, len(hb)) + hb + bytes(body)
