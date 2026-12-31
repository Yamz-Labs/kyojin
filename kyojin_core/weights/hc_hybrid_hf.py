"""Weight resolver of the hc_hybrid family (graph/builders/hc_hybrid.py) in its HF checkpoint layout (fp8 block-128 linears + mxfp4 routed experts):
canonical graph names -> tensors read lazily from the HF shards.

Backend-specific expert classes and tensor conversions are reached through the weight binding
(`weights/binding.py`, chosen by the backend: `Backend.weight_binding()`) so importing this module requires no
`torch`, `mlx`, `triton`, or `Metal`."""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .formats import dequant_fp8_block, dequant_mxfp4
from .gguf_common import ExpertMat
from .pack_ops import fp8_native

# canonical suffix -> (hf suffix for HCA layers, hf suffix for MLA layers, kind)
_HCA = {"q_a": "self_attn.linear_q_down_proj", "q_b": "self_attn.linear_q_up_proj", "gate": "self_attn.gate_proj", "kv": "self_attn.linear_kv_proj",
        "o_b": "self_attn.o_proj"}
_MLA = {"q_a": "self_attn.q_a_proj", "q_b": "self_attn.q_b_proj", "gate": "self_attn.gate_proj", "kv_a": "self_attn.kv_a_proj_with_mqa", "o": "self_attn.o_proj"}
_DENSE = {"mlp.gate": "mlp.gate_proj", "mlp.up": "mlp.up_proj", "mlp.down": "mlp.down_proj", "moe.fc1": "block_sparse_moe.fc1_latent_proj",
          "moe.fc2": "block_sparse_moe.fc2_latent_proj", "moe.shared.gate": "block_sparse_moe.shared_experts.w1", "moe.shared.up": "block_sparse_moe.shared_experts.w3",
          "moe.shared.down": "block_sparse_moe.shared_experts.w2"}   # all FP8 block 128
_PLAIN = {"input_norm.weight": "input_layernorm.weight", "post_norm.weight": "post_attention_layernorm.weight", "moe.bias": "block_sparse_moe.e_score_correction_bias",
          "moe.scale": "block_sparse_moe.gate.routed_scaling_factor_param", "moe.latent_norm.weight": "block_sparse_moe.latent_norm.weight",
          "attn.q_a_norm.weight": None, "attn.kv_norm.weight": "self_attn.kv_layernorm.weight", "attn.kv_a_norm.weight": "self_attn.kv_a_layernorm.weight",
          "attn.vha_U": "self_attn.vha_postmix_U", "attn.vha_V": "self_attn.vha_postmix_V",
          "attn.ckv": "self_attn.core_attention.compressor.linear_wkv.weight", "attn.cgate": "self_attn.core_attention.compressor.linear_wgate.weight",
          "attn.cape": "self_attn.core_attention.compressor.ape", "attn.cnorm": "self_attn.core_attention.compressor.norm.weight"}

_EXPERT_PROJ = {"gate": "w1", "up": "w3", "down": "w2"}
_STORED_BF16 = ("attn.ckv", "attn.cgate")
_DENSE_NAMES = set(_DENSE)


def legacy_name(name: str, n_layer: int) -> str:
    """generic canonical name -> this resolver's: DSpark stage `mtp.{i}.x` -> `layers.{n_layer + i}.x`,
    routed experts `<L>.moe.experts.{gate,up,down}.weight` -> `<L>.moe.{w1,w3,w2}`. Other names pass unchanged."""
    m = re.match(r"mtp\.(\d+)\.(.+)$", name)
    if m:
        name = f"layers.{n_layer + int(m.group(1))}.{m.group(2)}"
    m = re.match(r"(.+)\.moe\.experts\.(gate|up|down)\.weight$", name)
    if m:
        name = f"{m.group(1)}.moe.{_EXPERT_PROJ[m.group(2)]}"
    return name


def _lp(layer):
    """HF key prefix of a layer: an int = model.layers.N. ; a str is already a prefix (DSpark stages: model.mtp.N.)"""
    return layer if isinstance(layer, str) else f"model.layers.{layer}."


def binding_of(backend):
    """the weight binding of `backend`: a backend class / instance (weight_binding()), a binding as is, or a backend kind string (a
    CLI / script entry), resolved once through the engine registry (backends/registry)"""
    if isinstance(backend, str):
        from ..backends import registry
        backend = registry.backend_class(backend, None)
    return backend.weight_binding() if hasattr(backend, "weight_binding") else backend


def _scale_key(k):
    """the FP8 scale tensor of weight `k`"""
    return (k[:-len(".weight")] + ".weight_scale_inv") if k.endswith(".weight") else k + "_scale_inv"


class HcHybridSource:
    def __init__(self, path, fw):
        self.fw = fw
        self.dir = os.path.expanduser(path)
        self.map = json.load(open(os.path.join(self.dir, "model.safetensors.index.json")))["weight_map"]
        self._open = {}

    def has(self, k):
        return k in self.map

    def raw(self, k):
        from safetensors import safe_open
        sh = self.map[k]
        if sh not in self._open:
            self._open[sh] = safe_open(os.path.join(self.dir, sh), "pt")
        return self._open[sh].get_tensor(k)

    def u8(self, k):
        return self.fw.hc_raw_u8(os.path.join(self.dir, self.map[k]), k)

    def fp8(self, k):
        """FP8 e4m3 block-128 weight `k` (+ its scale) -> float32 numpy, exact"""
        sk = _scale_key(k)
        return dequant_fp8_block(self.u8(k), self.raw(sk).float().numpy())

    def mxfp4(self, layer, e, w):
        b = f"{_lp(layer)}block_sparse_moe.experts.{e}.{w}.weight"
        return dequant_mxfp4(self.u8(b), self.u8(b + "_scale_inv"))


class HcHybridWeights:
    def __init__(self, path, backend="torch_ref", cfg=None, dtype=None):
        self.backend = backend
        self.fw = binding_of(backend)
        self.src = HcHybridSource(path, self.fw)
        self.cfg = cfg or json.load(open(os.path.join(self.src.dir, "config.json")))
        self.ratios = self.cfg["compress_ratios"]
        self.cache = {}
        self.keep_native = False
        self.dtype = dtype

    def _out(self, a, dt):
        if dt == "bf16" and self.dtype:
            dt = self.dtype
        return self.fw.tensor(a, dt)

    def _t(self, k, dt="bf16"):
        return self._out(self.src.raw(k).float().numpy(), dt)

    def _f8(self, k, dt="bf16"):
        if self.keep_native and self.fw.FP8_NATIVE and k.endswith("linear_o_group_proj"):
            return fp8_native(self.fw.ops, self.src.u8(k), self.src.raw(k + "_scale_inv"))
        if k.endswith("linear_o_group_proj") and self.fw.FP8_BLOCK:
            try:
                return self.fw.fp8_block(self.src.u8(k), self.src.raw(k + "_scale_inv").float().numpy())
            except KeyError:
                pass
        if dt == "bf16" and not self.dtype and self.fw.FP8_BLOCK:
            sk = _scale_key(k)
            try:
                u8 = self.src.u8(k)
                if u8.ndim == 2 and u8.shape[0] % 128 == 0 and u8.shape[1] % 128 == 0:
                    return self.fw.fp8_block(u8, self.src.raw(sk).float().numpy())
            except KeyError:
                pass
        try:
            return self._out(self.src.fp8(k), dt)
        except KeyError:
            return self._t(k, dt)

    def __call__(self, name):
        if name not in self.cache:
            self.cache[name] = self._resolve(name)
        return self.cache[name]

    def has_draft_head(self) -> bool:
        return any(k.startswith("model.mtp.") for k in self.src.map)

    def drop(self, prefix):
        for k in [k for k in self.cache if k.startswith(prefix)]:
            del self.cache[k]

    def _dspark(self, n):
        S, M = self.src, "model.mtp."
        dt_w = "bf16r" if self.keep_native else "bf16"
        if n == "main_proj.weight":
            try:
                return self._f8(M + "feature_projection.weight", dt_w)
            except KeyError:
                return self._t(M + "feature_projection.weight", dt_w)
        if n in ("main_norm.weight", "norm.weight"):
            return self._t(M + {"main_norm.weight": "feature_norm.weight", "norm.weight": "norm.weight"}[n])
        if n.startswith("head_hc."):
            f = n.split(".")[1]
            a = S.raw(M + "mhc_contract.hc_head_" + f).float().numpy()
            return self._out(a.T if f == "fn" else a, "f32")
        if n in ("markov_w1", "markov_w2"):
            return self._t(M + f"markov_head.markov_{n[-2:]}.weight", dt_w)
        if n == "conf.weight":
            return self._t(M + "confidence_head.projection.weight")
        raise KeyError(n)

    def _resolve(self, name):
        name = legacy_name(name, len(self.ratios))
        S = self.src
        root = {"embed.weight": "model.embed_tokens.weight", "head.weight": "lm_head.weight", "final_norm.weight": "model.norm.weight"}
        if name in root:
            dt_e = "bf16r" if (name == "embed.weight" and self.keep_native) else "bf16"
            return self._t(root[name], dt_e)
        if name.startswith("head_hc."):
            f = name.split(".")[1]
            k = {"fn": "model.mhc_contract.hc_head_fn", "base": "model.mhc_contract.hc_head_base", "scale": "model.mhc_contract.hc_head_scale"}[f]
            a = S.raw(k).float().numpy()
            return self._out(a.T if f == "fn" else a, "f32")
        if name.startswith("multimax."):
            return self._t("model.lm_head.multimax_" + name.split(".")[1], "bf16")
        if name.startswith("dspark."):
            return self._dspark(name[7:])
        m = re.match(r"layers\.(\d+)\.(.+)$", name)
        if m is None:
            raise KeyError(name)
        L, rest = int(m.group(1)), m.group(2)
        nl = len(self.ratios)
        P = f"model.layers.{L}." if L < nl else f"model.mtp.{L - nl}."
        mla = L < nl and self.ratios[L] == -2
        if rest.startswith("hc."):
            _, site, f = rest.split(".")
            h = P + {"attn": "self_attention_hyper_connection", "ffn": "mlp_hyper_connection"}[site] + "."
            if f == "fn":
                return self._out(S.raw(h + "mapping_proj.weight").float().numpy().T, "f32")
            if f == "base":
                return self._out(S.raw(h + "bias").float().numpy(), "f32")
            return self._out(np.array([S.raw(h + a).float().numpy().reshape(()) for a in ("alpha_pre", "alpha_post", "alpha_res")], np.float32), "f32")
        if rest == "attn.q_a_norm.weight":
            return self._t(P + ("self_attn.q_a_layernorm.weight" if mla else "self_attn.q_layernorm.weight"))
        if rest == "attn.sinks":
            return self._t(P + ("self_attn.core_attention.softmax_offset" if mla else "self_attn.core_attention.attn_sink"), "f32")
        if rest in _PLAIN and _PLAIN[rest]:
            dt = "f32" if rest in ("moe.bias", "moe.scale", "attn.cape") else ("bf16r" if self.keep_native and rest in _STORED_BF16 else "bf16")
            return self._t(P + _PLAIN[rest], dt)
        dt_lin = "bf16r" if (L >= nl and self.keep_native) else "bf16"
        if rest in ("attn.o_a", "attn.o_a.weight"):
            return self._f8(P + "self_attn.linear_o_group_proj", dt_lin)
        if rest in ("moe.router",):
            a = [S.raw(P + "block_sparse_moe.gate.weight").float().numpy(), S.raw(P + "block_sparse_moe.gate.weight_1").float().numpy()]
            return self._out(np.concatenate(a), "bf16r" if self.keep_native else "bf16")
        if rest in ("attn.k_b", "attn.v_b"):
            nh, nope, vd = self.cfg["hybrid_mla_num_attention_heads"], self.cfg["hybrid_mla_qk_nope_head_dim"], self.cfg["hybrid_mla_v_head_dim"]
            w = S.fp8(P + "self_attn.kv_b_proj.weight").reshape(nh, nope + vd, -1)
            return self._out(np.ascontiguousarray(w[:, :nope, :].transpose(0, 2, 1)) if rest.endswith("k_b") else w[:, nope:, :], "bf16")
        if rest.startswith("attn."):
            tab = _MLA if mla else _HCA
            k = rest[5:].removesuffix(".weight")
            if k in tab:
                return self._f8(P + tab[k] + ".weight", dt_lin)
        rk = rest.removesuffix(".weight")
        if rk in _DENSE_NAMES:
            return self._f8(P + _DENSE[rk] + ".weight", dt_lin)
        if rest in ("moe.w1", "moe.w2", "moe.w3"):
            if self.fw.PACKED_EXPERTS:
                key = f"layers.{L}.moe.packed"
                if key not in self.cache:
                    self.cache[key] = self.fw.packed_experts(S, P, self.cfg["n_routed_experts"], self.cfg["activation_situ_beta"], self.cfg["activation_situ_linear_beta"])
                return self.cache[key]
            return ExpertMat(self.fw.ops, S, P, rest[4:], self.cfg["moe_intermediate_size"])
        raise KeyError(name)
