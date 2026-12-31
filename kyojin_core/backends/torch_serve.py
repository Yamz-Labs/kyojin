# SPDX-License-Identifier: MIT
"""The torch runtimes of the graph serving path, as one table: CUDA, a HIP build behind torch's cuda API, a `rocm` device, and the generic
reference (the last row takes whatever no accelerator claimed). backends/registry.graph_backend(device) returns the Runtime of a device;
server/graph_engine reads its fields and never names a runtime. What differs between two runtimes is a field of its row, never a second body."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from kyojin_core.graph.ops import get_ops

_TABLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "spec", "tables")

# (kernel row, backend name, env defaults, module that registers the backend). Data, not code: the model id -> kernel row (+ its norm_bias,
# EXL3-only rule) map is weights/ids/traits.SERVING; a model with no row takes the generic backend of the device (add.wire.load_backend).
KERNEL_ROWS = (
    ("exl3_gdn_gqa", "cuda-glm-qwen", {}, "kyojin_core.backends.cuda.blocks_exl3_gdn_kda"),
)

# served-default profiles gated on ONE cell: (profile, runtime) -> env defaults (the profile of a model id: weights/ids/traits.SERVING, exact id), applied with setdefault after the backend row (the caller's env wins).
# Scoped to where they were measured; every other model / backend keeps its own defaults.
#   gdn_dense_lr4096 / cuda (Qwen 3.8 27B, RTX 3090): 4096-row prefill chunk + budget with the causal_lower_right masked SDPA (flash, no MATH fp32 scores).
#   Gate 30/11: cold8K +9.7 %, passkey OK, full context 4 x 14.7K no OOM, 4u ms per BatchSpec round +0.4 % vs chunk 2048 (interleaved, 5 runs per arm).
#   The key is the model_type, not the pack: Q27 is the only qwen3_5 dense pack served on CUDA today; any other qwen3_5 pack served on CUDA (a smaller
#   Qwen 3.5 / 3.8) inherits chunk 4096 + LR without a gate of its own. Give it its own entry before serving it.
#   Chunk 8192 (02/12, opt-in KYOJIN_PREFILL_CHUNK/BUDGET=8192): cold 10K 1629 -> 1679 tok/s, served pf 8K +13 %, 32K +5 %, but the matrix cells
#   dec 32K -6 % and spec prose 8K / 32K -11 / -22 % (one prompt per cell; 8 short + 4 x 32K prompts: neutral) -> not a default (> 2 % rule).
#   + frozen spec cost table (KYOJIN_SPEC_POLICY_FROZEN = the shipped spec/tables/gdn_dense_lr4096_cuda_rtx3090.json, plain-step units measured on the RTX 3090):
#   the controller's choices depend on (prompt, config, table) only, so greedy text is reproducible across requests, prefix hits and restarts.
#   Gate 30/11 (RTX, prefix cache on): det 6/6 over 2 fresh servers (miss + 2 hits); 4u 237.3 / 236.5 / 235.8 vs adaptive best 238.4 (-0.8 %);
#   1u long A/B +0.9 %. Opt out: KYOJIN_SPEC_POLICY_FROZEN=0 (adaptive). Another CUDA GPU inherits the 3090's relative costs: re-measure there.
PROFILE_ENV = {
    "gdn_dense_lr4096": {"KYOJIN_PREFILL_CHUNK": "4096", "KYOJIN_PREFILL_BUDGET": "4096",
                         "KYOJIN_SPEC_POLICY_FROZEN": os.path.join(_TABLES, "gdn_dense_lr4096_cuda_rtx3090.json")},
    # raw GGUF NVFP4 / Q8_0 MoE experts on CUDA (Inkling 2 Mini): no profile, the prefill chunk is graph_spec.raw_moe_chunk (8192 / 4096 rows by
    # free VRAM: the 03/12 inkling2 profile's fixed 8192 OOMed the 32K speculative request on the RTX 3090).
}
# no served-default KV format on CUDA either (no kv_default store): the packed GQA store (kv/qc_static, KYOJIN_KV_BITS 4,4 = the id's `tq4` kv_gate
# format, same KV bytes as TurboQuant 4, tensor-core qdec; RTX q27 wikitext 0.775 vs fp16 0.790) is a FIT-DRIVEN FALLBACK: engine/ctx_plan keeps fp16
# while the asked context x users fits and takes it only on overflow; KYOJIN_KV_BITS / KYOJIN_TQ set by the caller always win.
# no served-default KV format on the hip build (no kv_default): every packed store stays opt-in or fit-driven (engine/ctx_plan: fp16 while it
# fits, else the id's kv_gate format). The q8 MLA latent store (KYOJIN_MLA_KV=q8): gate 12-12 (box, glm / hy4 / ernie, q8 vs fp16): speed equal
# within 1.5 % at pf 8K / dec 8K / dec 32K, hy4 KL 1.3e-3 > 1e-3. The GQA packed 4-bit store (12-13, Strix): a QSA pack (selection-fed) KL
# .020 / .030 at 8K / 32K, passkey lost, decode equal; a relbias + sink pack KL .0043 / .0054 vs an fp16 floor of .0013 / .0012, decode
# +0.4 % / -1.8 % at 8K / 32K: the packed kernels (kv/qc_sparse, kv/qc_static.attend_relbias) serve an explicit KYOJIN_KV_BITS.


@dataclass
class Runtime:
    label: str
    prefix: str                                          # of the device names it serves
    kind: str                                            # the wire.load_backend kind that serves it
    hip: bool | None = None                              # needs a HIP (True) / non-HIP (False) build of torch; None = any
    kernel_rows: tuple = ()
    native_rows: frozenset = frozenset()                 # kernel rows whose kernels are the native extension of this build
    profile_env: dict = field(default_factory=dict)
    kv_default: dict = field(default_factory=dict)       # served-default packed KV knobs
    loaders: list = field(default_factory=list)          # (model_type prefix or mechanism, loader fn, kill env): a full pack loader

    def claims(self, device) -> bool:
        return str(device).startswith(self.prefix) and (self.hip is None or self.hip == get_ops("torch").hip_build())

    def row_usable(self, row) -> bool:
        if row[0] in self.native_rows:
            from kyojin_core.ext import has_native_ext
            return has_native_ext()
        return True

    def pick(self, graph, device):
        """(backend, new_state, kind) serving `graph` on this device"""
        from kyojin_core.add import wire
        be, new_state, _ = wire.load_backend(self.kind, device)
        return be, new_state, self.kind

    def weights(self, kind, ws, device, graph, backend, fmt):
        from kyojin_core.add import wire
        from kyojin_core.weights.formats import GGUF_FMT
        packed = kind != "torch_ref"                      # the device backends: torch tensors, packed bytes where a kernel reads them
        if fmt == GGUF_FMT:
            return gguf_weights(ws, device, graph, backend, packed)
        return dense_or_raw(ws, device, graph, backend) if packed else wire.torch_weights(ws, device)


def fp8_native_names(graph, backend) -> set:
    from kyojin_core.weights.pack_descriptor import fp8_native_names as _fn
    return _fn(graph, backend)


def stored_dtype_names(graph, backend) -> set:
    from kyojin_core.weights.pack_descriptor import stored_dtype_names as _sd
    return _sd(graph, backend)


def _mtp_gguf_roles(ws, graph, raw_expert_fmts, fq_ok: bool):
    from kyojin_core.backends.foreign_quant_kernels import KQ_BLOCK_GROUP, MOE_KQ_FMTS
    from kyojin_core.weights.pack_descriptor import mtp_gguf_roles as _roles
    return _roles(ws, graph, raw_expert_fmts, fq_ok, kq_block_group=KQ_BLOCK_GROUP, moe_kq_fmts=MOE_KQ_FMTS)


def gguf_weights(ws, device, graph, backend, raw_native: bool):
    """a GGUF pack as torch tensors / expert stacks / row tables; raw_native: the backend's native kernels read the packed bytes of the
    formats it lists (raw_expert_fmts, raw_dense_fmts when the foreign-quant kernels are available)"""
    from kyojin_core.backends import torch_weights_backend as gguf_common
    from kyojin_core.backends.foreign_quant_kernels import fq_available
    fq_ok = raw_native and fq_available()
    from kyojin_core.weights.pack_descriptor import linear_weight_names
    lin_names, rec_names, non_lin = linear_weight_names(graph.nodes)
    raw_exp = getattr(backend, "raw_expert_fmts", ()) if raw_native else ()
    raw_dense = getattr(backend, "raw_dense_fmts", ()) if fq_ok else ()
    if raw_dense:
        from kyojin_core.backends.fp4_rows import loadable
        raw_dense = loadable(raw_dense, ws.formats(), device)
    mtp_lin, mtp_non_lin, mtp_exps = _mtp_gguf_roles(ws, graph, raw_exp, fq_ok)
    fp16_rows = set()
    if raw_dense and rec_names - mtp_non_lin:
        from kyojin_core.backends.fp4_rows import serves_from_one
        stored = {w: ws.get(w) for w in rec_names - mtp_non_lin if w in ws}
        fp16_rows = {w for w, t in stored.items() if len(t.shape) == 2 and serves_from_one(t.fmt, int(t.shape[1]), device)}
    non_lin |= rec_names - fp16_rows
    lin_names |= mtp_lin | fp16_rows
    non_lin |= mtp_non_lin
    exp_names = [w for n in graph.nodes if n.block == "moe_experts" for w in n.weights.values()] + mtp_exps
    return gguf_common.weights(ws, device, exp_names,
                              raw_fmts=raw_exp,
                              linear_names=lin_names - non_lin, raw_dense_fmts=raw_dense, fp16_rows=fp16_rows,
                              keep_stored=stored_dtype_names(graph, backend))


def stored_linears(graph, backend, device) -> dict:
    """format kept apart from its scales (FP8, MXFP4) -> the linears whose bytes stay stored: none unless this card has the products of the format (of both FP8
    formats: a pack mixes them) and they are asked for (fp4_rows.loadable). "trained_fp8" -> the linears that KYOJIN_TRAINED_FP8 rounds to FP8: that knob
    asks for the FP8 products by itself"""
    from kyojin_core.backends.foreign_quant_kernels import fq_available
    from kyojin_core.backends.fp4_rows import loadable
    from kyojin_core.ext.mlx import flags
    from kyojin_core.weights.formats import FP8_STORED_FORMATS as FP8, MXFP4_FMT
    from kyojin_core.weights.pack_descriptor import linear_weight_names
    raw = set(getattr(backend, "raw_dense_fmts", ()))
    has = lambda group, asked=False: group <= raw and fq_available() and group <= set(loadable(tuple(group), group, device, asked))
    fmts = [f for group in (FP8, {MXFP4_FMT}) if has(group) for f in group]
    if flags.value("trained_fp8") == "1" and has(FP8, True):
        fmts.append("trained_fp8")
    if not fmts:
        return {}
    lin, _, other = linear_weight_names(graph.nodes)
    return dict.fromkeys(fmts, lin - other)


def dense_or_raw(ws, device, graph, backend):
    """a packed pack on a torch-family backend: dense tensors as torch, packed ones raw"""
    from kyojin_core.backends import torch_weights_backend as gguf_common
    return gguf_common.dense_or_raw(ws, device, backend=backend, fp8_native=fp8_native_names(graph, backend), stored_linears=stored_linears(graph, backend, device),
                                   keep_stored=stored_dtype_names(graph, backend))


def _load_hc_hybrid_exl3(p, pack, device, arch):
    """an HC-hybrid EXL3 pack on a ROCm iGPU: HcHybridExl3Weights on TorchRocmBackend (k1 trellis kernels). Taken by the ids whose `loader` trait names it (weights/ids/traits.SERVING)."""
    from kyojin_core.backends.torch_ref import new_state
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    cfg = json.load(open(os.path.join(pack, "config.json")))
    p.weights = HcHybridExl3Weights(pack, cfg=cfg, dtype=os.environ.get("KYOJIN_SERVE_DTYPE", "f32"), device=device, linear="k1")
    p.backend, p.new_state = TorchRocmBackend(device), new_state
    from kyojin_core.server import pack_config
    return pack_config.bind_loaded(p, pack, cfg, arch)


CUDA = Runtime("cuda", "cuda", "cuda", hip=False, kernel_rows=KERNEL_ROWS, profile_env=PROFILE_ENV)
HIP = Runtime("hip", "cuda", "rocm", hip=True, kernel_rows=KERNEL_ROWS, native_rows=frozenset({"exl3_gdn_gqa"}),
              # ERNIE-5.5 on Strix: fp16 dense weights + fp16 residual stream eliminates ~672 f32<->f16 casts/tok (-12% p90 latency, passkey OK)
              profile_env={"dense_f32": {"KYOJIN_SERVE_DTYPE": "fp16", "KYOJIN_TORCH_STREAM": "fp16"}},
              loaders=[("hc_hybrid_exl3", _load_hc_hybrid_exl3, "")])          # keyed by mechanism: the ids table names who takes it
RUNTIMES = (HIP, CUDA, Runtime("rocm", "rocm", "rocm"), Runtime("torch_ref", "", "torch_ref"))
