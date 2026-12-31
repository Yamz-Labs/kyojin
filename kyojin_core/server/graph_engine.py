# SPDX-License-Identifier: MIT
"""The graph path's pack loading and serving helpers (load_pack, backend rows, make_pick, open_disk, ...); the serving engine is
server/batch_engine.BatchGraphEngine (one slot: one graph.sessions.SessionPool session, its whole-prompt decoder, requests FIFO).

    pk = load_pack(pack, "cuda")                     # model-agnostic: model_type of the pack config -> graph builder, backend row, chat family, stop ids
    eng = BatchGraphEngine.from_pack(pk, ctx=65536, slots=1); eng.start()

Greedy requests (temperature 0) take the speculative decoder; a sampled request runs the same executor without drafting (GraphSpec pick= path).
Prompt prefill is chunked at graph_spec.PREFILL_CHUNK (1024). The static KV grows by live length (kv/live.py): reserve_ahead rows are sized up front past the
prompt, later growth recaptures the decode graphs once per new cap. Out of memory / any device error ends the request (reason memory / error), never the server.
Prefix reuse (same rules as batch_engine, KYOJIN_PC_KEEP=0 kills it, KYOJIN_PC_MIN = shortest reused prefix): a request whose prompt starts with the tokens the session
already holds reads only the rest (pool.reuse_prefix: continue as is, rewind an append KV, or restore the prompt-end snapshot of a recurrent / ring slot) and decodes
plain (no draft); other prompts take the speculative path, which resets the states in place. cached_tokens in the usage reports the reused prefix."""
from __future__ import annotations

import os
import sys

from .api import Sampling
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.spec.sampler import make_pick  # noqa: F401  (the engine's sampled pick)
from kyojin_core.weights.fastload import ensure_triton_cache
from kyojin_core.backends.torch_serve import fp8_native_names, stored_dtype_names  # noqa: F401  (re-exported: tests, tools)
from kyojin_core.weights.ids.traits import serving

ensure_triton_cache()            # server start: one persistent per-user Triton cache (an explicit TRITON_CACHE_DIR wins)

# The per-runtime facts (kernel rows, served-default profiles, full pack loaders, the backend pick, the weight readers) live with the backends:
# backends/registry.graph_backend(device) returns the Runtime that serves a device (backends/torch_serve); this
# module only reads it. The model id -> kernel row / profile map is weights/ids/traits.SERVING.
def _gb(device):
    from kyojin_core.backends import registry
    return registry.graph_backend(device)


def profile_env(model_type, device) -> dict:
    """the served-default env profile of this exact (model_type, runtime), {} when none"""
    return dict(_gb(device).profile_env.get(serving(model_type).get("serve_profile"), {}))


class Pack:
    """what load_pack returns: graph, backend, weights, new_state, tokenizer (encode / decode / eos_ids), family id, model_type, config, path,
    profile_env (the served-default env profile load_pack applied, see PROFILE_ENV)"""
    profile_env = None
    path = backend = model_type = config = spec_head = None      # set by load_pack / the full loaders (None until then)
    tok_dir = None                                                     # the tokenizer dir bind_tokenizer found (None: the pack dir)
    ablit_patches = None                                               # server/ablation: the runtime hooks of an armed refusal-direction preset


from .tok import Tok  # noqa: E402,F401  (one implementation; re-exported)


def loader_for(model_type, device):
    """(loader key, runtime label, loader fn) of the full pack loader this model type takes on this device's runtime, or None.
    The key is the `loader` mechanism the id table names for it (weights/ids/traits.SERVING), or a model_type prefix (frozen registry)."""
    gb = _gb(device)
    mech = serving(model_type).get("loader")
    for pre, fn, kill in gb.loaders:
        if (pre == mech or model_type.startswith(pre)) and not (kill and os.environ.get(kill, "1") == "0"):
            return pre, gb.label, fn
    return None


def apply_profile_env(model_type, device) -> dict:
    """set the profile's env defaults the caller did not set; returns what it set"""
    applied = {k: v for k, v in profile_env(model_type, device).items() if k not in os.environ}
    os.environ.update(applied)
    if "KYOJIN_PREFILL_CHUNK" in applied or "KYOJIN_PREFILL_BUDGET" in applied:
        os.environ["KYOJIN_PREFILL_CHUNK_PROFILE"] = "1"                 # the chunk is the profile's, not the caller's: spec.graph_spec.profile_chunk_cap may lower it on tight VRAM
    return applied


from kyojin_core.backends.torch_kv_caps import STORE_KNOBS as KV_KNOBS  # noqa: E402  (served-default knob -> the caller knobs of its store)


def apply_kv_default(device) -> dict:
    """the runtime's served-default KV formats (torch_serve.Runtime.kv_default: {knob: value}, knobs of KV_KNOBS), each only when the caller set no
    format for that store; returns what it set"""
    d = {k: v for k, v in _gb(device).kv_default.items()
         if v and k in KV_KNOBS and not any(os.environ.get(c, "").strip() for c in KV_KNOBS[k])}
    os.environ.update(d)
    return d


def _check_kv(p, applied: dict) -> None:
    """KYOJIN_KV_BITS layout gate at load; a graph the runtime's DEFAULT packed store cannot hold, or does not serve (qc_static.default_skip),
    keeps the fp16 store (a caller's value raises / is kept)"""
    from kyojin_core.kv import qc_static
    try:
        qc_static.check_graph(p.graph, p.backend)
        why = qc_static.default_skip(p.graph) if "KYOJIN_KV_BITS" in (applied or {}) else ""
    except ValueError as e:
        if "KYOJIN_KV_BITS" not in (applied or {}):
            raise
        why = str(e).split(';')[-1].split('.')[0].strip()
    if why:
        os.environ.pop("KYOJIN_KV_BITS", None)
        applied.pop("KYOJIN_KV_BITS", None)
        print(f"[kyojin] default packed KV off for this model (fp16 KV): {why}", flush=True)


def _quantised(config) -> bool:
    raw = config.get("raw") if isinstance(config.get("raw"), dict) else {}
    return any(isinstance(c, dict) and (c.get("quantization_config") or c.get("quantization")) for c in (raw, raw.get("text_config")))


def backend_row(model_type, device, config=None, pack=None):
    """(kernel row, runtime, backend name, backend attributes, env defaults, module) of this model id on this device, None for the generic backend"""
    from kyojin_core.add import wire
    gb = _gb(device)
    sv = serving(model_type)
    r = next((r for r in gb.kernel_rows if r[0] == sv.get("kernel_row")), None)
    row = (r[0], gb.label, r[1], {"norm_bias": float(sv.get("norm_bias", 0.0))}, r[2], r[3]) if r else None
    if row is not None and sv.get("exl3_only"):
        if config is None or not wire.is_exl3_pack(config, pack=pack):
            return None
    if row is not None and config is not None and _quantised(config) and not wire.is_exl3_pack(config, pack=pack):
        return None                                          # its linears read EXL3 and dense weights: any other quantisation goes through the generic binder
    if row is not None and not gb.row_usable(row):
        return None
    return row


def pack_defaults(pack: str) -> dict:
    """settings.PACK_DEFAULTS of this pack: int8 prompt read on when its own qat_quantization_spec.json says it was trained on symmetric per-token int8
    activations (one top-level `activations` recipe; a recipe per module group, or any other format, asks for nothing)"""
    from kyojin_core.server import pack_config
    act = pack_config.read(pack, "qat_quantization_spec.json").get("activations")
    if isinstance(act, dict) and (act.get("format"), act.get("symmetry"), act.get("granularity")) == ("int8", "symmetric", "dynamic_per_token"):
        return {"KYOJIN_PF_INT8": 1}
    return {}


def load_pack(pack: str, device: str = "cuda", arch: str | None = None) -> Pack:
    """the pack ONCE: weights are opened lazily (the backend caches them by canonical name), so every executor / head on this backend shares one copy.
    arch: chat family id override (default: the family of the config's model_type)"""
    import importlib
    from kyojin_core import settings
    from kyojin_core.add import source, wire
    from kyojin_core.chat import registry
    from kyojin_core.graph import builders
    from kyojin_core.weights.pack_descriptor import PackDescriptor
    desc = PackDescriptor.from_path(pack)
    config, mt = desc.config, desc.model_type
    row = backend_row(mt, device, config=config, pack=pack)
    if row is not None:
        for k, v in row[4].items():
            os.environ.setdefault(k, v)
    settings.PACK_DEFAULTS.clear()
    settings.PACK_DEFAULTS.update(pack_defaults(pack))
    if settings.PACK_DEFAULTS.get("KYOJIN_PF_INT8") and settings.get("KYOJIN_PF_INT8"):
        print("[kyojin] the pack declares int8 activations: int8 prompt read allowed (KYOJIN_PF_INT8=0 = exact)", flush=True)
    applied = apply_profile_env(mt, device)
    applied.update(apply_kv_default(device))
    p = Pack()
    p.path, p.model_type, p.config = pack, mt, config
    p.profile_env = applied                                  # what the served-default profile set (the caller's env overrides are not in it)
    ld = loader_for(mt, device)
    if ld is not None:                                      # a registered full loader for this (model_type, runtime): weights + backend wired by that function
        p = ld[2](p, pack, device, arch)
        _check_kv(p, applied)                               # its graph goes through the same KV layout / default gate as the generic path
        return p
    ws = wire.open_ws(pack, config)
    bc = wire.graph_config(config)
    names = wire.graph_names(ws, config)                            # builders written against llama.cpp names test presence with the FILE names (blk.N.*): both spellings
    p.graph = builders.build(bc, names)
    if row is not None:
        mod = importlib.import_module(row[5])
        if hasattr(mod, "register"):                                                      # duck: optional entry of a kernel-row module
            mod.register()
        from kyojin_core.backend import get_backend
        from kyojin_core.backends import torch_ref as T
        p.backend, p.new_state = get_backend(row[2]), T.new_state
        for k, v in row[3].items():
            setattr(p.backend, k, v)
        p.backend.plan_graph(p.graph)
        _check_kv(p, applied)                                                             # KYOJIN_KV_BITS layout gate: refuse at load, never per request
        p.weights = wire.raw_weights(ws)
    else:
        gb = _gb(device)
        p.backend, p.new_state, kind = gb.pick(p.graph, device)
        p.backend.plan_graph(p.graph)
        _check_kv(p, applied)                                                             # KYOJIN_KV_BITS layout gate: refuse at load, never per request
        p.weights = gb.weights(kind, ws, device, p.graph, p.backend, config["format"])
    from kyojin_core.weights import params_json as MN
    if os.path.isdir(pack) and MN.has_params_pack(pack):         # the hybrid in either spelling: per-expert MXFP4 tensors -> the canonical expert stacks the graph names
        p.weights = MN.bind_experts(p.weights, ws, device=device)
    if not getattr(p.weights, "binds_in_perm", False):          # duck: p.weights is a plain callable; binds_in_perm is a function attribute set by the GGUF binder
        wire.refuse_in_perm(ws)                             # converter column orders (GGUF qwen35 V-tiled out_proj): bound by gguf_common.weights and the MLX binder only
    try:                                                    # weights must exist once in host memory (rss + page cache <= 1.1 x pack); logged only
        from kyojin_core.weights import residency
        files = source.weight_files(pack)
        residency.check_load(files, log=lambda m: print(m, file=sys.stderr, flush=True), ws=ws)
    except MemoryError:
        raise
    except Exception: pass
    from kyojin_core.server import pack_config
    p.tok_dir, p.tokenizer, p.family, p.eos = pack_config.bind_tokenizer(pack, mt, desc.graph_cfg(), arch, desc.stop_meta())    # tok_dir is also the model_dir of the chat family (tokenizer_config.json / chat_template)
    if p.spec_head is None:
        _bind_config_head(p)
    return p


def _bind_config_head(p):
    """the pack's declared head, or an external block drafter pack asked for (KYOJIN_DRAFT_DIR / --dflash-dir: DFlash / DFlash2 / speculators
    DSpark, spec/heads/block_drafter), bound once at load as the pool head every session drafts with. None bound: the session falls back to
    greedy_decoder (the pack's own MTP head, else plain)."""
    from kyojin_core.spec.binder import bind_pool_head, draft_sources, pack_dir_of
    from kyojin_core.spec.heads.rnn_head_cfg import head_config
    hc = head_config(p.config, getattr(p, "tok_dir", None))
    raw = (p.config or {}).get("raw")
    cfg = hc or (raw if isinstance(raw, dict) else {})
    built = getattr(getattr(p, "graph", None), "config", None) or {}
    if built.get("draft.kv_layers"):                                     # a drafter over the target's own K/V: its keys are the builder's
        p.spec_head = bind_pool_head(p, built)
    elif hc or draft_sources(pack_dir=pack_dir_of(p), cfg=cfg):
        p.spec_head = bind_pool_head(p, cfg)
    if p.spec_head is None:                                              # a drafter left behind would otherwise be silent: only bind failures log
        print("[kyojin] no draft head bound at load (drafter looked for: --draft-pack / --dflash-dir, the pack's manifest, <pack>/drafter, beside the pack); "
              "a head in the model's own weights binds with its sessions", file=sys.stderr, flush=True)


def _alloc_bytes():
    rt = get_runtime("torch")
    return rt.active_bytes() if rt.accel() else None


def _free_gb():
    rt = get_runtime("torch")
    return rt.mem_info()[0] / 2 ** 30 if rt.accel() else None


def open_disk(eng, pk):
    """the disk KV tier of a torch engine (engine/kv_disk.from_env: on with --kv-disk DIR / KYOJIN_KV_DISK, V1 CUDA / ROCm parity). The namespace holds
    the backend class, the device, the prefill chunk and the KV format besides the pack identity"""
    from kyojin_core.engine.kv_disk import open_kv_disk
    pool = eng.pool
    open_kv_disk(eng, ("torch", pk.path, pool.chunk),
                 dict(be=type(pk.backend).__name__, dev=str(pool.dev), model_type=pk.model_type))
    return eng
