# SPDX-License-Identifier: MIT
"""python -m kyojin_core.server --model PACK [--device cuda] [--port 8080] [-c CTX] [--arch FAMILY] [--model-id ID]

OpenAI-compatible server (/v1/chat/completions, /v1/completions, stream or not) over the graph path: the pack is loaded once (graph from its config's model_type,
backend row of graph_engine.KERNEL_ROWS (model id -> row: weights/ids/traits.SERVING), chat family + stop ids of kyojin_core.chat.registry), one SessionPool session, greedy requests on the shared speculative
decoder (the pack's own MTP head when it has one; KYOJIN_SPEC=0 = plain graph decode), sampled requests on the same executor without drafting.
--device mlx: the pack on the MLX Stepper (server/mlx_engine.py: one slot, FIFO, greedy only, exact prefix reuse from chunk-aligned snapshots); no torch imported."""
import argparse
import os
import sys


def quiet_idle_runtime(env=os.environ) -> None:
    """ROCm: the ROCr 1.21 of the torch wheels keeps one thread at 100 % of a core for as long as the process lives after its first kernel
    (AsyncEventsLoop, ROCm/TheRock#7051); without the rocprofiler registration it sleeps (gfx1151: 100 % -> 0 %, launch time unchanged).
    Read at runtime init, so set before the first device call. Kept on when a profiler tool is attached or the variable is already set."""
    if not (env.get("ROCP_TOOL_LIBRARIES") or env.get("HSA_TOOLS_LIB")):
        env.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")


def build_parser() -> argparse.ArgumentParser:
    """Server CLI parser (no torch/mlx/safetensors imports, so `kyojin launch` can validate server options before downloading)."""
    ap = argparse.ArgumentParser(prog="python -m kyojin_core.server", allow_abbrev=False,
                                 epilog="Set KYOJIN_SPEC=0 for plain decode without speculation.")
    ap.add_argument("--model", required=True, help="pack directory (config.json + tokenizer.json + weights)")
    ap.add_argument("--arch", default=None, help="chat family id (default: the family of the config's model_type)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("-c", "--ctx", type=int, default=0, help="context tokens per request. 0 = every request is planned for min(the config's maximum, 65536) and one may grow to min(maximum, 524288) "
                    "when the memory holds it; N = exactly N, planned and served")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--reserve-ahead", type=int, default=None, help="KV rows sized up front past the prompt (default 2048)")
    ap.add_argument("--slots", type=int, default=None, help="requests decoding together, one batched pass per step (default: auto, 1 = one request at a time); each slot is its own KV")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--no-vision", action="store_true", help="do not load the pack's vision tower (saves its memory); an image request is refused, naming this flag")
    ap.add_argument("--k-bits", type=int, default=None, help="packed KV cache bits for keys (2..8; 16 = fp16). Same flag as 1.x; sets KYOJIN_KV_BITS (kv/qc_static.py)")
    ap.add_argument("--v-bits", type=int, default=None, help="packed KV cache bits for values (default = --k-bits)")
    ap.add_argument("--native-only", action="store_true", help="forbid any legacy/external tree delegation (sets KYOJIN_NATIVE_ONLY=1)")
    ap.add_argument("--chat-template", default=None, metavar="FILE", help="Jinja chat template file instead of the pack's own (families that render with a template)")
    from kyojin_core.server import ablation, chat_defaults, mem_admit, sampling_defaults, v1_flags
    chat_defaults.add_args(ap)
    sampling_defaults.add_args(ap)
    mem_admit.add_args(ap)
    ablation.add_args(ap)
    v1_flags.add_args(ap)
    from kyojin_core.vision import image_cache
    image_cache.add_args(ap)
    return ap


def _run_load(pack: str, fn):
    """Run a pack-loading step with a concise single-line exit on expected pack/format errors (full traceback under KYOJIN_DEBUG)."""
    try:
        return fn()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        if os.environ.get("KYOJIN_DEBUG"):
            raise
        from kyojin_core.add.errors import AddError
        from kyojin_core.graph.spec import GraphError
        if isinstance(exc, (OSError, AddError, GraphError)) or type(exc).__name__ == "SafetensorsError":
            hint = " (unsupported model: see docs/SERVE_ANY_MODEL.md)" if isinstance(exc, GraphError) else ""
            sys.exit(f"[kyojin] cannot load {pack}: {exc}{hint}")
        raise


def main(argv=None):
    try:
        return _main(argv)
    except KeyboardInterrupt:
        sys.exit(130)


def _main(argv=None):
    quiet_idle_runtime()
    from kyojin_core.server import graceful
    graceful.install_signals()                                         # SIGTERM / SIGINT -> graceful stop (server/graceful.py)
    ap = build_parser()
    from kyojin_core.server import ablation, chat_defaults, mem_admit, sampling_defaults, v1_flags
    a = ap.parse_args(argv)
    for line in v1_flags.apply(a):                                     # V1 flags: mapped to their V2 knob, or SystemExit naming the V2 way
        print(f"[kyojin] {line}", flush=True)
    a.template_text = chat_template_text(a.chat_template)
    chat_def = chat_defaults.from_args(a)
    if (err := sampling_defaults.check(sampling_defaults.from_args(a))):
        sys.exit(err)
    from kyojin_core.server.http import listen_error
    if (err := listen_error(a.host, a.port)):
        sys.exit(f"[kyojin] {err}")
    if a.native_only:
        os.environ["KYOJIN_NATIVE_ONLY"] = "1"
    if a.k_bits is not None or a.v_bits is not None:
        kb = a.k_bits if a.k_bits is not None else a.v_bits
        vb = a.v_bits if a.v_bits is not None else kb
        os.environ["KYOJIN_KV_BITS"] = "16" if (kb >= 16 and vb >= 16) else f"{kb},{vb}"
    from kyojin_core.backends import caps, registry
    if registry.has(a.device, "native_engine"):                        # the backend-selection entry: the MLX serving engine
        from kyojin_core.backends import mlx_buffers
        mlx_buffers.apply()                                            # MLX command-buffer size: MLX path only, before anything imports mlx.core
        a.ablation_path = ablation.prepare_mlx(a, os.path.dirname(a.model) if os.path.isfile(a.model) else a.model)   # before anything loads
        return main_mlx(a)
    _al0 = None
    if caps.on_accel(a.device):
        from kyojin_core.server import alloc
        if (al := alloc.apply_default(model=a.model)):                              # before the first allocation (V1 parity: see server/alloc.py)
            _al0 = al
            print(f"[kyojin] CUDA allocator {al} (PYTORCH_CUDA_ALLOC_CONF overrides)", flush=True)
        from kyojin_core.backends.torch_vision.towers import apply_vision_flash
        if apply_vision_flash():
            print("[kyojin] vision flash attention: scoped AOTriton on", flush=True)
    from kyojin_core.kv import qc_static
    try:
        qc_static.bits()
    except ValueError as e:
        sys.exit(str(e))
    from kyojin_core.chat import registry
    from kyojin_core.server import App, make_server
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.add import wire
    from kyojin_core.engine import ctx_plan
    kv_explicit = ctx_plan.explicit_format()                           # before load_pack: the runtime's served-default store is not the caller's
    pk = _run_load(a.model, lambda: load_pack(a.model, a.device, a.arch))
    if caps.on_accel(a.device) and (al := alloc.apply_default(model=a.model, loaded=True)) and not _al0:   # big pack: the setting skipped for the weight copies, on for serving
        print(f"[kyojin] CUDA allocator {al} after the weight load (PYTORCH_CUDA_ALLOC_CONF overrides)", flush=True)
    base_dir = os.path.dirname(a.model) if os.path.isfile(a.model) else a.model
    if (abl := ablation.apply(pk, a, base_dir)):                       # --ablation (off by default): folded writers + runtime hooks, no weight edit
        print(f"[kyojin] ablation armed: {abl}", flush=True)
    env_notice(type(pk.backend).__name__, a.device)
    raw = wire.flatten_config(pk.config["raw"]) if isinstance(pk.config.get("raw"), dict) else {}
    declared = int(raw.get("max_position_embeddings") or 32768)
    ctx = a.ctx or min(declared, ctx_plan.PLAN_CTX)                    # what every conversation is planned for; the ceiling comes after the warm-up
    fam = registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=pk.tok_dir or base_dir, defaults=chat_def, template=a.template_text)
    template_check(fam, a)
    if (err := chat_defaults.check(fam, chat_def)):
        sys.exit(err)
    fam, chat_info = chat_defaults.apply_auto(a, fam, chat_def, lambda d: registry.get_family(pk.family, tokenizer=pk.tokenizer, model_dir=pk.tok_dir or base_dir, defaults=d, template=a.template_text))
    print(f"[kyojin] chat defaults: reasoning_effort={chat_info['reasoning_effort']} ({chat_info['source']})", flush=True)
    warm = []
    if not a.no_warmup:
        try:
            warm = pk.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": "Say hello."}]}).prompt)
        except Exception:                                              # noqa: BLE001  (a template that needs more fields: warm on plain text)
            warm = pk.tokenizer.encode("Hello, world. " * 8)
    req_slots = a.slots
    from kyojin_core.server.fit import kv_fits, plan_copies
    plog = lambda m: print(f"[kyojin] {m}", flush=True)                                                          # noqa: E731
    states, fmt = pk.graph.states, "explicit"
    if not kv_explicit:                                                # fit-driven KV format (ctx_plan): fp16 while ctx x users fits, the smallest
        fmt = ctx_plan.apply_gate_format(pk.model_type, a.device, log=plog, states=states,          # gate-passing store when it does not; set before
                                         fits_fn=kv_fits(states, raw, ctx, req_slots, log=plog, backend=a.device))    # the states are allocated
    plan_copies(states, raw, ctx, req_slots, fmt, log=plog, backend=a.device)           # a caller's format too: the decode copies reserve its KV
    if a.slots is not None:
        slots = a.slots
    else:
        from kyojin_core.server.slots import auto_slots
        slots = auto_slots(pk, ctx, cfg=raw)
        if slots > 1:                                                  # auto_slots budgeted every session at the full serving ctx: size each static KV once
            os.environ.setdefault("KYOJIN_SESSION_FLOOR", "max")       # (a solo user on a multi-slot server regrew + recaptured graphs: 8K decode 27-39 vs 50 tok/s)
    from kyojin_core.server.batch_engine import BatchGraphEngine
    freeze_loaded()
    eng = BatchGraphEngine.from_pack(pk, ctx, slots=slots, reserve_ahead=a.reserve_ahead, warm_ids=warm)   # one torch serving engine: slots=1 = the single-session spec path
    ablation.install(eng, pk)
    if not a.ctx:
        eng.ceiling = (states, raw, declared)                          # one conversation may grow past ctx (Engine._raise_ctx)
    eng.start()
    eng.ready.wait()
    from kyojin_core.server.fit import startup_decision
    serve, msg = startup_decision(eng.warm_report, explicit=bool(a.ctx))
    if not serve:
        eng.stop()
        sys.exit(msg)                                                  # never a silent eager server
    if msg:
        print(msg, flush=True)
    ctx = eng.ctx
    samp, samp_eff = sampling_defaults.for_pack(a, a.model, pk.tok_dir)
    app = App(eng, pk.tokenizer, fam, a.model_id or os.path.basename(os.path.normpath(a.model)), defaults=samp, stop_ids=pk.eos,
              memguard=mem_admit.build("torch", a.mem_budget_gib))
    from kyojin_core import vision
    from kyojin_core.vision import image_cache
    app.vision_off = vision.wire(fam, eng, a.model, a.device, off=a.no_vision, cache=image_cache.from_args(a, a.model))   # the pack's tower -> family.vision; else the by-name refusal (or None: text model)
    from kyojin_core import identity
    be_name = type(pk.backend).__name__
    app.identity = lambda _b=be_name: identity.identity(_b)
    app.sampling_sources = {k: v["source"] for k, v in samp_eff.items()}
    app.chat_info = chat_info
    print(identity.banner(be_name), flush=True)
    if pk.profile_env:
        print(f"served-default profile ({pk.model_type}): {' '.join(f'{k}={v}' for k, v in pk.profile_env.items())} (env overrides win)", flush=True)
    srv = make_server(app, a.host, a.port)
    print(f"kyojin core server ({pk.model_type} / {pk.family}, {type(pk.backend).__name__}, decoder {eng.status()['decoder']}, drafter {eng.status().get('drafter')}, ctx {ctx}) "
          f"on http://{a.host}:{srv.server_address[1]}", flush=True)
    freeze_after_warm()
    eng.port_open()
    from kyojin_core.server import graceful
    graceful.serve(srv, app, eng)                                      # until SIGTERM / SIGINT: drain, engine stop, disk checkpoints written, exit 0


def env_notice(name, device):
    """variables only another engine reads: named, never a silent no-op"""
    from kyojin_core.backends import registry
    from kyojin_core.server import env_scope
    kind = registry.device_kind(device)
    if (line := env_scope.notice(name, None, kind if kind in registry.FRAMEWORKS else "torch", kind)):
        print(line, flush=True)


def freeze_loaded():
    """imports and weights are in place, no graph or cache yet: what lives now lives as long as the server, so later collections (the engine collects to get
    device memory back from dead graphs, the decoding lanes waiting) walk only what serving made. Warm-up and serving objects stay collectable."""
    import gc
    gc.collect()
    gc.freeze()


def freeze_after_warm(freeze=False):
    """engine warm (weights, graphs, caches built): move every live object out of the cyclic GC's generations so a collection never walks them mid-decode. On for MLX only: on CUDA the freeze pinned ~1.2 GiB of warm-up tensors (cyclic garbage freed after the freeze is never collected; Qwen4 16 slots OOMed)"""
    import gc
    gc.collect()
    if freeze:
        gc.freeze()


def chat_template_text(path):
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError as e:
        sys.exit(f"--chat-template {path}: {e}")


def template_check(fam, a) -> None:
    """--chat-template on a family that renders in code (no Jinja template) would be a silent no-op: stop by name"""
    if a.template_text and fam.template != a.template_text:
        sys.exit(f"--chat-template: the {fam.name} chat family renders its prompt in code and cannot use a template file")


def main_mlx(a):
    """--device mlx: the pack on the MLX Stepper (server/mlx_engine.py), with RAM-safe continuous batching when slots > 1
    (server/mlx_batch.py, KYOJIN_MLX_BATCH=auto|1|0, --slots). No torch; mlx only on the engine thread.
    ctx default = mlx_engine.default_ctx (max_position capped by the KV fit, V1 Mac), at most ctx_plan.PLAN_CTX; one conversation may grow past it
    (Engine._raise_ctx); state capacity = ctx + reserve (built once, growable stores widened with the ceiling); prefill chunk =
    mlx_engine.default_chunk(ctx) unless KYOJIN_MLX_CHUNK."""
    from kyojin_core.chat import registry
    from kyojin_core.server import App, make_server
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.backends.mlx_memory import default_ctx
    from kyojin_core.server.mlx_meta import load_meta
    from kyojin_core.server import ablation
    env_notice("mlx", "mlx")
    meta = _run_load(a.model, lambda: load_meta(a.model, a.arch))
    from kyojin_core.engine import ctx_plan
    from kyojin_core.backends.mlx_memory import kv_fits
    req_slots = a.slots
    plog = lambda m: print(f"[kyojin] {m}", flush=True)                                                          # noqa: E731
    declared = ctx_plan.declared_max_ctx(meta.cfg) or ctx_plan.FALLBACK_CTX
    planned = a.ctx or min(declared, ctx_plan.PLAN_CTX)                # the KV format is chosen for what every conversation is planned for
    ctx_plan.apply_gate_format(meta.model_type, a.device, log=plog,                              # fit-driven KV format:
                               fits_fn=None if ctx_plan.explicit_format() else kv_fits(meta, planned, req_slots, log=lambda m: None))   # fp16 unless it does not fit
    ctx = a.ctx or min(default_ctx(meta, log=plog), ctx_plan.PLAN_CTX)  # planned: max_position capped by PLAN_CTX and the KV fit; the ceiling after the warm-up
    from kyojin_core.backends.mlx_memory import plan_copies
    plan_copies(meta, ctx, req_slots, log=plog)                        # before the engine: the dense decode copies reserve the KV (graph/block_exp)
    from kyojin_core.server import chat_defaults, mem_admit, sampling_defaults
    chat_def = chat_defaults.from_args(a)
    fam = registry.get_family(meta.family, tokenizer=meta.tokenizer, model_dir=meta.tok_dir, defaults=chat_def, template=a.template_text)
    template_check(fam, a)
    if (err := chat_defaults.check(fam, chat_def)):
        sys.exit(err)
    fam, chat_info = chat_defaults.apply_auto(a, fam, chat_def, lambda d: registry.get_family(meta.family, tokenizer=meta.tokenizer, model_dir=meta.tok_dir, defaults=d, template=a.template_text))
    print(f"[kyojin] chat defaults: reasoning_effort={chat_info['reasoning_effort']} ({chat_info['source']})", flush=True)
    warm = []
    if not a.no_warmup:
        try:
            warm = meta.tokenizer.encode(fam.render({"messages": [{"role": "user", "content": "Say hello."}]}).prompt)
        except Exception:                                              # noqa: BLE001
            warm = meta.tokenizer.encode("Hello, world. " * 8)
    eng = MlxEngine.from_pack(meta, ctx, reserve=a.reserve_ahead if a.reserve_ahead is not None else 256, warm_ids=warm, slots=req_slots,
                              ctx_auto=not a.ctx)
    ablation.install_mlx(eng, a.ablation_path)      # --ablation: armed by the engine loop on the stepper it builds
    if not a.ctx:
        eng.ceiling = (None, meta.cfg, declared)                       # None: the specs of the loaded graph (Engine._raise_ctx)
    eng.start()
    eng.ready.wait()
    if eng.load_error:
        sys.exit(f"mlx engine: {eng.load_error}")
    samp, samp_eff = sampling_defaults.for_pack(a, a.model, meta.tok_dir)
    app = App(eng, meta.tokenizer, fam, a.model_id or os.path.basename(os.path.normpath(a.model)), defaults=samp, stop_ids=meta.eos,
              memguard=mem_admit.build("mlx", a.mem_budget_gib))
    from kyojin_core import vision
    from kyojin_core.vision import image_cache
    app.vision_off = vision.wire(fam, eng, a.model, "mlx", off=a.no_vision, cache=image_cache.from_args(a, a.model))
    from kyojin_core import identity
    app.identity = lambda: identity.identity("mlx")
    app.sampling_sources = {k: v["source"] for k, v in samp_eff.items()}
    app.chat_info = chat_info
    print(identity.banner("mlx"), flush=True)
    srv = make_server(app, a.host, a.port)
    st0 = eng.status()
    print(f"kyojin core server ({meta.model_type} / {meta.family}, mlx, decoder {st0['decoder']}, ctx {eng.ctx or ctx}, slots {st0.get('slots', 1)}, prefill chunk {st0.get('prefill_chunk')}, "
          f"buffer cache {st0.get('cache_limit_gb')} GB ({st0.get('cache_rule')}), prefix ns {st0.get('pc_ns')}) on http://{a.host}:{srv.server_address[1]}", flush=True)
    freeze_after_warm(True)
    eng.port_open()
    from kyojin_core.server import graceful
    graceful.serve(srv, app, eng)                                      # until SIGTERM / SIGINT: drain, engine stop, disk checkpoints written, exit 0


if __name__ == "__main__":
    main()
