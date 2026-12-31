# SPDX-License-Identifier: MIT
"""MLX loaders: pack -> a `make()` that binds the weights on the engine thread and returns a Stepper.

No mlx is imported at module import time.
"""
from __future__ import annotations

import os
import time

from kyojin_core.backends import mlx_memory
from kyojin_core.weights import residency
from kyojin_core.weights.names import family_for
from kyojin_core.engine import startup, warmup
from kyojin_core.engine.kv_budget import CHUNK_ROW_BYTES, HEAVY_ROW_BYTES, is_heavy, physical_ram_bytes, reclaimable_bytes
from kyojin_core.engine.runtime_iface import get_runtime
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.server import mlx_meta
from kyojin_core.server.mlx_meta import _begin_stepper_load, _make_fresh, end_load_cache

rt = get_runtime("mlx")


def hc_hybrid_exl3_stepper_factory(pack, cfg, cap, chunk, log=print):
    """the ERNIE-5.5 EXL3 pack on the MLX backend, same wiring as the offline Mac runs: graph from the config, HcHybridExl3Weights(backend='mlx'), every weight
    bound and evaluated once, Executor over new_state_fixed(cap) states, Stepper(chunk). Runs on the engine thread."""

    def make():
        mx, _ = _begin_stepper_load(cap)
        from kyojin_core.graph.builders import build
        from kyojin_core.backends.mlx import MLXBackend
        from kyojin_core.backends.mlx_mla import new_state_fixed
        from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
        from kyojin_core.spec import binder
        t0 = time.time()
        g = build(cfg)
        W = HcHybridExl3Weights(pack, backend="mlx", cfg=cfg)

        def load(nm):
            W(nm)
            if nm.endswith((".moe.w2", ".moe.experts.down.weight")):
                rt.materialize([v for v in W.cache.values() if isinstance(v, mx.array)][-1:])
        for nm in sorted(g.weight_names()):
            load(nm)
        log(f"mlx engine: weights {time.time() - t0:.0f}s active {rt.active_bytes() / 2 ** 30:.1f} GB bound {len(W.bound)}, state cap {cap}, chunk {chunk}")
        end_load_cache(mx)
        mlx_memory.apply_cache_after_load(mx, log, ctx_tokens=cap)                 # the generic stepper's cache rule (room after the weights): RAM/32 starved the 8K prefill chunk (ERNIE moe 2383 -> 1884 ms at 16 GiB)
        # KYOJIN_SPEC=0 at load: no head weights in memory
        bound = mlx_meta._bind_drafter(pack, cfg, g, MLXBackend(), W, cap, log=log, kinds=("dspark",), load=load)[0] if binder.enabled() else None
        if bound is not None:
            log(f"mlx engine: head weights {time.time() - t0:.0f}s active {rt.active_bytes() / 2 ** 30:.1f} GB")
        fresh = _make_fresh(g, MLXBackend, W, new_state_fixed(cap), chunk, bound=bound, arm=bound.arm if bound else None)
        return fresh()
    return make


def _apply_stream_dtype(be_shared, graph, weights, has_stream_flag: bool, log_fn) -> None:
    """the per-graph default residual stream dtype; with an fp16 stream the dense bf16 weights are cast to fp16 once"""
    f16 = rt.dtype("float16")
    if not has_stream_flag:
        from kyojin_core.graph.block_math import default_stream_for
        from kyojin_core.graph.device_blocks import STREAM_DTYPES
        name = default_stream_for(graph)
        be_shared.__dict__["_stream"] = rt.dtype(STREAM_DTYPES[name])
        log_fn(f"engine: residual stream {name} (per-graph default; MoE router products stay fp32)")
    if be_shared.stream == f16 and hasattr(weights, "set_dense_dtype"):
        log_fn(f"engine: dense bf16 weights -> fp16 once: {weights.set_dense_dtype(f16)} tensors")


# Optional fast-path steppers by mechanism (the id table weights/ids/traits.SERVING names one per model id as `mlx_stepper`); every
# other model uses `generic_stepper_factory` (format-driven weights + catalog graph builder + MLXBackend + Stepper).
STEPPERS = {
    "hc_hybrid_exl3": (lambda *a, **kw: hc_hybrid_exl3_stepper_factory(*a, **kw), mlx_memory._hc_hybrid_exl3_chunk),
}


def stepper_builder(model_type: str):
    from kyojin_core import device
    from kyojin_core.weights.ids.traits import serving
    if device.installed() is None:      # an eager pass submits to the GPU while it is built only with a device (graph/exec._submitter): in-process
        device.install("mlx")           # callers (tools) must run what the server runs; without it DS4.1 1-row read ~25 ms a step for ~19 served
    kind = serving(model_type).get("mlx_stepper")
    if kind in STEPPERS:
        return STEPPERS[kind]
    return generic_stepper_factory, mlx_memory._env_chunk


def generic_stepper_factory(pack, cfg, cap, chunk, log=print):
    """Generic model-free MLX stepper for any pack format (EXL3 / GGUF / safetensors) and any model with a catalog graph builder."""
    from kyojin_core.graph.builders.mla_moe import MLX_UNSUPPORTED
    if str(cfg.get("model_type")) in MLX_UNSUPPORTED:                    # a builder exists (torch side), but no MLX weight table: refuse by name, not a KeyError mid-load
        raise ValueError(f"model_type {cfg.get('model_type')!r} is unsupported on MLX (no MLX weight table; builders/mla_moe.MLX_UNSUPPORTED)")

    def make():
        mx, wired = mlx_meta._begin_stepper_load(cap)
        from kyojin_core.graph import builders
        from kyojin_core.graph.exec import Executor
        from kyojin_core.backends.mlx import MLXBackend
        from kyojin_core.backends.mlx_mla import new_state, new_state_fixed
        from kyojin_core.backends.mlx_stepper import Stepper
        from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
        t0 = time.time()
        mt = cfg.get("model_type") or ""
        fam = family_for(mt)
        W = MlxPackWeights(pack, family=fam)
        stored = set(W.names())                             # before the fusion adds its "a+b" names, which no file holds
        g = builders.build(mlx_meta._builder_cfg(cfg), stored)
        W.plan_fusion(g)                                    # same-input linears bound as one concatenated product (weights/fuse_linear.py)
        tables = {n.weights["table"] for n in g.nodes if "table" in n.weights and n.block != "embed"}        # read by row from the disk
        startup.wait_for_room(residency.device_bytes(W.ws, stored, tables), reclaimable_bytes, physical_ram_bytes(), log=lambda s: log("mlx generic engine: " + s))
        t_bind = time.time()
        for nm in sorted(g.weight_names(optional=True)):
            W(nm)
        _lp = W.load_prof
        if _lp.get("moe_bytes"):      # where the bind time went: waiting for the disk (expert reads) vs the device copy vs everything else (dense binds)
            _bt = time.time() - t_bind
            log(f"mlx generic engine: load profile {_bt:.1f}s bind = expert read wait {_lp.get('moe_wait_s', 0.0):.1f}s ({_lp['moe_bytes'] / 2 ** 30:.0f} GiB, "
                f"{_lp['moe_bytes'] / 2 ** 30 / max(_lp.get('moe_wait_s', 0.0), 1e-3):.1f} GiB/s while waited) + expert device copy {_lp.get('moe_dev_s', 0.0):.1f}s "
                f"+ dense/other {max(_bt - _lp.get('moe_wait_s', 0.0) - _lp.get('moe_dev_s', 0.0), 0.0):.1f}s; the rest of 'weights' = heads, chunk probe")
        for n in g.nodes:                                              # image-row router biases (vision prompts): bound now, the source closes after the load
            b = n.weights.get("bias") if n.block == "moe_route" else None
            if b and b.endswith(".bias") and (b[:-5] + ".bias_vl") in W:
                W(b[:-5] + ".bias_vl")
        be_shared = MLXBackend()
        _apply_stream_dtype(be_shared, g, W, bool(_flags.value("mlx_stream")), log)
        bound, copy_only = mlx_meta._bind_drafter(pack, cfg, g, be_shared, W, cap, log=log)
        spec_depth = bound.depth if bound else 0
        n_mat, s_mat = W.materialize({n.weights.get("table") for n in g.nodes if n.block == "embed"})        # hook: expert stacks / device embeds built at load, not by the first user
        if n_mat:
            log(f"mlx generic engine: materialised {n_mat} lazy weights in {s_mat:.1f}s, active {rt.active_bytes() / 2 ** 30:.1f} GB")
        W.release_source()
        mlx_meta.end_load_cache(mx)                                              # load-time scratch dropped before the cache rule is applied
        compile_ok = mlx_meta._all_states_fixed(g) and not mlx_meta._host_row_reads(g, W)            # hook: embed row tables are compiled-step inputs (mlx_stepper)
        # fixed pre-sized KV also when only callable weight rows block mx.compile (stored GGUF): the eager step then reads the live bucket of a fixed buffer
        # (Stepper._set_live) instead of re-concatenating the whole growing KV every token (Q35 GGUF decode 22.6 -> 17.6 ms @32K, 28.8 -> 19.9 ms @65K).
        # Only without a speculative drafter (or with the copy-only one, whose plain stretches are the decode): the multi-row verify / rewind path
        # measured -15 % on Q27 GGUF (spec_depth 3) at 1.7K.
        fixed_eager = (not compile_ok) and mlx_meta._all_states_fixed(g) and (not spec_depth or copy_only)
        state_fn = new_state_fixed(cap) if (compile_ok or fixed_eager) else new_state
        forced = bool(_flags.value("mlx_chunk"))
        wide = (not forced and mlx_memory._ram_bytes() >= 128 * 2 ** 30 and rt.active_bytes() < 35 * 2 ** 30
                and any(v.startswith("qexperts-") for v in W.bound.values()))
        from kyojin_core.engine import ced as CED
        acfg = mlx_memory._ced_attn_cfg(g)
        ced_pack = acfg is not None and CED.plan(acfg) is not None
        cache_lim = mlx_memory.apply_cache_after_load(mx, log, ctx_tokens=cap)

        def probe(piece, free, cache_bytes):
            def run_rows(n):
                s = Stepper(Executor(g, be_shared, W, new_state_fixed(2 * mlx_meta.CHUNK_PROBE_ROWS + 64)), chunk=n, compile=False)
                rt.materialize(s.prefill(mlx_meta.probe_ids(warmup.vocab_cfg(g, cfg), n)))
                del s
            try:
                return mlx_memory.probe_chunk(piece, free, run_rows, mx, rows=mlx_meta.CHUNK_PROBE_ROWS, cache_bytes=cache_bytes,
                                               warm_rows=mlx_meta.CHUNK_PROBE_ROWS // 2)
            finally:
                rt.empty_cache()

        eff_chunk, engine_chunk = startup.prefill_chunk(
            chunk, forced=forced, explicit=os.environ.get("KYOJIN_MLX_CED_CHUNK") if ced_pack else None, long_layout=ced_pack, wide=wide,
            cache_bytes=cache_lim, free=lambda: mlx_memory.plan_free_bytes(mx),
            row_bytes=lambda: HEAVY_ROW_BYTES if is_heavy(rt.active_bytes(), mlx_memory._ram_bytes()) else CHUNK_ROW_BYTES,
            probe=probe, probe_rows=mlx_meta.CHUNK_PROBE_ROWS, log=lambda s: log("mlx generic engine: " + s))
        log(
            f"mlx generic engine: {mt} weights {time.time() - t0:.1f}s active {rt.active_bytes() / 2 ** 30:.1f} GB "
            f"wired {wired / 2 ** 30:.0f} GB bound {len(W.bound)}, state cap {cap}, chunk {eff_chunk}, compile={compile_ok}, spec_depth={spec_depth}"
        )

        def _arm(s):
            s.ex.seg_compile = mlx_meta._eager_segments(g, compile_ok)   # eager passes: runs of stateless nodes compiled (graph/exec.py)
            if bound is not None:
                bound.arm(s)

        fresh = mlx_meta._make_fresh(g, lambda: be_shared, W, state_fn, eff_chunk, compile=compile_ok, bound=bound, arm=_arm, engine_chunk=engine_chunk)
        return fresh()
    return make
