# SPDX-License-Identifier: MIT
"""KV store formats of the torch serving engines (CUDA, ROCm; backends/registry.KV_CAPS, read by engine/ctx_plan): the packed stores
(GQA caches: kv/qc_static, KYOJIN_KV_BITS = key bits,value bits, tq4 = 4,4 and q8 = 8,8; MLA latent states: kv/mla_q8, KYOJIN_MLA_KV=q8), else the
fp16 store. All fit-driven (engine/ctx_plan): fp16 while it fits, the smallest gate-passing store of the id on overflow."""

KV_FORMATS = ("tq4", "q8", "fp16")


# served-default knob -> the caller knobs of the same store (any set = the caller chose): the GQA packed / TurboQuant store, the MLA latent
# store (kv/mla_q8; KYOJIN_MLA_KV=fp16 = off). server/graph_engine.apply_kv_default and engine/ctx_plan.apply_gate_format read it.
STORE_KNOBS = {"KYOJIN_KV_BITS": ("KYOJIN_KV_BITS", "KYOJIN_TQ"), "KYOJIN_MLA_KV": ("KYOJIN_MLA_KV",)}


def kv_bytes_per_token(n_kv: int, head_dim: int, kbits: int, vbits: int) -> int:
    """bytes one more row of one layer takes in the packed store of these engines: kv/qc_static's layout (engine/ctx_plan.slot_cost)"""
    from kyojin_core.kv import qc_static
    return qc_static.kv_bytes_per_token(n_kv, head_dim, kbits, vbits)


def engine_default_env(device) -> dict:
    """{knob: value} of the served-default stores of the runtime serving `device` (torch_serve.Runtime.kv_default, applied by server/graph_engine.
    load_pack when the caller sets no format for that store); {} = none: every store takes the fit-driven gate format (ctx_plan)"""
    from kyojin_core.backends import registry
    return {k: v for k, v in registry.graph_backend(device).kv_default.items() if v and k in STORE_KNOBS}


def kv_format_env(bits, sink: int = 0, window: int = 0, states: dict | None = None) -> dict:
    """the env selecting the packed store with (key bits, value bits); sink / window: not used by these stores. states (graph.states): an
    MLA latent state (kv_lora) takes 8 bits as the q8 latent store (kv/mla_q8, KYOJIN_MLA_KV=q8), a GQA cache the qc_static store
    (KYOJIN_KV_BITS); without states: KYOJIN_KV_BITS"""
    if states is None:
        return {"KYOJIN_KV_BITS": f"{bits[0]},{bits[1]}"}
    kv = [sp for sp in states.values() if isinstance(sp, dict) and sp.get("kind") == "kv"]
    env = {}
    if tuple(bits) == (8, 8) and any(sp.get("kv_lora") for sp in kv):
        env["KYOJIN_MLA_KV"] = "q8"
    if any(not sp.get("kv_lora") and sp.get("n_kv") is not None for sp in kv):
        env["KYOJIN_KV_BITS"] = f"{bits[0]},{bits[1]}"
    return env
