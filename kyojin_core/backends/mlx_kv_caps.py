# SPDX-License-Identifier: MIT
"""KV store formats of the MLX serving engine (backends/registry.KV_CAPS, read by engine/ctx_plan): the TurboQuant packed planes at 4..6 bits
(backends/mlx_tq_kv, selected by KYOJIN_TQ = key bits:value bits:fp16 sink:fp16 window), else the fp16 store; no 8-bit store."""

KV_FORMATS = ("tq4", "tq5", "tq6", "fp16")


STORE_KNOBS: dict = {}                                                  # no served-default store: the engine sets none of its own


def kv_bytes_per_token(n_kv: int, head_dim: int, kbits: int, vbits: int) -> int:
    """bytes one more row of one layer takes in the packed store of this engine: kv/tq_format's layout (engine/ctx_plan.slot_cost)"""
    from kyojin_core.kv import tq_format
    return tq_format.bytes_per_token(n_kv, head_dim, kbits, vbits)


def engine_default_env(device) -> dict:
    """{knob: value} of the served-default stores of this engine ({}: none, every store takes the fit-driven gate format)"""
    return {}


def kv_format_env(bits, sink: int, window: int, states: dict | None = None) -> dict:
    """the env selecting the packed store with (key bits, value bits), an fp16 sink and an fp16 window"""
    return {"KYOJIN_TQ": f"{bits[0]}:{bits[1]}:{sink}:{window}"}
