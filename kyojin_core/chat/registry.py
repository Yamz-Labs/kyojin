# SPDX-License-Identifier: MIT
"""Chat family registry: ONE place that maps a family id (or a config's model_type) to a chat family.

A family is any object with
    name: str
    render(body: dict) -> Rendered          (OpenAI chat body -> prompt text + what the parser needs)
    parser(rendered) -> ReplyParser          (see events.py: feed / finish -> events)
and optional attributes `think_tags`, `vision`. A new model adds a row here (id + model_types) and, when its format is new, one family module; it never adds a parser to a server.
A row also carries the config model_types, chat_prefixes (unlisted model_types that still pick the family, e.g. any "qwen*") and the family's stop strings (data, not code).
Factories are called as factory(tokenizer, model_dir, template=None, defaults=None, **extra) and imported lazily, so importing the registry costs nothing."""
from __future__ import annotations

import importlib
import os
from typing import Any, Callable

from .base import ChatError
from kyojin_core.ext.mlx import flags as _flags

_FACTORIES: dict[str, Callable[..., Any]] = {}
_MODEL_TYPES: dict[str, str] = {}
_PREFIXES: list = []                      # (prefix, family id), registration order
_STOPS: dict[str, tuple] = {}
GENERIC_STOPS = ("<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<end_of_turn>", "<|endoftext|>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
                 "<end_of_utterance>", "<eos>", "<turn|>")


def register_family(family_id: str, factory: Callable[..., Any], model_types: tuple = (), prefixes: tuple = (), stops: tuple = (), replace: bool = False) -> None:
    if family_id in _FACTORIES and not replace:
        raise ValueError(f"chat family {family_id!r} is already registered")
    _FACTORIES[family_id] = factory
    _STOPS[family_id] = tuple(stops)
    for mt in model_types:
        _MODEL_TYPES[mt] = family_id
    for pf in prefixes:
        _PREFIXES.append((pf, family_id))


def _lazy(module: str, attr: str) -> Callable[..., Any]:
    def make(*a, **k):
        return getattr(importlib.import_module(f"{__package__}.{module}"), attr)(*a, **k)
    make.__name__ = f"{module}.{attr}"
    return make


def families() -> list[str]:
    return sorted(_FACTORIES)


def stop_tokens_of(family_id: str) -> tuple:
    """Stop strings of a family (a pack with no row, family generic / jinja: the plain end-of-generation texts of llama.cpp's vocab loader)."""
    if family_id in ("generic", "jinja"):
        return GENERIC_STOPS
    try:
        return _STOPS[family_id]
    except KeyError:
        raise KeyError(family_id) from None


def family_of(model_type: str, fallback: str | None = "env") -> str:
    """Family id of a config's model_type (exact row, else a registered prefix); `fallback` (e.g. "jinja": the pack's own template + the <tool_call> parser) when unknown, else ValueError."""
    fid = _MODEL_TYPES.get(model_type)
    if fid is None:
        fid = next((f for pf, f in _PREFIXES if model_type.startswith(pf)), None)
    if fid is not None:
        return fid
    if fallback == "env":                                                    # KYOJIN_CHAT_FALLBACK (default on): no row -> the pack's own template + the <tool_call> parser
        fallback = None if _flags.value("chat_fallback") == "0" else "jinja"
    if fallback is not None and fallback in _FACTORIES:
        return fallback
    raise ValueError(f"no chat family for model_type {model_type!r}")


def get_family(family_id: str, tokenizer=None, model_dir: str = "", template: str | None = None, defaults: dict | None = None, **extra: Any):
    try:
        factory = _FACTORIES[family_id]
    except KeyError:
        raise ChatError(f"unknown chat family {family_id!r} (known: {', '.join(families())})") from None
    return factory(tokenizer, model_dir, template=template, defaults=defaults, **extra)


# one row per family: (id, module, class, model_types, prefixes, stops). A new model that fits a known format adds its model_type to a row; a new format adds one module + one row.
_ROWS = (
    ("inkling2", "inkling2", "Inkling2Family", ("inkling2_loop", "inkling2"), (), ("<|content_model_end_sampling|>",)),
    ("ds41", "ds41", "Ds41Family", ("deepseek_v41",), ("deepseek",), ("<\uff5cend\u2581of\u2581sentence\uff5c>",)),
    ("qwen", "qwen", "QwenFamily", ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text", "ernie4_5", "ernie4_5_moe", "qwen4_exp", "qwen4_moe"), ("qwen", "ernie"), ("<|im_end|>", "<|endoftext|>")),
    ("ernie55", "ernie", "ErnieFamily", ("ernie5_5_moe",), (), ("<|ernie:im_end|>",)),     # exact model_type: wins over the "ernie" prefix of the qwen row
    ("glm", "glm", "GlmFamily", ("glm5_next",), ("glm",), ("<|user|>", "<|observation|>", "<|endoftext|>")),
    ("hy4", "glm", "Hy4Family", ("hy_v4_flash",), (), ("<\uff5chy_end:opensource\uff5c>", "<\uff5chy_end:6124c78e\uff5c>")),
    ("harmony", "harmony", "HarmonyFamily", ("gpt_oss",), (), ("<|return|>", "<|call|>")),
    ("muse", "muse", "MuseFamily", ("muse_glimmer", "muse_glimmer_text", "muse-glimmer"), ("muse_glimmer",), ("<|eot|>", "<|end_of_text|>")),
    ("mistral5", "mistral5", "Mistral5Family", ("mistral_large5", "nemochonk", "nemochonk_text"), (), ("</s>",)),
    ("jinja", "qwen", "JinjaFamily", ("deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek2", "deepseek3"), (), ()),      # older than the ds41 prompt format: their own template
    ("generic", "qwen", "GenericFamily", (), (), ()),
)
for _id, _mod, _cls, _types, _prefixes, _stops in _ROWS:
    register_family(_id, _lazy(_mod, _cls), _types, _prefixes, _stops)
