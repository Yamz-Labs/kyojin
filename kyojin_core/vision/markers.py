# SPDX-License-Identifier: MIT
"""Reserved image markers in user text (V1 parity, @JoaoFay): a literal "<|image_pad|>" typed by a user would encode to the real placeholder id and
the server would expand it as an image. The marker texts come from the pack's config (every *_token_id key naming image / vision / video / boi / eoi)
decoded by the tokenizer; escape() breaks each one with a zero-width space inside the marker, in every string of the messages except the image parts."""
from __future__ import annotations

import json
import os
import re

ZW = "\u200b"
_KEY = re.compile(r"(image|vision|video|boi|eoi).*token_id$|^(boi|eoi)_token_id$", re.I)
IMAGE_PART_TYPES = ("image_url", "image", "input_image")


def marker_token_ids(pack_dir: str, extra=()) -> list:
    """the placeholder / boundary token ids named by the pack's config.json (top level and text_config / vision_config), plus `extra`"""
    base = os.path.dirname(pack_dir) if os.path.isfile(pack_dir) else pack_dir
    ids = {int(i) for i in extra}
    from .base import pack_config
    cfg = pack_config(pack_dir)
    for d in (cfg, cfg.get("text_config") or {}, cfg.get("vision_config") or {}):
        for k, v in d.items():
            if isinstance(v, int) and not isinstance(v, bool) and _KEY.search(k):
                ids.add(v)
    return sorted(ids)


def escape_text(s: str, markers) -> str:
    for m in markers:
        if len(m) > 1 and m in s:
            s = s.replace(m, m[0] + ZW + m[1:])
    return s


def _is_image_part(p) -> bool:
    return isinstance(p, dict) and (p.get("type") in IMAGE_PART_TYPES or "image_url" in p or "image" in p)


def _walk(v, markers):
    if isinstance(v, str):
        return escape_text(v, markers)
    if isinstance(v, list):
        new = [p if _is_image_part(p) else _walk(p, markers) for p in v]
        return v if all(a is b for a, b in zip(new, v)) else new
    if isinstance(v, dict):
        new = {k: _walk(x, markers) for k, x in v.items()}
        return v if all(new[k] is v[k] for k in v) else new
    return v


def escape(messages, markers):
    """messages with every marker text broken (a copy; image parts and messages without a marker are returned as they are)"""
    markers = [m for m in markers if m]
    if not markers or not isinstance(messages, list):
        return messages
    return [m if not isinstance(m, dict) else _walk(m, markers) for m in messages]
