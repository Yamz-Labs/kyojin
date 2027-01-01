# SPDX-License-Identifier: MIT
"""The reasoning settings of a request, read once for every route and family: the thinking switch and the effort level.

Read in this order: chat_template_kwargs, the body fields, `reasoning` ({"enabled", "effort"}), then the server defaults. A default only fills
what the request left open: it never contradicts the request (a request's effort level turns a --no-thinking server's thinking on, a request's
"thinking off" drops the default effort)."""
from __future__ import annotations

from typing import Any

from . import ds41_render
from .base import ChatError
from .family_base import ask

LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")


def request_reasoning(body: dict) -> tuple[bool | None, Any]:
    """(thinking switch, effort) the request itself names, None where it says nothing. Effort "none" is the switch turned off."""
    ctk = body.get("chat_template_kwargs") or {}
    if not isinstance(ctk, dict):
        raise ChatError("chat_template_kwargs must be an object")
    try:
        r_switch, r_effort = ds41_render._reasoning_object(body)
        thinking = ds41_render._switch(ctk)
        if thinking is None:
            thinking = ds41_render._switch(body)
    except ds41_render.ChatFormatError as e:
        raise ChatError(str(e)) from None
    if thinking is None:
        thinking = r_switch
    effort = next((v for v in (ctk.get("reasoning_effort"), body.get("reasoning_effort"), r_effort) if v is not None), None)
    if effort == "none":
        thinking, effort = bool(thinking), None
    return thinking, effort


def reasoning_options(body: dict, defaults: dict | None) -> tuple[bool | None, Any]:
    """(thinking, effort) to render: the request's, else the server defaults'. Thinking off carries no effort."""
    thinking, effort = request_reasoning(body)
    if thinking is None and effort is None:
        d = defaults or {}
        thinking = ds41_render._switch(d)
        effort = d.get("reasoning_effort")
        if effort == "none":
            thinking, effort = False, None
    elif effort is None and thinking:          # asked on without a level: the default one (a named level needs no default switch)
        effort = (defaults or {}).get("reasoning_effort")
        effort = None if effort == "none" else effort
    return thinking, None if thinking is False else effort


def fit_effort(family, level: str) -> str | None:
    """the level nearest to `level` that the family renders (the lower one of two); None: it takes none"""
    def takes(e: str) -> bool:
        try:
            family.render({"messages": [{"role": "user", "content": "a"}], "reasoning_effort": e})
            return True
        except Exception:                                              # noqa: BLE001  (each family refuses in its own way)
            return False
    at = LEVELS.index(level)
    near = sorted(LEVELS, key=lambda e: (abs(LEVELS.index(e) - at), LEVELS.index(e)))
    return ask(family, "effort " + level, lambda: next((e for e in near if takes(e)), None))


def fit_request(family, body: dict) -> dict:
    """the request with an effort level the family does not render replaced by the nearest one it does. A level name (or "none") in capitals or
    with spaces around it is read as the name. Anything else (a number, a family's own word, a typo) is left for the family to judge."""
    ctk = body.get("chat_template_kwargs")
    ctk = ctk if isinstance(ctk, dict) else {}
    r = body.get("reasoning")
    r = r if isinstance(r, dict) else {}
    level = next((v for v in (ctk.get("reasoning_effort"), body.get("reasoning_effort"), r.get("effort")) if v is not None), None)
    name = level.strip().lower() if isinstance(level, str) else None
    if name != "none" and name not in LEVELS:
        return body
    fitted = name if name == "none" else fit_effort(family, name)
    if fitted is None or fitted == level:
        return body
    out = {**body, "reasoning_effort": fitted}
    if "reasoning_effort" in ctk:
        out["chat_template_kwargs"] = {k: v for k, v in ctk.items() if k != "reasoning_effort"}
    return out
