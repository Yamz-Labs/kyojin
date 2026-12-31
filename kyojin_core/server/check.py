# SPDX-License-Identifier: MIT
"""Shape checks of an OpenAI-style request body that every chat family shares, run before the prompt is rendered: a malformed `tools`, `tool_choice`, `stream_options`
or completions prompt is a 400 that names the field (the chat templates would otherwise fail deep inside Jinja with an unrelated message, or ignore the field and answer 200)."""
from __future__ import annotations

import json
from typing import Any

from ..chat import ChatError

TOOL_CHOICES = ("auto", "none", "required")
ROLES = ("system", "developer", "user", "assistant", "tool")        # every role a chat template can render; anything else is refused by name
EFFORT_NAMES = ("none", "no_think", "off", "minimal", "low", "medium", "high", "xhigh", "max", "auto")   # every family's spelling of a reasoning effort


def _bad_effort(value: Any) -> bool:
    """A reasoning_effort the templates cannot read: not a name, not a number, not a boolean."""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return False
    if not isinstance(value, str):
        return True
    v = value.strip().lower()
    if v in EFFORT_NAMES:
        return False
    try:
        float(v)
        return False
    except ValueError:
        return True


def _tool_name(t: Any) -> str | None:
    fn = t.get("function") if isinstance(t, dict) else None
    if isinstance(fn, dict):
        return fn.get("name") if isinstance(fn.get("name"), str) else None
    return t.get("name") if isinstance(t, dict) and isinstance(t.get("name"), str) else None


def _call_arguments(args: str) -> str:
    """the arguments of a call the client sends back: a cut or malformed one is kept as text inside an object (as /v1/responses does). It stays in the
    client's history, so a 400 here would refuse every later turn of the conversation"""
    if not args.strip():
        return "{}"
    try:
        if isinstance(json.loads(args), dict):
            return args
    except ValueError:
        pass
    return json.dumps({"arguments": args}, ensure_ascii=False)


def check_request(body: dict, chat: bool) -> None:
    """Raise ChatError (-> HTTP 400) naming the first malformed field of `body`; the arguments of past tool calls are repaired in place."""
    so = body.get("stream_options")
    if so is not None and not isinstance(so, dict):
        raise ChatError("stream_options must be an object")
    if not chat:
        p = body.get("prompt")
        if p is None or p == "" or p == []:
            raise ChatError("prompt must be a non-empty string or an array of token ids")
        return
    tools, tc = body.get("tools"), body.get("tool_choice")
    effort = body.get("reasoning_effort")                              # only the top-level field: `reasoning: {effort}` is a client extension whose unknown values fall back to the default (never a 400)
    if _bad_effort(effort):
        raise ChatError(f"reasoning_effort {effort!r} is not a known effort ({', '.join(EFFORT_NAMES)}) or a number")
    if body.get("messages") is not None and not isinstance(body["messages"], list):
        raise ChatError("messages must be a non-empty array")
    for i, m in enumerate(body.get("messages") or []):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role is not None and role not in ROLES:
            raise ChatError(f"messages[{i}].role {role!r} is not a role this server knows ({', '.join(ROLES)})")
        if m.get("tool_calls") is not None and not isinstance(m["tool_calls"], list):
            raise ChatError(f"messages[{i}].tool_calls must be an array")
        for c in m.get("tool_calls") or []:
            fn = c.get("function") if isinstance(c, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, str):
                fn["arguments"] = _call_arguments(args)
    if tools is not None:
        if not isinstance(tools, list):
            raise ChatError("tools must be an array of function tools")
        for i, t in enumerate(tools):
            if _tool_name(t) is None:
                raise ChatError(f"tools[{i}] must be a function tool with a name (type function, function.name)")
        for i, t in enumerate(tools):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            for key in ("parameters",):
                if fn.get(key) is not None and not isinstance(fn[key], dict):
                    raise ChatError(f"tools[{i}].function.{key} must be a JSON schema object")
    if tc is None:
        return
    if isinstance(tc, str):
        if tc not in TOOL_CHOICES:
            raise ChatError(f"tool_choice must be one of {', '.join(TOOL_CHOICES)} or a named function, got {tc!r}")
        if tc == "required" and not tools:
            raise ChatError("tool_choice 'required' needs tools")
    elif isinstance(tc, dict):
        if not isinstance(tc.get("function"), dict) or not isinstance(tc["function"].get("name"), str):
            raise ChatError("tool_choice must name a function: {\"type\": \"function\", \"function\": {\"name\": ...}}")
        if not tools:
            raise ChatError(f"tool_choice names {tc['function']['name']!r} but the request has no tools (tool_choice needs tools)")
        if tc["function"]["name"] not in {_tool_name(t) for t in tools}:
            raise ChatError(f"tool_choice names {tc['function']['name']!r}, which is not in tools")
    else:
        raise ChatError("tool_choice must be a string or an object")
