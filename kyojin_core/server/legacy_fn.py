"""OpenAI's legacy function calling (`functions` / `function_call`, deprecated in favour of `tools` / `tool_choice` but still sent by older
clients and SDKs) on top of the tools path: the request is translated once before the shape checks, every chat family then sees ordinary
`tools`, and the reply is translated back to the legacy shape.

Request:
  functions: [{name, description, parameters}]     -> tools: [{"type": "function", "function": {...}}]
  function_call: "auto" | "none" | {"name": N}     -> tool_choice: "auto" | "none" | {"type": "function", "function": {"name": N}}
  an assistant message's function_call {name, arguments} -> tool_calls: [{"id", "type": "function", "function": {...}}]
  a role "function" message {name, content}       -> role "tool" with the tool_call_id of the earliest unanswered call of that name
Reply (only when the request used `functions`, never for a `tools` request): one call at most, as OpenAI's legacy API returns it.
  message.tool_calls[0].function -> message.function_call; finish_reason "tool_calls" -> "function_call";
  streamed: delta.tool_calls[0] -> delta.function_call ({name, arguments: ""} first, then {arguments: piece}); later calls are dropped.
A request that mixes `functions` with `tools` (or function_call with tool_choice) is refused by name."""
from __future__ import annotations

import json

from kyojin_core.chat import ChatError

_CALL_ID = "call_fn_{}"


def _is_legacy(body: dict) -> bool:
    if "functions" in body or "function_call" in body:
        return True
    msgs = body.get("messages")
    for m in msgs if isinstance(msgs, list) else ():                   # anything else is refused by check_request
        if isinstance(m, dict) and (m.get("role") == "function" or m.get("function_call") is not None):
            return True
    return False


def _tool_choice(fc):
    if fc is None or fc in ("auto", "none"):
        return fc
    if isinstance(fc, dict) and isinstance(fc.get("name"), str):
        return {"type": "function", "function": {"name": fc["name"]}}
    raise ChatError(f"function_call must be \"auto\", \"none\" or {{\"name\": ...}}, got {fc!r}")


def _messages(msgs):
    if not isinstance(msgs, list):
        return msgs
    out, open_calls, n = [], [], 0                               # open_calls: (name, id) of assistant calls not answered yet
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            out.append(m)
            continue
        fc = m.get("function_call")
        if m.get("role") == "assistant" and fc is not None:
            if not isinstance(fc, dict) or not isinstance(fc.get("name"), str):
                raise ChatError(f"messages[{i}].function_call must be an object with a name")
            if m.get("tool_calls"):
                raise ChatError(f"messages[{i}] has both function_call and tool_calls")
            cid = _CALL_ID.format(n)
            n += 1
            args = fc.get("arguments")
            m = {k: v for k, v in m.items() if k != "function_call"}
            m["tool_calls"] = [{"id": cid, "type": "function",
                                "function": {"name": fc["name"], "arguments": args if isinstance(args, str) else "{}" if args is None else _dumps(args)}}]
            open_calls.append((fc["name"], cid))
        elif m.get("role") == "assistant":
            for c in m.get("tool_calls") or ():
                if isinstance(c, dict) and isinstance(c.get("function"), dict):
                    open_calls.append((c["function"].get("name"), c.get("id")))
        elif m.get("role") == "tool":                                   # a tools-form result in the same history answers its call: never reused
            open_calls = [oc for oc in open_calls if oc[1] != m.get("tool_call_id")]
        elif m.get("role") == "function":
            name = m.get("name")
            if not isinstance(name, str):
                raise ChatError(f"messages[{i}] (role function) needs the function's name")
            j = next((k for k, (nm, _) in enumerate(open_calls) if nm == name), None)    # in call order: the first result answers the first call
            if j is None:
                cid = _CALL_ID.format(n)                             # a result with no call before it: an id of its own, the template still renders it
                n += 1
            else:
                cid = open_calls.pop(j)[1]
            m = {**{k: v for k, v in m.items() if k != "role"}, "role": "tool", "tool_call_id": cid}
        out.append(m)
    return out


def _dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False)


def upgrade(body: dict) -> tuple[dict, bool]:
    """(the request in tools form, reply in the legacy shape?). A request with nothing legacy in it comes back as the same object, False."""
    if not isinstance(body, dict) or not _is_legacy(body):
        return body, False
    fns, fc = body.get("functions"), body.get("function_call")
    if fns is not None and body.get("tools") is not None:
        raise ChatError("functions and tools cannot be used together (functions is the legacy form of tools)")
    if fc is not None and body.get("tool_choice") is not None:
        raise ChatError("function_call and tool_choice cannot be used together (function_call is the legacy form of tool_choice)")
    out = {k: v for k, v in body.items() if k not in ("functions", "function_call")}
    if fns is not None:
        if not isinstance(fns, list):
            raise ChatError("functions must be an array of function definitions")
        for i, f in enumerate(fns):
            if not isinstance(f, dict) or not isinstance(f.get("name"), str):
                raise ChatError(f"functions[{i}] must be an object with a name")
        out["tools"] = [{"type": "function", "function": f} for f in fns]
    if fc is not None:
        out["tool_choice"] = _tool_choice(fc)
    out["messages"] = _messages(body.get("messages"))
    return out, fns is not None


def delta(d: dict | None) -> dict | None:
    """A streamed chat delta in the legacy shape: the first call as function_call, later calls dropped (an empty delta)."""
    if not d or "tool_calls" not in d:
        return d
    rest = {k: v for k, v in d.items() if k != "tool_calls"}
    for c in d["tool_calls"]:
        if c.get("index", 0) != 0:
            continue
        fn = c.get("function") or {}
        rest["function_call"] = {k: fn[k] for k in ("name", "arguments") if k in fn}
    return rest


def finish(reason):
    return "function_call" if reason == "tool_calls" else reason


def message(m: dict) -> dict:
    """A whole reply message in the legacy shape: tool_calls[0].function -> function_call."""
    calls = m.get("tool_calls")
    if not calls:
        return m
    out = {k: v for k, v in m.items() if k != "tool_calls"}
    fn = calls[0].get("function") or {}
    out["function_call"] = {"name": fn.get("name"), "arguments": fn.get("arguments", "")}
    return out
