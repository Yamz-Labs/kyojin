"""Tool-call argument values: schema coercion and a light JSON repair, shared by the Qwen and DS4.1 parsers."""
from __future__ import annotations

import ast
import json
import math
from typing import Any


_PY_TYPES = ((bool, "boolean"), (int, "integer"), (float, "number"), (str, "string"), (list, "array"), (dict, "object"))


def _value_type(v: Any) -> str | None:
    if v is None:
        return "null"
    for cls, name in _PY_TYPES:
        if isinstance(v, cls):
            return name
    return None


def param_schemas(params: Any) -> dict:
    """Extract {param_name: schema} from a tool's `parameters` JSON schema, keeping root `$defs`/`definitions` for `$ref` resolution."""
    if not isinstance(params, dict):
        return {}
    props = params.get("properties")
    if not isinstance(props, dict):
        return {}
    defs = {**(params.get("definitions") if isinstance(params.get("definitions"), dict) else {}),
            **(params.get("$defs") if isinstance(params.get("$defs"), dict) else {})}
    if not defs:
        return props
    return {k: ({**v, "$defs": defs} if isinstance(v, dict) and "$defs" not in v and "definitions" not in v else v) for k, v in props.items()}


def schema_types(schema: dict | None, _defs: dict | None = None, _seen: frozenset = frozenset()) -> list[str]:
    if not isinstance(schema, dict):
        return []
    defs = _defs
    if "$defs" in schema or "definitions" in schema:
        d = {**(schema.get("definitions") if isinstance(schema.get("definitions"), dict) else {}),
             **(schema.get("$defs") if isinstance(schema.get("$defs"), dict) else {})}
        defs = {**(defs or {}), **d} if d else defs
    kind = schema.get("type")
    out = [k for k in (kind if isinstance(kind, list) else [kind]) if isinstance(k, str)]
    if out:
        return out
    if defs and isinstance(ref := schema.get("$ref"), str) and ref.startswith("#/") and ref not in _seen:
        parts = ref[2:].split("/")
        if len(parts) == 2 and parts[0] in ("$defs", "definitions") and isinstance(defs.get(parts[1]), dict):
            return schema_types(defs[parts[1]], defs, _seen | {ref})
    for key in ("anyOf", "oneOf", "allOf"):
        for branch in schema.get(key) or ():
            for t in schema_types(branch, defs, _seen):
                if t not in out:
                    out.append(t)
    if not out:
        vals = schema.get("enum") if isinstance(schema.get("enum"), list) else ([schema["const"]] if "const" in schema else ())
        for v in vals:
            t = _value_type(v)
            if t and t not in out:
                out.append(t)
    return out


def coerce(value: str, schema: dict | None) -> Any:
    """Typed value of one parameter written as text; the schema type wins (tools/qwen/serve.py)."""
    kinds = schema_types(schema)
    text = value.strip()
    struct_open = (text[:1] == "[" and "array" in kinds) or (text[:1] == "{" and "object" in kinds)
    if kinds and "string" in kinds and not (text == "null" and "null" in kinds) and not struct_open:
        return value
    if "boolean" in kinds and text.lower() in ("true", "false"):
        return text.lower() == "true"
    if "null" in kinds and text in ("null", "None"):
        return None
    for want, conv in (("integer", int), ("number", float)):
        if want in kinds:
            try:
                got = conv(text)
            except ValueError:
                continue
            if isinstance(got, float) and not math.isfinite(got):
                continue
            return got
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        if text[:1] in ("[", "{") and (not kinds or "array" in kinds or "object" in kinds):      # a model's near-JSON (Python literals, trailing comma, cut-off): repaired, else kept as text
            ok, fixed = repair_json(text)
            if ok and isinstance(fixed, (dict, list)):
                return fixed
        return value
    if isinstance(parsed, float) and not math.isfinite(parsed):
        return value
    if schema is None and not isinstance(parsed, (dict, list)):
        return value
    return parsed


def _close_open(raw: str) -> str:
    """Close the strings, arrays and objects a cut-off JSON text left open."""
    stack, in_str, esc = [], False, False
    for ch in raw:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "[{":
            stack.append("]" if ch == "[" else "}")
        elif ch in "]}" and stack:
            stack.pop()
    out = raw + ('\\' if esc else "") + ('"' if in_str else "")
    out = out.rstrip()
    while out.endswith(","):
        out = out[:-1].rstrip()
    return out + "".join(reversed(stack))


def repair_json(raw: str) -> tuple[bool, Any]:
    """(True, value) when `raw` is JSON, a Python literal (True/None/'single quotes') or cut-off JSON; else (False, None)."""
    text = raw.strip()
    if not text:
        return False, None
    try:
        return True, json.loads(text)
    except ValueError:
        pass
    try:
        value = ast.literal_eval(text)
        json.dumps(value)
        return True, value
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        pass
    if text[0] in "[{":
        try:
            return True, json.loads(_close_open(text))
        except ValueError:
            pass
    return False, None
