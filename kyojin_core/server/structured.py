"""Structured output: response_format json_object / json_schema as a token mask, one mechanism for every engine and model.

A JSON grammar is a character-level pushdown automaton (NFA over stacks, so anyOf / enums / numeric literals need no look-ahead).
For a state, `Grammar.allowed(state)` is the set of vocabulary tokens whose text keeps the output a valid JSON prefix; EOS is allowed
only once the value is complete. With a thinking block or tools, the grammar starts after the thinking and a tool call stays open
(ReplyShape). The mask is applied to the logits row before the pick (greedy = argmax of the masked row, sampled =
the request's own law on the masked row), so a constrained request is exact: it emits what the model would, restricted to valid
JSON. The pick carries `.sp` when sampled or accepts greedy drafts via `ConstrainedPick.accepts()`, so constrained slots can still draft.

Schema subset: type (incl. lists), enum, const, properties / required / additionalProperties, items / minItems / maxItems,
anyOf / oneOf / allOf, local $ref (#/$defs, #/definitions). Other keywords (pattern, lengths, ranges, format) are ignored, not rejected.
An object with properties accepts those keys only (OpenAI strict style) unless additionalProperties is true / a schema.
A token holding part of a UTF-8 character (a byte token: emoji, rare CJK) is stepped byte by byte, where the vocabulary has every continuation
byte and the tokenizer names a token's bytes. A step that raises ends its own reply only (ConstrainedPick), never the others of the batch.
Limits: whitespace between JSON tokens is free.
"""
from __future__ import annotations

import codecs
import json
import re
import threading
from bisect import bisect_left
from collections import OrderedDict
from typing import NamedTuple

from kyojin_core.engine.lanes import is_handle_limit, is_oom
from kyojin_core.graph.token_guard import NO_TOKEN, token_argmax
from kyojin_core.chat.base import QUOTES
from kyojin_core.graph.ops import get_ops
from kyojin_core.server.api import CONSTRAINT_ERROR
from kyojin_core.weights.tekken import bytes_to_unicode

WS = " \t\n\r"
DIGITS = "0123456789"
HEX = "0123456789abcdefABCDEF"
ANY = ("any",)
_WS_SET = frozenset(WS)
_DIGITS_SET = frozenset(DIGITS)
_HEX_SET = frozenset(HEX)
_ESC_SET = frozenset('"\\/bfnrtu')
_ESIGN_SET = frozenset("+-0123456789")
_WS_COLON = frozenset(WS + ":")
_BYTE_OF = {c: b for b, c in bytes_to_unicode().items()}   # byte-level BPE (GPT-2 map): character of a token string -> byte
_BYTE_FALLBACK = re.compile(r"<0x([0-9A-Fa-f]{2})>")      # SentencePiece byte fallback token
_JSON_TYPES = frozenset({"object", "array", "string", "integer", "number", "boolean", "null"})
_MAX_ALTERNATIVES = 64                                     # anyOf / oneOf inside allOf multiply: the bound of the product


def _first_ranges(keys: list) -> dict:
    """first character -> (lo, hi) slice in a sorted list of non-empty strings"""
    out, i, n = {}, 0, len(keys)
    while i < n:
        ch = keys[i][0]
        j = i + 1
        while j < n and keys[j][0] == ch:
            j += 1
        out[ch] = (i, j)
        i = j
    return out


class SchemaError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------------- schema -> node
def _resolve(root, ref):
    """the part of `root` a local $ref names"""
    if not isinstance(ref, str) or (ref != "#" and not ref.startswith("#/")):
        raise SchemaError(f"unsupported $ref {ref!r} (local '#/...' only)")
    cur = root
    for part in ([] if ref == "#" else ref[2:].split("/")):
        if not isinstance(cur, dict) or part not in cur:
            raise SchemaError(f"unresolved $ref {ref!r}")
        cur = cur[part]
    return cur


def _alternatives(schema, root, depth=0) -> list:
    """`schema` as a list of alternatives, each the list of plain schemas (no $ref / allOf / anyOf / oneOf) that all hold in it"""
    if depth > 32:
        raise SchemaError("allOf nests too deep (a recursive $ref?)")
    if schema is True:
        return [[]]
    if not isinstance(schema, dict):
        raise SchemaError("schema must be an object" if schema is not False else "allOf holds a schema no value can match")
    rest = {k: v for k, v in schema.items() if k not in ("$ref", "allOf", "anyOf", "oneOf", "$defs", "definitions")}
    out = [[rest] if rest else []]

    def both(more):
        if len(out) * len(more) > _MAX_ALTERNATIVES:
            raise SchemaError(f"allOf expands to more than {_MAX_ALTERNATIVES} alternatives")
        return [a + b for a in out for b in more]
    if "$ref" in schema:
        out = both(_alternatives(_resolve(root, schema["$ref"]), root, depth + 1))
    for key in ("allOf", "anyOf", "oneOf"):
        if key not in schema:
            continue
        subs = schema[key]
        if not isinstance(subs, list) or not subs:
            raise SchemaError(f"{key} must be a non-empty list")
        if key == "allOf":
            for sub in subs:
                out = both(_alternatives(sub, root, depth + 1))
        else:
            out = both([a for sub in subs for a in _alternatives(sub, root, depth + 1)])
    return out


def _dump(v) -> str:
    return json.dumps(v, sort_keys=True)


def _all_of(subs: list):
    """one schema for "all of `subs`" (equal ones once)"""
    uniq = list({_dump(x): x for x in subs}.values())
    return uniq[0] if len(uniq) == 1 else {"allOf": uniq}


def _is_type(v, types) -> bool:
    if isinstance(v, bool):
        return "boolean" in types
    if isinstance(v, int):
        return "integer" in types or "number" in types
    kind = {float: "number", str: "string", list: "array", dict: "object", type(None): "null"}[type(v)]
    return kind in types or (kind == "number" and "integer" in types and v.is_integer())


def _intersect(parts: list):
    """the one schema (supported subset) that holds exactly where every schema of `parts` does; None when no value can"""
    types = values = None
    for p in parts:
        if (t := p.get("type")) is not None:
            t = set(t) if isinstance(t, list) else {t}
            if not t <= _JSON_TYPES:
                raise SchemaError(f"unsupported type {p['type']!r}")
            if types is not None:                                    # an integer is a number
                t = (types & t) | ({"integer"} if ("integer" in types and "number" in t) or ("number" in types and "integer" in t) else set())
            types = t
        if "const" in p or "enum" in p:
            got = [p["const"]] if "const" in p else p["enum"]
            if not isinstance(got, list) or not got:
                raise SchemaError("enum must be a non-empty list")
            keep = {_dump(v) for v in got}
            values = list(got) if values is None else [v for v in values if _dump(v) in keep]
    closed = [p.get("properties") or {} for p in parts if p.get("additionalProperties") is False]
    needed = [r for p in parts if isinstance(p.get("required"), list) for r in p["required"]]
    if any(r not in x for r in needed for x in closed):              # a required key that another schema forbids: no object
        types = (types or {"object"}) - {"object"}
    if types is not None and not types:
        return None
    if values is not None:
        values = [v for v in values if types is None or _is_type(v, types)]
        return {"enum": values} if values else None
    out = {} if types is None else {"type": sorted(types) if len(types) > 1 else next(iter(types))}

    # objects: a schema that closes its keys (additionalProperties false) also closes them for the others
    props, required = [p.get("properties") or {} for p in parts], []
    if not all(isinstance(x, dict) for x in props):
        raise SchemaError("properties must be an object")
    for p in parts:
        if not isinstance(p.get("required", []), list):
            raise SchemaError("required must be a list")
        required += [r for r in p.get("required", []) if r not in required]
    names, merged = list(dict.fromkeys(k for x in props for k in x)), {}
    for name in names:
        if any(name not in x for x in closed):
            continue
        subs = [x[name] if name in x else p["additionalProperties"] for p, x in zip(parts, props)
                if name in x or isinstance(p.get("additionalProperties"), dict)]
        merged[name] = _all_of(subs)
    if names:
        out["properties"] = merged
    if required:
        out["required"] = required
    extra = [p["additionalProperties"] for p in parts if "additionalProperties" in p]
    if closed or (names and not merged):
        out["additionalProperties"] = False
    elif schemas := [x for x in extra if isinstance(x, dict)]:
        out["additionalProperties"] = _all_of(schemas)
    elif extra:
        out["additionalProperties"] = True
    if items := [p["items"] for p in parts if "items" in p]:
        out["items"] = _all_of(items)
    if low := [int(p["minItems"]) for p in parts if p.get("minItems") is not None]:
        out["minItems"] = max(low)
    if high := [int(p["maxItems"]) for p in parts if p.get("maxItems") is not None]:
        out["maxItems"] = min(high)
    return out


def _conjunction(schema, root):
    """a schema with allOf -> the same constraint without it at the top: one merged schema, or anyOf of one per alternative"""
    got = [m for m in map(_intersect, _alternatives(schema, root)) if m is not None]
    if not got:
        raise SchemaError("no value can match every schema of allOf")
    return got[0] if len(got) == 1 else {"anyOf": got}


def compile_schema(schema, defs=None, _root=None, _seen=0):
    """a JSON schema (dict / bool) -> a hashable node. ('ref', name) nodes resolve through the defs dict of the Grammar."""
    root = schema if _root is None else _root
    if _seen > 64:
        raise SchemaError("schema nesting too deep")
    if schema is True or schema == {}:
        return ANY
    if not isinstance(schema, dict):
        raise SchemaError("schema must be an object")
    n = lambda s: compile_schema(s, defs, root, _seen + 1)          # noqa: E731
    if "allOf" in schema:
        return n(_conjunction(schema, root))
    if "$ref" in schema:
        ref = schema["$ref"]
        target = _resolve(root, ref)
        if defs is not None and ref not in defs:
            defs[ref] = None                                         # placeholder: recursion
            defs[ref] = n(target)
        return ("ref", ref)
    if "const" in schema:
        return ("lit", (json.dumps(schema["const"], ensure_ascii=False, separators=(",", ":")),))
    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            raise SchemaError("enum must be a non-empty list")
        return ("lit", tuple(json.dumps(v, ensure_ascii=False, separators=(",", ":")) for v in schema["enum"]))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            alts = schema[key]
            if not isinstance(alts, list) or not alts:
                raise SchemaError(f"{key} must be a non-empty list")
            base = {k: v for k, v in schema.items() if k not in ("anyOf", "oneOf")}
            def _merge(a):
                if not base or not isinstance(a, dict):
                    return a
                m = {**base, **a}
                if "required" in base and "required" in a and isinstance(base["required"], list) and isinstance(a["required"], list):
                    m["required"] = list(dict.fromkeys([*base["required"], *a["required"]]))
                return m
            return ("anyof", tuple(n(_merge(a)) for a in alts))
    t = schema.get("type")
    if isinstance(t, list):
        return ("anyof", tuple(n({**schema, "type": x}) for x in t))
    if t is None:
        t = "object" if "properties" in schema else "array" if "items" in schema else None
        if t is None:
            return ANY
    if t == "object":
        props = schema.get("properties") or {}
        if not isinstance(props, dict):
            raise SchemaError("properties must be an object")
        req = schema.get("required") or []
        if not isinstance(req, list):
            raise SchemaError("required must be a list")
        addl = schema.get("additionalProperties", None)
        if props:
            addl_node = None                                         # listed keys only (strict style); the mix is not built
            req_set = frozenset(str(r) for r in req if str(r) in props)
        elif addl is False:
            addl_node = None
            req_set = frozenset()
        elif addl is None or addl is True:
            addl_node = ANY
            req_set = frozenset()
        else:
            addl_node = n(addl)
            req_set = frozenset()
        return ("obj", tuple((str(k), n(v)) for k, v in props.items()), req_set, addl_node)
    if t == "array":
        lo = int(schema.get("minItems") or 0)
        hi = schema.get("maxItems")
        if hi is not None and int(hi) < lo:
            raise SchemaError("maxItems is under minItems")
        return ("arr", n(schema["items"]) if "items" in schema else ANY, lo, None if hi is None else int(hi))
    if t == "string":
        return ("str",)
    if t == "integer":
        return ("num", True)
    if t == "number":
        return ("num", False)
    if t == "boolean":
        return ("lit", ("true", "false"))
    if t == "null":
        return ("lit", ("null",))
    raise SchemaError(f"unsupported type {t!r}")


# ----------------------------------------------------------------------------------------------------------------- automaton
class Machine:
    """steps a set of stacks (frozenset) one character at a time. Frames are tuples:
    ('V', node) a value is expected | ('S', esc) inside a string (esc 0 plain, -1 after backslash, k>0 hex digits left) |
    ('N', int_only, phase) a number | ('L', options, pos) a literal | ('O', node, st, used, key) an object |
    ('A', node, st, count) an array | ('D',) the root value is done."""

    def __init__(self, root, defs):
        self.root, self.defs = root, defs

    def start(self):
        return frozenset({(("D",), ("V", self.root))})

    # -- node resolution
    def _concrete(self, node, depth=0):
        """node -> the list of concrete (non-ref, non-anyof, non-any) nodes it may stand for"""
        if depth > 64:
            raise SchemaError("recursive schema without structure")
        k = node[0]
        if k == "ref":
            return self._concrete(self.defs[node[1]], depth + 1)
        if k == "anyof":
            out = []
            for a in node[1]:
                out += self._concrete(a, depth + 1)
            return out
        if k == "any":
            return [("obj", (), frozenset(), ANY), ("arr", ANY, 0, None), ("str",), ("num", False), ("lit", ("true", "false", "null"))]
        return [node]

    def _start_value(self, node, ch, base):
        out = []
        for c in self._concrete(node):
            k = c[0]
            if k == "obj" and ch == "{":
                out.append(base + (("O", c, "o", frozenset(), None),))
            elif k == "arr" and ch == "[":
                out.append(base + (("A", c, "o", 0),))
            elif k == "str" and ch == '"':
                out.append(base + (("S", 0),))
            elif k == "num":
                if ch == "-":
                    out.append(base + (("N", c[1], "sign"),))
                elif ch == "0":
                    out.append(base + (("N", c[1], "zero"),))
                elif ch in DIGITS:
                    out.append(base + (("N", c[1], "int"),))
            elif k == "lit":
                opts = tuple(o for o in c[1] if o[0] == ch)
                if opts:
                    done = any(len(o) == 1 for o in opts)
                    longer = tuple(o for o in opts if len(o) > 1)
                    if done:
                        out.append(base)
                    if longer:
                        out.append(base + (("L", longer, 1),))
        return out

    def step_stack(self, stack, ch, depth=0):
        """-> list of new stacks after consuming `ch` from `stack` ([] = invalid). Whitespace between JSON tokens is one char at most
        (a ('W',) marker on the stack): a model with no preference never spins on blanks, and a pretty-printer only loses its indent."""
        if depth > 80 or not stack:
            return []
        if stack[-1][0] == "W":
            if ch in WS:
                return []
            stack = stack[:-1]
        elif ch in WS and stack[-1][0] in ("V", "O", "A"):
            return [r + (("W",),) for r in self._step(stack, ch, depth)]
        return self._step(stack, ch, depth)

    def _step(self, stack, ch, depth):
        f = stack[-1]
        base = stack[:-1]
        k = f[0]
        if k == "D":
            return []
        if k == "V":
            if ch in WS:
                return [stack]
            return self._start_value(f[1], ch, base)
        if k == "S":
            esc = f[1]
            if esc == 0:
                if ch == '"':
                    return [base]
                if ch == "\\":
                    return [base + (("S", -1),)]
                if ord(ch) < 0x20:
                    return []
                return [stack]
            if esc == -1:
                if ch in '"\\/bfnrt':
                    return [base + (("S", 0),)]
                if ch == "u":
                    return [base + (("S", 4),)]
                return []
            if ch in HEX:
                return [base + (("S", esc - 1),)]
            return []
        if k == "N":
            _, ionly, ph = f
            nxt = None
            if ph == "sign":
                nxt = "zero" if ch == "0" else "int" if ch in DIGITS else None
            elif ph in ("zero", "int", "frac", "exp"):
                if ph == "int" and ch in DIGITS:
                    nxt = "int"
                elif ph == "frac" and ch in DIGITS:
                    nxt = "frac"
                elif ph == "exp" and ch in DIGITS:
                    nxt = "exp"
                elif not ionly and ph in ("zero", "int") and ch == ".":
                    nxt = "dot"
                elif not ionly and ph in ("zero", "int", "frac") and ch in "eE":
                    nxt = "e"
                else:
                    return self.step_stack(base, ch, depth + 1)         # the number ended: the parent reads this char
            elif ph == "dot":
                nxt = "frac" if ch in DIGITS else None
            elif ph == "e":
                nxt = "esign" if ch in "+-" else "exp" if ch in DIGITS else None
            elif ph == "esign":
                nxt = "exp" if ch in DIGITS else None
            return [base + (("N", ionly, nxt),)] if nxt else []
        if k == "L":
            _, opts, pos = f
            rem = tuple(o for o in opts if o[pos] == ch)
            if not rem:
                return []
            out = []
            if any(len(o) == pos + 1 for o in rem):
                out.append(base)
            longer = tuple(o for o in rem if len(o) > pos + 1)
            if longer:
                out.append(base + (("L", longer, pos + 1),))
            return out
        if k == "O":
            return self._step_obj(f, base, ch)
        if k == "A":
            return self._step_arr(f, base, ch, depth)
        return []

    def _step_obj(self, f, base, ch):
        _, node, st, used, key = f
        _, props, req, addl = node
        names = dict(props)
        if st in ("o", "k"):
            if ch in WS:
                return [base + (f,)]
            if ch == "}" and st == "o" and req <= used:
                return [base]
            if ch == '"':
                if props:
                    if any(n not in used for n in names):
                        return [base + (("O", node, "K", used, '"'),)]
                    return []
                if addl is None:
                    return []
                return [base + (("O", node, "c", used, None), ("S", 0))]
            return []
        if st == "K":
            part = key + ch
            hits = [n for n in names if n not in used and json.dumps(n, ensure_ascii=False).startswith(part)]
            if not hits:
                return []
            full = [n for n in hits if json.dumps(n, ensure_ascii=False) == part]
            if full:
                return [base + (("O", node, "c", used, full[0]),)]
            return [base + (("O", node, "K", used, part),)]
        if st == "c":
            if ch in WS:
                return [base + (f,)]
            if ch == ":":
                child = names[key] if props else addl
                nu = used | {key} if props and key is not None else used
                return [base + (("O", node, "n", nu, None), ("V", child))]
            return []
        if st == "n":
            if ch in WS:
                return [base + (f,)]
            if ch == ",":
                if (props and all(n in used for n in names)) or (not props and addl is None):
                    return []
                return [base + (("O", node, "k", used, None),)]
            if ch == "}" and req <= used:
                return [base]
            return []
        return []

    def _step_arr(self, f, base, ch, depth):
        _, node, st, cnt = f
        _, item, lo, hi = node
        cap = lambda c: min(c, hi if hi is not None else lo)       # noqa: E731  (counts past the bounds are equal states)
        if st in ("o", "v"):
            if ch in WS:
                return [base + (f,)]
            if ch == "]" and st == "o" and lo == 0:
                return [base]
            if hi is not None and cnt >= hi:
                return []
            return self.step_stack(base + (("A", node, "n", cap(cnt + 1)), ("V", item)), ch, depth + 1)
        if st == "n":
            if ch in WS:
                return [base + (f,)]
            if ch == ",":
                return [base + (("A", node, "v", cnt),)] if hi is None or cnt < hi else []
            if ch == "]" and cnt >= lo:
                return [base]
        return []

    def step(self, state, ch):
        out = set()
        for st in state:
            out.update(self.step_stack(st, ch))
        return frozenset(out)

    def accepting(self, state):
        for st in state:
            while st and st[-1][0] == "N" and st[-1][2] in ("zero", "int", "frac", "exp"):
                st = st[:-1]
            if st == (("D",),):
                return True
        return False

    def plain_string(self, state):
        return len(state) == 1 and next(iter(state))[-1] == ("S", 0)

    def _stack_chars(self, stack, depth=0):
        """set of next characters a stack can accept, or None when any printable char is allowed (inside a string)"""
        if depth > 80 or not stack:
            return set()
        if stack[-1][0] == "W":
            sub = self._stack_chars(stack[:-1], depth)
            return None if sub is None else sub - _WS_SET
        f, base = stack[-1], stack[:-1]
        k = f[0]
        if k == "D":
            return set()
        if k == "V":
            out = set(WS)
            for c in self._concrete(f[1]):
                ck = c[0]
                if ck == "obj":
                    out.add("{")
                elif ck == "arr":
                    out.add("[")
                elif ck == "str":
                    out.add('"')
                elif ck == "num":
                    out.update("-0123456789")
                elif ck == "lit":
                    out.update(o[0] for o in c[1] if o)
            return out
        if k == "S":
            esc = f[1]
            return None if esc == 0 else _ESC_SET if esc == -1 else _HEX_SET
        if k == "N":
            _, ionly, ph = f
            if ph in ("sign", "dot", "esign"):
                return _DIGITS_SET
            if ph == "e":
                return _ESIGN_SET
            par = self._stack_chars(base, depth + 1)
            if par is None:
                return None
            out = set(par)
            if ph in ("int", "frac", "exp"):
                out.update(DIGITS)
            if not ionly and ph in ("zero", "int"):
                out.add(".")
            if not ionly and ph in ("zero", "int", "frac"):
                out.update("eE")
            return out
        if k == "L":
            _, opts, pos = f
            return {o[pos] for o in opts if pos < len(o)}
        if k == "O":
            _, node, st, used, key = f
            _, props, req, addl = node
            if st in ("o", "k"):
                out = set(WS)
                if st == "o" and req <= used:
                    out.add("}")
                if (props and any(n not in used for n, _ in props)) or (not props and addl is not None):
                    out.add('"')
                return out
            if st == "K":
                lp, out = len(key), set()
                for n, _ in props:
                    if n not in used:
                        jn = json.dumps(n, ensure_ascii=False)
                        if jn.startswith(key) and lp < len(jn):
                            out.add(jn[lp])
                return out
            if st == "c":
                return _WS_COLON
            if st == "n":
                out = set(WS)
                if (props and any(n not in used for n, _ in props)) or (not props and addl is not None):
                    out.add(",")
                if req <= used:
                    out.add("}")
                return out
            return set()
        if k == "A":
            _, node, st, cnt = f
            _, item, lo, hi = node
            if st in ("o", "v"):
                out = set(WS)
                if st == "o" and lo == 0:
                    out.add("]")
                if hi is None or cnt < hi:
                    cap = min(cnt + 1, hi if hi is not None else lo)
                    sub = self._stack_chars(base + (("A", node, "n", cap), ("V", item)), depth + 1)
                    if sub is None:
                        return None
                    out.update(sub)
                return out
            if st == "n":
                out = set(WS)
                if hi is None or cnt < hi:
                    out.add(",")
                if cnt >= lo:
                    out.add("]")
                return out
            return set()
        return set()

    def next_chars(self, state):
        """union of next valid characters over all NFA stacks, or None if unbounded (string body)"""
        out = set()
        for st in state:
            c = self._stack_chars(st)
            if c is None:
                return None
            out.update(c)
        return out


# ----------------------------------------------------------------------------------------------------------------- vocabulary
def _partial_bytes(tokenizer, tok: int, text: str) -> bytes | None:
    """the bytes of a token whose text is not whole characters (`text` = what it decodes to alone), None where the tokenizer does not name them"""
    name = getattr(tokenizer, "id_to_token", None) or getattr(tokenizer, "convert_ids_to_tokens", None)     # duck: tokenizer of any library
    if name is None:
        return None
    try:
        s = name(tok)
    except Exception:                                                  # noqa: BLE001  (a tokenizer that cannot say: the token stays out)
        return None
    if not isinstance(s, str):
        return None
    if m := _BYTE_FALLBACK.fullmatch(s):
        raw = bytes((int(m[1], 16),))
    elif all(c in _BYTE_OF for c in s):
        raw = bytes(_BYTE_OF[c] for c in s)
    else:
        return None
    if raw.decode("utf-8", "replace") != text:                         # the string is not the token's bytes in this vocabulary
        return None
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw
    return None                                                        # whole characters: a literal U+FFFD


class Vocab:
    """token id -> text, built once per tokenizer: sorted (text, id) + first-char ranges for fast prefix walks and safe string ids.
    raw = {id: bytes} of the byte tokens (parts of a character)"""

    def __init__(self, tokenizer, vocab_size: int, eos_ids):
        self.size = int(vocab_size)
        self.eos = frozenset(int(i) for i in eos_ids)
        special = set(getattr(tokenizer, "all_special_ids", None) or ())      # duck: tokenizer of any library
        texts, raw = {}, {}
        for i in range(self.size):
            if i in self.eos or i in special:
                continue
            try:
                t = tokenizer.decode([i])
            except Exception:                                          # noqa: BLE001  (a hole in the vocabulary)
                continue
            if t and "\ufffd" not in t:
                texts[i] = t
            elif t and (b := _partial_bytes(tokenizer, i, t)) is not None:
                raw[i] = b
        self.text = texts
        # only where every continuation byte is a token of its own: a character once begun can then always be finished
        self.raw = raw if {b[0] for b in raw.values() if len(b) == 1} >= set(range(0x80, 0xC0)) else {}
        self.raw_sorted = sorted((b, i) for i, b in self.raw.items())
        self.sorted = sorted((t, i) for i, t in texts.items())
        self.keys = [t for t, _ in self.sorted]
        self.by_first = _first_ranges(self.keys)
        self.ws_firsts = frozenset(ch for ch in self.by_first if ch.isspace())
        bad = '"\\'
        self.safe = [i for i, t in texts.items() if not any(c in bad or ord(c) < 0x20 for c in t)]
        safe = set(self.safe)
        self.special = [(t, i) for t, i in self.sorted if i not in safe]
        self.special_keys = [t for t, _ in self.special]
        self.special_by_first = _first_ranges(self.special_keys)


class Utf8Tail(NamedTuple):
    """a grammar state inside a character: the automaton state before it and its bytes so far"""
    state: frozenset
    tail: bytes


class Grammar:
    """one schema over one vocabulary: the mask of a state is computed once and kept (LRU)"""

    def __init__(self, machine: Machine, vocab: Vocab, cache_size: int = 512):
        self.m, self.v = machine, vocab
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.lock = threading.Lock()
        self.dev = {}

    def allowed(self, state) -> list:
        """sorted list of token ids allowed from `state` (EOS ids included only when the value is complete)"""
        with self.lock:
            hit = self.cache.get(state)
            if hit is not None:
                self.cache.move_to_end(state)
                return hit
        v = self.v
        out = []
        if type(state) is not Utf8Tail:                              # inside a character only byte tokens can go on
            if self.m.plain_string(state):
                out.extend(v.safe)
                self._walk(v.special, v.special_keys, v.special_by_first, 0, len(v.special), 0, "", state, out)
            else:
                self._walk(v.sorted, v.keys, v.by_first, 0, len(v.sorted), 0, "", state, out)
            if self.m.accepting(state):
                out.extend(v.eos)
        self._walk_bytes(0, len(v.raw_sorted), 0, state, out)
        out = sorted(set(out))
        with self.lock:
            self.cache[state] = out
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return out

    def _walk(self, toks, keys, by_first, lo, hi, depth, prefix, state, out):
        while lo < hi and len(keys[lo]) == depth:                  # tokens that end here (they sort first)
            out.append(toks[lo][1])
            lo += 1
        if lo >= hi:
            return
        chars = self.m.next_chars(state)
        if chars is not None:
            if not chars:
                return
            if depth == 0:
                for ch in chars:
                    rng = by_first.get(ch)
                    if rng is not None:
                        nxt = self.m.step(state, ch)
                        if nxt:
                            self._walk(toks, keys, by_first, rng[0], rng[1], 1, ch, nxt, out)
                return
            if hi - lo > 24:
                for ch in chars:
                    p = prefix + ch
                    a = bisect_left(keys, p, lo, hi)
                    if a < hi and keys[a].startswith(p):
                        oc = ord(ch)
                        b = hi if oc >= 0x10FFFF else bisect_left(keys, prefix + chr(oc + 1), a, hi)
                        nxt = self.m.step(state, ch)
                        if nxt:
                            self._walk(toks, keys, by_first, a, b, depth + 1, p, nxt, out)
                return
        i = lo
        while i < hi:
            ch = keys[i][depth]
            j = i + 1
            while j < hi and keys[j][depth] == ch:
                j += 1
            if chars is None or ch in chars:
                nxt = self.m.step(state, ch)
                if nxt:
                    self._walk(toks, keys, by_first, i, j, depth + 1, prefix + ch, nxt, out)
            i = j

    def _byte(self, state, x: int):
        """state after one byte of a byte token; None when no allowed character starts with the bytes so far"""
        base, tail = (state.state, state.tail) if type(state) is Utf8Tail else (state, b"")
        tail += bytes((x,))
        try:
            ch, used = codecs.utf_8_decode(tail, "strict", False)
        except UnicodeDecodeError:
            return None
        if used:
            return self.m.step(base, ch) or None
        if tail[0] == 0xED and tail[1:2] >= b"\xa0":                  # a surrogate: the decoder refuses it only at the third byte
            return None
        chars = self.m.next_chars(base)                              # None: inside a string, any character
        if chars is not None and not any(c.encode("utf-8", "surrogatepass").startswith(tail) for c in chars):
            return None
        return Utf8Tail(base, tail)

    def _walk_bytes(self, lo, hi, depth, state, out):
        toks = self.v.raw_sorted
        while lo < hi and len(toks[lo][0]) == depth:
            out.append(toks[lo][1])
            lo += 1
        while lo < hi:
            x, j = toks[lo][0][depth], lo + 1
            while j < hi and toks[j][0][depth] == x:
                j += 1
            if (nxt := self._byte(state, x)) is not None:
                self._walk_bytes(lo, j, depth + 1, nxt, out)
            lo = j

    def cached_mask(self, key, width, build):
        """device mask for key=(state, ...) over `width` logits: build(ids) once per key (dead end: EOS only), bounded cache"""
        with self.lock:
            m = self.dev.get(key)
        if m is None:
            m = build([i for i in (self.allowed(key[0]) or sorted(self.v.eos)) if i < width])
            with self.lock:
                if len(self.dev) > 256:
                    self.dev.clear()
                self.dev[key] = m
        return m

    def take(self, box, t: int) -> int:  # advance box["state"] by t (kept if disallowed)
        nxt = self.advance(box["state"], t)
        if nxt is not None:
            box["state"] = nxt
        return t

    def advance(self, state, tok: int):
        """state after token `tok` (text of every char stepped); None when the token is not allowed"""
        t = self.v.text.get(tok)
        if t is None:
            raw = self.v.raw.get(tok)
            if raw is None:
                return state if tok in self.v.eos else None
            for x in raw:
                if (state := self._byte(state, x)) is None:
                    return None
            return state
        if type(state) is Utf8Tail:                                  # whole characters cannot finish one
            return None
        for ch in t:
            state = self.m.step(state, ch)
            if not state:
                return None
        return state

    def accepts(self, state, tok: int):
        """next state when `tok` is strictly allowed in `state` (refuses EOS before the value is complete), else None."""
        if tok in self.v.eos:
            return state if type(state) is not Utf8Tail and self.m.accepting(state) else None
        return self.advance(state, tok)

    def mask(self, state, row):
        """`row` (logits, vocab on the last axis) with every token the state does not allow at -inf"""
        ops, n, dev = _ops_of(row), row.shape[-1], getattr(row, "device", None)

        def build(ids):
            m = ops.falses((n,), row)
            m[ops.asarray(ids)] = True
            return m
        return ops.where(self.cached_mask((state, ops.kind, dev, n), n, build), row, float("-inf"))


def _ops_of(row):
    return get_ops(type(row).__module__.split(".", 1)[0])


# --------------------------------------------------------------------------------------------------------------- per request
def parse_response_format(rf):
    """OpenAI response_format -> None (text) or a (cache key, root schema | None for json_object) pair"""
    if rf is None:
        return None
    if not isinstance(rf, dict):
        raise SchemaError("response_format must be an object")
    t = rf.get("type")
    if t in (None, "text"):
        return None
    if t == "json_object":
        return ("json_object", {"type": "object"})
    if t == "json_schema":
        js = rf.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else rf.get("schema")
        if not isinstance(schema, dict):
            raise SchemaError("response_format.json_schema.schema must be an object")
        return (json.dumps(schema, sort_keys=True), schema)
    raise SchemaError(f"unsupported response_format type {t!r}")


class BlockMarks(Grammar):
    """free text that never completes one of `marks`, nor writes one of `ids` (special tokens, which have no text): tool_choice none with the tools
    kept in the prompt. The state is the tail of the reply that could still grow into a mark. Not a ban / penalty: the request keeps its drafts"""

    def __init__(self, ids, marks, vocab: Vocab):
        super().__init__(self, vocab, cache_size=64)
        self.ids, self.marks = frozenset(ids), tuple(marks)
        self.hit = re.compile("|".join(map(re.escape, self.marks))) if self.marks else None

    def start(self):
        return ""

    def advance(self, state, tok: int):
        if tok in self.ids:
            return None
        if self.hit is None:
            return state
        t = self.v.text.get(tok)
        if t is None:
            return ""
        s = state + t
        if self.hit.search(s):
            return None
        return max((s[-n:] for m in self.marks for n in range(1, min(len(m), len(s) + 1)) if m.startswith(s[-n:])), key=len, default="")

    def accepts(self, state, tok: int):
        if tok < 0 or tok >= self.v.size:
            return None
        return self.advance(state, tok)

    def allowed(self, state) -> list:
        with self.lock:
            hit = self.cache.get(state)
        if hit is None:
            text, find = self.v.text, self.hit.search if self.hit else None
            hit = [i for i in range(self.v.size) if i not in self.ids and not (find and i in text and find(state + text[i]))]
            with self.lock:
                self.cache[state] = hit
        return hit


class ReplyShape(Grammar):
    """A response_format grammar that starts where the answer starts. A thinking block is free text up to `close` (the same quoted-tag rule as the
    reply parser); the answer is then the JSON value or a tool call opened by one of `opens`, free from there on. `open_` is a think tag the model
    may write itself. `block` (tool_choice none) keeps the call openers out of the thinking too. `extra` = {id: text} of the marks' special tokens.

    States: ("think", tail, block state), ("quote", q) after a tag that follows a quote, ("start", opener prefix, blanks, may think), ("json", s), ("free",)"""

    MAX_BLANKS = 2

    def __init__(self, json: Grammar, close: str, open_: str, opens: tuple, thinking: bool, extra: dict, block: "BlockMarks | None" = None):
        super().__init__(self, json.v, cache_size=64)
        self.json, self.close, self.open, self.opens = json, str(close), str(open_), tuple(map(str, opens))
        self.thinking, self.extra, self.block = bool(thinking), dict(extra), block

    def start(self):
        if self.thinking:
            return ("think", "", self.block.start() if self.block else "")
        return ("start", "", 0, bool(self.open))

    def answering(self) -> "ReplyShape":
        """the same shape for a request whose prompt already closed the think block (loop guard resume)"""
        return ReplyShape(self.json, self.close, "", self.opens, False, self.extra, self.block)

    def _text(self, tok: int):
        t = self.v.text.get(tok)
        return self.extra.get(tok) if t is None else t

    def advance(self, state, tok: int):
        kind, t = state[0], self._text(tok)
        if kind == "json":
            nxt = self.json.advance(state[1], tok)
            return None if nxt is None else ("json", nxt)
        if kind == "free":
            return state
        if kind == "think":
            b = state[2]
            if self.block is not None and (b := self.block.advance(b, tok)) is None:
                return None
            return state if t is None else self._think(state[1] + t, b)
        if kind == "quote":
            if t is not None and t.startswith(state[1]):
                return self._think(state[1] + t, self.block.start() if self.block else "")
            return self.advance(("start", "", 0, False), tok)
        if t is None:
            return None
        _, held, blanks, may_think = state
        s = held + t if held else t.lstrip()
        if s:
            if any(s.startswith(m) for m in self.opens):
                return ("free",)
            if may_think and s.startswith(self.open):
                return self._think(s[len(self.open):], self.block.start() if self.block else "")
        elif t and blanks < self.MAX_BLANKS:
            return ("start", "", blanks + 1, may_think)
        if not held and tok in self.v.text:
            nxt = self.json.advance(self.json.m.start(), tok)
            if nxt is not None:
                return ("json", nxt)
        marks = self.opens + ((self.open,) if may_think else ())
        return ("start", s, blanks, may_think) if s and any(m.startswith(s) for m in marks) else None

    def accepts(self, state, tok: int):
        if state[0] == "json":
            nxt = self.json.accepts(state[1], tok)
            return None if nxt is None else ("json", nxt)
        if state[0] == "think" and self.block is not None and self.block.accepts(state[2], tok) is None:
            return None
        return self.advance(state, tok)

    def _think(self, s: str, block):
        """the state after the thinking text `s` (the kept tail + the new token)"""
        at = 0
        while (i := s.find(self.close, at)) >= 0:
            q, rest = s[i - 1] if i else "", s[i + len(self.close):]
            if q not in QUOTES or not q:
                break
            if not rest:
                return ("quote", q)
            if not rest.startswith(q):
                break
            at = i + len(self.close)
        else:
            return ("think", s[-len(self.close):], block)
        rest = rest.lstrip()
        if not rest:
            return ("start", "", 0, False)
        nxt = self.json.m.start()
        for ch in rest:
            nxt = self.json.m.step(nxt, ch)
            if not nxt:
                return ("free",) if any(rest.startswith(m) or m.startswith(rest) for m in self.opens) else None
        return ("json", nxt)

    def allowed(self, state) -> list:
        """the ids of a ("start" | "quote") state; the others mask nothing or delegate (mask)"""
        with self.lock:
            hit = self.cache.get(state)
        if hit is None:
            quote = state[1] if state[0] == "quote" else None
            held = "" if quote else state[1]
            marks = self.opens + ((self.open,) if state[0] == "start" and state[3] else ())

            def near(t):
                s = held + t if held else t.lstrip()
                return not s or bool(quote and t.startswith(quote)) or any(s.startswith(m) or m.startswith(s) for m in marks)
            firsts = set()
            if held:
                lh = len(held)
                for m in marks:
                    if m.startswith(held) and lh < len(m):
                        firsts.add(m[lh])
            else:
                firsts.update(self.v.ws_firsts)
                for m in marks:
                    if m:
                        firsts.add(m[0])
            if quote:
                firsts.add(quote)
            cand = {i for i, t in self.extra.items() if near(t)}
            v = self.v
            for ch in firsts:
                rng = v.by_first.get(ch)
                if rng is not None:
                    for t, i in v.sorted[rng[0]:rng[1]]:
                        if near(t):
                            cand.add(i)
            if not held:
                cand.update(self.json.allowed(self.json.m.start()))
            hit = sorted(i for i in cand if self.advance(state, i) is not None)
            with self.lock:
                self.cache[state] = hit
        return hit

    def mask(self, state, row):
        if state[0] == "json":
            return self.json.mask(state[1], row)
        if state[0] == "think":
            return row if self.block is None else self.block.mask(state[2], row)
        if state[0] == "free":
            return row
        return super().mask(state, row)


class Constraints:
    """the server-side factory: one Vocab per tokenizer, one Grammar per distinct schema"""

    def __init__(self, tokenizer, vocab_size: int, eos_ids):
        self.tokenizer, self.vocab_size, self.eos_ids = tokenizer, vocab_size, tuple(eos_ids)
        self._vocab = None
        self._grammars = OrderedDict()
        self.lock = threading.Lock()

    def vocab(self) -> Vocab:
        with self.lock:
            if self._vocab is None:
                self._vocab = Vocab(self.tokenizer, self.vocab_size, self.eos_ids)
            return self._vocab

    def grammar(self, key: str, schema: dict) -> Grammar:
        with self.lock:
            g = self._grammars.get(key)
            if g is not None:
                self._grammars.move_to_end(key)
                return g
        defs = {}
        try:                                         # whatever a client's schema raises is that request's 400
            root = compile_schema(schema, defs)
            m = Machine(root, defs)
            m._concrete(root)                        # a recursive schema without structure fails here, not mid-stream
            for d in defs.values():
                m._concrete(d)
        except SchemaError:
            raise
        except RecursionError:
            raise SchemaError("schema nesting too deep") from None
        except Exception as exc:                     # noqa: BLE001
            raise SchemaError(f"cannot compile the schema: {type(exc).__name__}: {exc}") from exc
        g = Grammar(m, self.vocab())
        with self.lock:
            self._grammars[key] = g
            while len(self._grammars) > 32:
                self._grammars.popitem(last=False)
        return g

    def blocking(self, ids, marks) -> BlockMarks:
        key, vocab = ("block", tuple(sorted(ids)), tuple(sorted(marks))), self.vocab()
        with self.lock:
            g = self._grammars.get(key)
            if g is None:
                g = self._grammars[key] = BlockMarks(ids, marks, vocab)
                while len(self._grammars) > 32:
                    self._grammars.popitem(last=False)
            self._grammars.move_to_end(key)
        return g

    def shaped(self, json: Grammar, close: str, open_: str, opens: tuple, thinking: bool, extra: dict, block=None) -> ReplyShape:
        key = ("shape", id(json), str(close), str(open_), tuple(map(str, opens)), bool(thinking), id(block))
        with self.lock:
            g = self._grammars.get(key)
            if g is None:
                g = self._grammars[key] = ReplyShape(json, close, open_, opens, thinking, extra, block)
                while len(self._grammars) > 32:
                    self._grammars.popitem(last=False)
            self._grammars.move_to_end(key)
        return g

    def for_request(self, rf):
        try:
            parsed = parse_response_format(rf)
        except RecursionError:
            raise SchemaError("schema nesting too deep") from None
        return None if parsed is None else self.grammar(*parsed)


class ConstrainedPick:
    """the pick of one request under a grammar: pick(row [V] | [1, V]) masks the row by the grammar state, takes argmax (greedy) or the request's own draw, and
    advances the state. It drafts like any request (verify); no `.dev`: the state needs each token on the host.
    A step that raises gives NO_TOKEN and leaves why in sp.fault: Session.push ends this reply alone. Out of device memory goes up (the engine's
    recovery runs the pick again)."""

    def __init__(self, grammar: Grammar, sp, make_pick):
        self.grammar, self.sp, self.box = grammar, sp, {"state": grammar.m.start()}
        self.base = None if sp.greedy else make_pick(sp)

    def _failed(self, exc) -> int:
        if is_oom(exc) or is_handle_limit(exc):
            raise exc
        self.sp.fault = f"{CONSTRAINT_ERROR}: {type(exc).__name__}: {exc}"
        return NO_TOKEN

    def __call__(self, row) -> int:
        try:
            return self._pick(row)
        except Exception as exc:                                        # noqa: BLE001  (one batch step serves every reply)
            return self._failed(exc)

    def _pick(self, row) -> int:
        vec = row.reshape(-1, row.shape[-1])[-1]
        if self.base is None:
            raw = int(token_argmax(vec))
            nxt = self.grammar.accepts(self.box["state"], raw)
            if nxt is not None:
                self.box["state"] = nxt
                return raw
        masked = self.grammar.mask(self.box["state"], vec)
        t = int(token_argmax(masked) if self.base is None else self.base(masked))
        self.grammar.take(self.box, t)
        return t

    def verify(self, logits, d) -> list:
        try:
            return self._verify(logits, d)
        except Exception as exc:                                        # noqa: BLE001
            return [self._failed(exc)] + [-1] * len(d)

    def _verify(self, logits, d) -> list:
        """the target's token after each row of [next] + d (host ints): row j is masked by the state after d[:j], so a round emits what one pick a row
        would. Rows past the first draft the grammar refuses are not read: that draft is rejected. The state follows the emitted tokens"""
        g, states = self.grammar, [self.box["state"]]
        for t in d:
            nxt = g.accepts(states[-1], int(t))
            if nxt is None or int(t) in g.v.eos:                   # nothing follows the end of the value
                break
            states.append(nxt)
        d, k = [int(t) for t in d], len(states) - 1
        if self.base is None:
            raw = [int(t) for t in token_argmax(logits[:len(states)]).tolist()]
            out = []
            for j, st in enumerate(states):
                tok = raw[j] if g.accepts(st, raw[j]) is not None else int(token_argmax(g.mask(st, logits[j])))
                out.append(tok)
                if j < k and tok != d[j]:
                    break
            n = len(out) - 1 if len(out) <= k else k
        else:
            rows = _ops_of(logits).stack_rows([g.mask(st, logits[j]) for j, st in enumerate(states)])
            from kyojin_core.spec.sampler import host_row, target_row
            row = target_row(rows, d[:k], self.base)
            out = host_row(rows, d[:k], self.base) if row is None else [int(t) for t in row.tolist()]
            n = next((j for j in range(k) if out[j] != d[j]), k)
            self.base.took(n + 1)
        self.box["state"] = states[n]
        g.take(self.box, out[n])
        return out[:n + 1] + [-1] * (len(d) - n)                   # -1 equals no draft


constrained_pick = ConstrainedPick
