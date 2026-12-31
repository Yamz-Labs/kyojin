# SPDX-License-Identifier: MIT
"""The tool-call format of a pack with no chat family of its own, learned from its chat template.

A template that takes tools also writes past tool calls into the prompt, in the spelling the model was trained to write. learn() has it write two known
calls and reads off what stands around the names, the keys and the values. Three shapes cover the templates seen:
  object  {"name": N, "arguments": {..}} between marks
  json    N, then its arguments as one JSON object
  keyed   N, then key / value pairs: XML-like (raw values) or Python-like (quoted strings)
The result is used only after it reads back a second set of calls the template writes (reads_back); there is no rule per model here."""
from __future__ import annotations

import ast
import json
import os
import re

from .base import ChatError, resolve_tool_name
from .toolargs import coerce

FIRST, SECOND = "zq_first", "zq_second"
PROBE = [(FIRST, {"zqka": "zqva", "zqkb": 41, "zqkc": "zqvc", "zqkd": 43}), (SECOND, {"zqke": "zqve", "zqkf": 47})]
CHECK = [("zq_read", {"zqpath": 'a "b" (c) [d], e=1', "zqnum": 7, "zqflag": True, "zqlist": ["x, y", "z"]}), ("zq_run", {"zqcmd": "ls -l | grep '}'"})]
_THINK_ENDS = ("</think>", "<channel|>")
_TAG = re.compile(r"<[^<>\s][^<>]*>|\[[A-Z][A-Z_]+\]")


def _tools(calls):
    kind = {str: "string", bool: "boolean", int: "integer", list: "array"}
    return [{"type": "function", "function": {"name": n, "description": "d", "parameters": {
        "type": "object", "properties": {k: {"type": kind[type(v)]} for k, v in a.items()}, "required": list(a)}}} for n, a in calls]


def _id(i, name, named):
    return f"functions.{name}:{i}" if named else f"zqcall{i:03d}"


def _whole_tags(s):
    """`s` without a tag cut in two at its end"""
    cut = max(s.rfind("<"), s.rfind("["))
    return s if cut < 0 or any(c in s[cut:] for c in ">]") else s[:cut]


def _common(a, b):
    return os.path.commonprefix([a, b])


def written(render, calls, tools=None, named=False):
    """what the template writes for an assistant turn made of `calls`: from the reply's first character to the end of the turn"""
    tools = tools or _tools(calls)
    user = {"role": "user", "content": "zquser"}
    msg = {"role": "assistant", "content": "", "tool_calls": [
        {"id": _id(i, n, named), "type": "function", "function": {"name": n, "arguments": json.dumps(a)}} for i, (n, a) in enumerate(calls)]}
    done = [{"role": "tool", "tool_call_id": _id(i, n, named), "name": n, "content": "zqresult"} for i, (n, _) in enumerate(calls)]
    plain = render({"messages": [user, {"role": "assistant", "content": "zqplain"}, {"role": "user", "content": "zqnext"}], "tools": tools})
    text = render({"messages": [user, msg] + done, "tools": tools})
    i, j = plain.index("zquser") + 6, plain.index("zqplain")
    head, tail = plain[i:j], plain[j + 7:plain.index("zqnext")]
    text = text[text.rindex("zquser") + 6:]
    text = text[:text.index("zqresult")]
    text = text[len(_whole_tags(_common(head, text))):]
    for t in _THINK_ENDS:
        text = text[text.rfind(t) + len(t):] if t in text else text
    last = calls[-1][0] if calls[-1][0] in text else _id(len(calls) - 1, calls[-1][0], named)
    at = text.index(last)
    for k in range(len(tail), 0, -1):                                      # the end of the turn, as after a plain reply
        if tail[:k].strip() and (k == len(tail) or any(c in tail[:k] for c in ">]\n")) and (e := text.find(tail[:k], at)) >= 0:
            return text[:e]
    return text


def _lit(s, left=False, right=False):
    """regex of a literal of the format: blanks are free, except next to a raw value (left / right), which keeps its own"""
    n = len(s) - len(s.lstrip())
    m = len(s.rstrip()) if s.strip() else n
    edge = lambda ws, exact: f"(?:{re.escape(ws)})?" if ws and exact else "" if exact else r"\s*"      # noqa: E731
    body = r"\s*".join(re.escape(p) for p in s[n:m].split())
    return edge(s[:n], left) + re.sub(r"zqcall\d{3}", r"[\\w.:-]*", body) + (edge(s[m:], right) if s.strip() else "")


class CallFormat:
    """marker: the text a call starts with; parse(held, tools): the text from the marker on -> [(name, args)], [] when it is not a whole call of `tools`"""

    def __init__(self, marker, kind, **parts):
        self.marker, self.kind = marker, kind
        self.__dict__.update(parts)

    def parse(self, held, tools):
        props = {f["name"]: (f.get("parameters") or {}).get("properties") or {} for f in (t.get("function", t) for t in tools or []) if f.get("name")}
        if not props:
            return []
        return self._objects(held, props) if self.kind == "object" else self._calls(held, props)

    def _objects(self, text, props):
        dec, out, i = json.JSONDecoder(), [], text.find("{")
        while i >= 0:
            try:
                o, i = dec.raw_decode(text, i)
            except ValueError:
                return []
            name = resolve_tool_name(o.get(self.name_key), props)
            if name not in props:
                return []
            out.append((name, o.get(self.args_key) or {}))
            i = text.find("{", i)
        return out

    def _name(self, text, props):
        """(tool, end of its name) at the start of `text`"""
        if self.named:                                                     # the template shows the call's id only: functions.NAME:0
            m = re.match(r"[\w.:-]+", text)
            n = resolve_tool_name(re.sub(r":\d+$", "", m.group(0)).removeprefix("functions."), props) if m else None
            return (n, m.end()) if n in props else (None, 0)
        n = max((n for n in props if re.match(re.escape(n) + r"(?![\w.-])", text)), key=len, default=None)
        if n is None and (m := re.match(r"[\w.-]+", text)) and (r := resolve_tool_name(m.group(0), props)) in props:
            return r, m.end()
        return n, len(n or "")

    def _calls(self, text, props):
        out, pos, read = [], 0, self._json_args if self.kind == "json" else self._keyed_args
        opened, between = re.compile(_lit(self.pre)), [re.compile(_lit(s)) for s in self.seps]
        m = opened.match(text)
        while m:
            name, n = self._name(text[m.end():], props)
            got = read(text, m.end() + n, props[name]) if name else None
            if got is None:
                return []                                                  # not one of the tools, or cut off: the text goes out as it is
            args, pos = got
            out.append((name, args))
            m = next((s for b in between if (s := b.match(text, pos)) and self._name(text[s.end():], props)[0]), None) or opened.search(text, pos)
        return out

    def _json_args(self, text, pos, props):
        m = re.compile(_lit(self.mid)).match(text, pos)
        try:
            args, end = json.JSONDecoder().raw_decode(text, m.end()) if m else (None, 0)
        except ValueError:
            return None
        return (args, end) if isinstance(args, dict) else None

    def _keyed_args(self, text, pos, props):
        raw = not self.quote
        mids = [_lit(m, right=raw) for m in self.mids]                     # [before a string, before another value]
        key = r"(?P<key>[\w.$-]+?)(?:(?P<text>" + mids[0] + ")|" + mids[1] + ")"
        m = re.compile(_lit(self.first) + key).match(text, pos)
        if not m:
            e = re.compile(_lit(self.empty)).match(text, pos) if self.empty else None
            return ({}, e.end()) if e else None
        stop = re.compile(f"(?:{_lit(self.next, left=raw)}{key})|(?:{_lit(self.tail, left=raw)})")
        args = {}
        while True:
            k, is_text, start, weak, end = m.group("key"), self.mids[0] != self.mids[1] and m.group("text") is not None, m.end(), None, None
            for s in stop.finditer(text, start):
                v = text[start:s.start()]
                if raw:
                    args[k], end = v if is_text else coerce(v, props.get(k)), s
                    break
                ok, got = self._quoted(v.strip())
                if ok:
                    args[k], end = got, s
                    break
                q = self.quote
                if weak is None and len(v.strip()) >= 2 * len(q) and v.strip().startswith(q) and v.strip().endswith(q):
                    weak = (v.strip()[len(q):-len(q)], s)                  # a string with its own quote unescaped inside
            if end is None:
                if weak is None:
                    return None
                args[k], end = weak
            if end.group("key") is None:
                return args, end.start()
            m = end

    def _quoted(self, v):
        q = self.quote
        if len(q) == 1:
            for load in (json.loads, ast.literal_eval):
                try:
                    got = load(v)
                    json.dumps(got)
                    return True, got
                except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                    pass
            return False, None
        parts = v.split(q)                                                 # strings between marks of their own, bare keys
        if len(parts) % 2 == 0:
            return False, None
        parts = [json.dumps(p, ensure_ascii=False) if i % 2 else re.sub(r"([{,]\s*)([A-Za-z_][\w.-]*)\s*:", r'\1"\2":', p) for i, p in enumerate(parts)]
        try:
            return True, json.loads("".join(parts))
        except ValueError:
            return False, None


def _learn(render, named):
    t = written(render, PROBE, named=named)
    a, b = (_id(0, FIRST, True), _id(1, SECOND, True)) if named else (FIRST, SECOND)
    i, j = t.index(a), t.index(b)
    pre, one, two = t[:i].lstrip(), t[i + len(a):j], t[j + len(b):]
    tag = _TAG.match(pre)
    if tag is None:
        return None                                                        # nothing tells a call from plain text
    dec, args = json.JSONDecoder(), PROBE[0][1]
    for m in re.finditer(r"\{", pre):
        try:
            o = dec.raw_decode(t, t.index(pre) + m.start())[0]
        except ValueError:
            continue
        nk, ak = (next((k for k, v in o.items() if v == want), None) for want in (a, args))
        return CallFormat(tag.group(0), "object", name_key=nk, args_key=ak) if nk and ak else None
    if (m := re.search(r"\{", one)):
        try:
            got, end = dec.raw_decode(one, m.start())
        except ValueError:
            got = None
        if got == args:
            return CallFormat(tag.group(0), "json", pre=pre, mid=one[:m.start()], seps=[one[end:]], named=named)
    at = [one.index(k) for k in args]
    if named or at != sorted(at):
        return None
    cut = lambda s, x, y: s[s.index(x) + len(x):s.index(y)]                # noqa: E731
    mids, nexts = [cut(one, "zqka", "zqva"), cut(one, "zqkb", "41")], [cut(one, "zqva", "zqkb"), cut(one, "41", "zqkc")]
    quote = mids[0][len(mids[1]):] if mids[0].startswith(mids[1]) else ""
    if quote:
        mids[0] = mids[1]
    if nexts[0] != quote + nexts[1]:
        return None
    sep, end = one[one.index("43") + 2:], two[two.index("47") + 2:]
    tail = _whole_tags(_common(sep, end))
    if not tail.strip():
        return None
    empty, seps = "", [sep]
    try:
        e = written(render, [(FIRST, {}), (SECOND, {})])
        x, y = e[e.index(FIRST) + len(FIRST):e.index(SECOND)], e[e.index(SECOND) + len(SECOND):]
        empty = _whole_tags(_common(x, y))
        seps += [x[len(empty):]] if empty else []
    except Exception:                                                      # noqa: BLE001  a template may refuse a call without arguments
        pass
    return CallFormat(tag.group(0), "keyed", pre=pre, first=one[:at[0]], mids=mids, next=nexts[1], quote=quote, tail=tail, empty=empty, seps=seps, named=False)


def learn(render):
    """the CallFormat of the template behind render(body) -> prompt text, or None"""
    for named in (False, True):
        try:
            if (f := _learn(render, named)) is not None:
                return f
        except Exception:                                                  # noqa: BLE001  the template refuses the probe or does not show the calls
            continue
    return None


def reads_back(render, parse):
    """does parse(reply text, tools) -> [(name, args)] return the calls the template wrote? One call, then two unless the template refuses two in a turn"""
    tools = _tools(CHECK)

    def reads(calls, named):
        try:
            text = written(render, calls, tools, named)
        except ChatError:
            return len(calls) > 1
        except Exception:                                                  # noqa: BLE001  the template does not show the calls
            return False
        return parse(text, tools) == calls
    return any(reads(CHECK[:1], named) and reads(CHECK, named) for named in (False, True))
