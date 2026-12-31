"""Incremental parser of tool calls written as XML tags, one value per parameter: the arguments leave as JSON fragments while the model writes them.

    <invoke name> <parameter key> value </parameter> ... </invoke> ... </block>

Shared by the families that write calls this way; an XmlFormat names their tags. A parameter typed as text (or untyped and not opening a list /
object) is streamed piece by piece; any other one is typed by chat.toolargs.coerce once its closing tag is in, so it leaves as one fragment."""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Callable

from .base import _json_value, partial_suffix, resolve_tool_name
from .toolargs import coerce, param_schemas, schema_types


@dataclass(frozen=True)
class XmlFormat:
    invoke: re.Pattern          # opening tag of a call, group 1 = the tool name
    param: re.Pattern           # opening tag of a parameter, group 1 = its name
    value_end: str
    invoke_end: str
    block_end: str
    trim_newline: bool = False  # one newline after the opening tag and one before the closing tag are layout, not value
    unescape: Callable[[str], str] = str    # applied to tool and parameter names
    param_head: str = ""        # opening prefix of a parameter tag: enables value-close lookahead
    invoke_head: str = ""       # opening prefix of an invoke tag (for multi-call blocks)
    feed_open: bool = False     # True when the block's opening tag IS the invoke tag (GLM single <tool_call>)
    single: bool = False        # True when invoke_end closes the whole block (prose may follow)
    block_open: str = ""        # opening tag of a block, when it is not the invoke tag: a new block ends a call left open
    untyped: str = "sniff"      # "sniff" (Qwen/Muse) | "json" (GLM/Hy4 untyped values parsed as JSON when valid)


def _may_tag(text: str, head: str, pattern=None):
    """True: text opens with the tag; None: it may still; False: it does not."""
    if pattern is None:
        return True if text.startswith(head) else (None if head.startswith(text) else False)
    if pattern.match(text):
        return True
    if head.startswith(text):
        return None
    return None if text.startswith(head) and len(text) < 2048 and text.count("\n") < 2 else False


class Strings:
    """Scan for literal marks outside JSON strings; resumes incrementally across chunks."""
    def __init__(self):
        self.pos, self.in_str, self.esc = 0, False, False

    def find(self, buf: str, marks: tuple):
        """(index, mark) of the first mark outside a JSON string, or None."""
        i = self.pos
        while i < len(buf):
            c = buf[i]
            if self.in_str:
                if self.esc:
                    self.esc = False
                elif c == "\\":
                    self.esc = True
                elif c == '"':
                    self.in_str = False
            elif c == '"':
                self.in_str = True
            else:
                for m in marks:
                    if buf.startswith(m, i):
                        return i, m
                if any(m.startswith(buf[i:]) for m in marks):
                    break
            i += 1
        self.pos = i
        return None


def tool_schemas(tools: list | None) -> dict:
    """{tool_name: {param_name: schema}} from an OpenAI tools list."""
    out: dict = {}
    for t in tools or []:
        fn = t.get("function", t)
        if isinstance(fn, dict) and fn.get("name"):
            out[fn["name"]] = param_schemas(fn.get("parameters"))
    return out


class XmlCalls:
    """One block of calls. feed(text, out) appends tool events to `out` and returns None while the block is open, else the text after it.
    `schemas` {tool name: parameter schemas}; strict: a call of any other name is not a call. `index` is the index of the next call.
    After the block (or finish): `calls` opened, `raw` the block's text (for the caller to show when `calls` is 0)."""

    def __init__(self, fmt: XmlFormat, schemas: dict, index: int = 0, strict: bool = False):
        self.fmt, self.schemas, self.index, self.strict = fmt, schemas, index, strict
        self.calls, self.raw, self.buf = 0, "", ""
        self.state = "between"                  # between | invoke | value | skip (a call of no known tool) | rejected (no call in this block)
        self.truncated = False
        self.final = False

    def _name(self, s: str) -> str:
        return self.fmt.unescape(s)

    def feed(self, text: str, out: list) -> str | None:
        self.buf += text
        self.raw += text
        while True:
            step = getattr(self, "_" + self.state)(out)
            if step is None:
                return None
            if step is not True:                # the block closed: `step` is what follows it
                self.raw = self.raw[:len(self.raw) - len(step) - len(self.fmt.block_end)]
                self.buf = ""
                return step

    def _next(self, *tags):
        """the earliest of `tags` [(label, compiled pattern | literal)] in the buffer -> (label, start, end, match) or None"""
        best = None
        for label, tag in tags:
            if isinstance(tag, str):
                i = self.buf.find(tag)
                hit = None if i < 0 else (label, i, i + len(tag), None)
            else:
                m = tag.search(self.buf)
                hit = None if m is None else (label, m.start(), m.end(), m)
            if hit and (best is None or hit[1] < best[1]):
                best = hit
        return best

    def _between(self, out):
        hit = self._next(("invoke", self.fmt.invoke), ("end", self.fmt.block_end))
        if hit is None:
            return None
        label, start, end, m = hit
        head, self.buf = self.buf[start:end], self.buf[end:]
        if label == "end":
            return self.buf
        name = resolve_tool_name(self._name(m[1]), self.schemas)
        if self.strict and name not in self.schemas:
            if self.calls:
                self.state, self.skipped = "skip", head
            else:
                self.state = "rejected"
            return True
        self.props = self.schemas.get(name) or {}
        self.nargs, self.state = 0, "invoke"
        self.calls += 1
        out.append(("tool_start", self.index, f"call_{uuid.uuid4().hex[:24]}", name, None))
        return True

    def _rejected(self, out):
        i = self.buf.find(self.fmt.block_end)
        if i < 0:
            return None
        return self.buf[i + len(self.fmt.block_end):]

    def _skip(self, out):
        i = self.buf.find(self.fmt.invoke_end)
        if i < 0:
            return None
        end = i + len(self.fmt.invoke_end)
        out.append(("content", self.skipped + self.buf[:end]))
        self.buf, self.state = self.buf[end:], "between"
        return True

    def _invoke(self, out):
        hit = self._next(("param", self.fmt.param), ("close", self.fmt.invoke_end), ("end", self.fmt.block_end), ("next", self.fmt.invoke))
        if hit is None:
            return None
        label, start, end, m = hit
        if label == "next":
            self.buf = self.buf[start:]
            self._end_call(out)
            return True
        self.buf = self.buf[end:]
        if label == "param":
            self.key = self._name(m[1])
            self.schema = self.props.get(self.key)
            kinds = schema_types(self.schema)
            has_struct = "array" in kinds or "object" in kinds
            if self.schema is None and self.fmt.untyped == "json":
                self.mode = "untyped"
            elif "string" in kinds and "null" not in kinds and not has_struct:
                self.mode = "text"
            elif (not kinds and self.fmt.untyped != "json") or ("string" in kinds and has_struct and "null" not in kinds):
                self.mode = "sniff"             # text unless it opens a list / object
            else:
                self.mode = "typed"
            self.held, self.opened, self.first, self.state = "", False, True, "value"
            return True
        self._end_call(out)
        return self.buf if (label == "end" or self.fmt.single) else True

    def _follows(self, after: str):
        f = self.fmt
        after = after.lstrip()
        p = _may_tag(after, f.param_head, f.param)
        if p:
            return True
        n = _may_tag(after, f.invoke_head, f.invoke)    # the next call opens: its close tag was left out
        o = _may_tag(after, f.block_open) if f.block_open else False
        if n or o:
            return True
        c, b = _may_tag(after, f.invoke_end), _may_tag(after, f.block_end)
        if c or b:                              # a missing call or block tag must not turn the rest of the reply into the value
            return True
        return None if o is None or n is None or p is None or c is None or b is None else False

    def _value(self, out):
        fmt = self.fmt
        if self.first and fmt.trim_newline:
            if not self.buf:
                return None
            if self.buf.startswith("\n"):
                self.buf = self.buf[1:]
        self.first = False
        if fmt.param_head:
            at = 0
            while (i := self.buf.find(fmt.value_end, at)) >= 0:
                verdict = self._follows(self.buf[i + len(fmt.value_end):])
                if verdict is None and self.final:
                    verdict = True
                if verdict is False:
                    at = i + len(fmt.value_end)
                    continue
                cut = i - 1 if fmt.trim_newline and self.buf[:i].endswith("\n") else i
                if verdict is None:
                    self._write(out, self.buf[:cut])
                    self.buf = self.buf[cut:]
                    return None
                self._write(out, self.buf[:cut])
                self.buf = self.buf[i + len(fmt.value_end):]
                self._end_value(out)
                self.state = "invoke"
                return True
        else:
            i = self.buf.find(fmt.value_end)
            if i >= 0:
                value, self.buf = self.buf[:i], self.buf[i + len(fmt.value_end):]
                if fmt.trim_newline and value.endswith("\n"):
                    value = value[:-1]
                self._write(out, value)
                self._end_value(out)
                self.state = "invoke"
                return True
        safe = len(self.buf) - partial_suffix(self.buf, (fmt.value_end,))
        if fmt.trim_newline and self.buf[:safe].endswith("\n"):
            safe -= 1
        value, self.buf = self.buf[:safe], self.buf[safe:]
        self._write(out, value)
        return None

    def _head(self) -> str:
        head = ("{" if not self.nargs else ", ") + json.dumps(self.key, ensure_ascii=False) + ": "
        self.nargs += 1
        return head

    def _write(self, out, text: str) -> None:
        if self.mode == "sniff":
            self.held += text
            lead = self.held.lstrip()[:1]
            if not lead:
                return
            self.mode = "typed" if lead in "[{" else "text"
            if self.mode == "typed":
                return
            text, self.held = self.held, ""
        if self.mode in ("typed", "untyped"):
            self.held += text
            return
        if not text:
            return
        piece = json.dumps(text, ensure_ascii=False)[1:-1]
        if not self.opened:
            piece, self.opened = self._head() + '"' + piece, True
        out.append(("tool_args", self.index, piece))

    def _end_value(self, out) -> None:
        if self.mode == "text":
            out.append(("tool_args", self.index, '"' if self.opened else self._head() + '""'))
        elif self.mode == "untyped":
            out.append(("tool_args", self.index, self._head() + json.dumps(_json_value(self.held.strip()), ensure_ascii=False)))
        else:                                   # typed, or whitespace only
            out.append(("tool_args", self.index, self._head() + json.dumps(coerce(self.held, self.schema), ensure_ascii=False)))

    def _end_call(self, out) -> None:
        out.append(("tool_args", self.index, "}" if self.nargs else "{}"))
        out.append(("tool_end", self.index))
        self.index += 1
        self.state = "between"

    def only_tags_missing(self) -> bool:
        """the arguments are whole, only closing tags are not written"""
        if self.state == "value":
            return self.buf.strip() == self.fmt.value_end
        return self.state == "invoke" and self.nargs > 0 and not self.buf.strip()

    def finish(self, out: list) -> None:
        """the reply ended inside the block: an open call is closed on the text written so far (a half-written typed value is left out), `truncated`"""
        self.final = True
        if self.state == "value":
            self.feed("", out)
        self.truncated = self.state in ("invoke", "value") or not self.calls
        if self.state == "value" and self.mode == "text" and self.opened:
            out.append(("tool_args", self.index, '"'))
        if self.state in ("invoke", "value"):
            self._end_call(out)


class JsonBlock:
    """{"name", "arguments"} inside a tag block: closed only outside a JSON string."""

    def __init__(self, close: str, schemas: dict, index: int = 0):
        self.close, self.schemas, self.index = close, schemas, index
        self.raw, self.buf, self.scan, self.calls, self.truncated = "", "", Strings(), 0, False

    def feed(self, text: str, out: list) -> str | None:
        self.buf += text
        self.raw = self.buf
        hit = self.scan.find(self.buf, (self.close,))
        if hit is None:
            return None
        body, rest = self.buf[:hit[0]], self.buf[hit[0] + len(self.close):]
        self.raw = body
        try:
            obj = json.loads(body.strip())
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                return rest
            name = resolve_tool_name(obj["name"], self.schemas)
            args = obj.get("arguments", obj.get("parameters", {}))
        except (json.JSONDecodeError, KeyError, TypeError):
            return rest
        out.append(("tool_start", self.index, f"call_{uuid.uuid4().hex[:24]}", name, None))
        out.append(("tool_args", self.index, args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))
        out.append(("tool_end", self.index))
        self.index += 1
        self.calls = 1
        return rest

    def finish(self, out: list) -> None:
        pass
