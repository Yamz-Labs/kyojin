"""DeepSeek-V4.1 output parsing: thinking, answer and DSML tool calls (pure Python, no engine).

`StreamParser` is fed the decoded text of the reply in chunks cut anywhere (inside a tag too) and returns events:

    ("reasoning", text)                        text of the thinking block
    ("content", text)                          text of the answer
    ("tool_start", index, call_id, name, ns)   a call opened; `name` is the bare name, `ns` its namespace or None
    ("tool_args", index, fragment)             next piece of the call's JSON arguments
    ("tool_end", index)                        the call is closed (its arguments are complete JSON)

The arguments pieces add up, byte for byte, to what the official `decode_dsml_to_arguments` returns:
`{"k": "v", "n": 5}`. With `tools` (the request's tool list) a value is fixed by its parameter schema when the schema
names one type: `string="true"` text for an integer / number / boolean / object / array parameter becomes that JSON
value, a `string="false"` value of a string-only parameter becomes a string. A `string="false"` value that is no JSON is
repaired (Python literals, cut-off arrays and objects) or else kept as a string. A declared `ns::name` tool keeps its
full name (no namespace split). A model reply is never an error here: output the official parser would reject (no
</think>, no EOS, a cut-off tool call, text where a tag belongs) is turned into the closest valid events, and
`parser.truncated` says a tool call was cut short.

The wire format (the official encoding writes it, `ds41_chat.render_message` re-creates it):

    <reasoning></think>answer\\n\\n<｜DSML｜ calls>
    <｜DSML｜ invoke name="f">
    <｜DSML｜ parameter name="p" string="true">text</｜DSML｜ parameter>
    <｜DSML｜ parameter name="n" string="false">5</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

In thinking mode the prompt ends in `<think>`, so the reply starts inside the reasoning block; in chat mode it ends
in `</think>` and the reply starts with the answer.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from .argstream import _may_tag
from .base import partial_suffix, resolve_tool_name
from .events import split_events  # noqa: F401  (re-exported: one implementation)
from .toolargs import coerce, param_schemas, repair_json, schema_types
from kyojin_core.chat.events import ParserBase

DSML = "｜DSML｜"
THINK_CLOSE = "</think>"
EOS = "<｜end▁of▁sentence｜>"
CALLS_OPEN = f"<{DSML} calls>"
CALLS_CLOSE = f"</{DSML} calls>"
INVOKE_OPEN = f"<{DSML} invoke"
INVOKE_CLOSE = f"</{DSML} invoke>"
PARAM_OPEN = f"<{DSML} parameter"
PARAM_CLOSE = f"</{DSML} parameter>"
_INVOKE_RE = re.compile(re.escape(INVOKE_OPEN) + r'\s+name="([^"\n]*)"\s*>')
_PARAM_RE = re.compile(re.escape(PARAM_OPEN) + r'\s+name="([^"\n]*)"\s+string="(true|false)"\s*>')
_MAX_TAG = 2048                        # an opening tag longer than this is not one

Event = tuple


def _trailing_newlines(text: str, limit: int = 2) -> int:
    n = 0
    while n < limit and n < len(text) and text[-1 - n] == "\n":
        n += 1
    return n


class StreamParser(ParserBase):
    """Incremental parser. `feed(chunk)` and `finish()` return lists of events."""

    @property
    def think_mode(self):
        return self.mode

    def __init__(self, thinking: bool = True, parse_tools: bool = True, tools: list | None = None, start=None):
        self.mode = "reasoning" if thinking else "content"      # reasoning | content | calls | invoke | param | end | invoke_name
        self.parse_tools = parse_tools
        self.buf = ""
        self.truncated = False
        self.tool_count = 0
        self._pending: list[Event] = []     # events the prompt already decided (a forced call): handed out by the first _run()
        self._strip_lead = False        # after a calls block: skip whitespace before the next text
        self._args_open = False         # the "{" of the current call's arguments was emitted
        self._param_first = True
        self._param_string = True
        self._param_raw: list[str] = []
        self._param_schema: dict | None = None
        self._param_emit = "json"       # how a held value is closed: json | coerce | string
        self._calls_open: tuple[str, str] | None = None
        self._finished = False
        self._schemas: dict[str, dict] = {}         # tool name -> {param: schema}
        for t in tools or []:
            fn = t.get("function", t) if isinstance(t, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                self._schemas[fn["name"]] = param_schemas(fn.get("parameters"))
        self._props: dict = {}
        if isinstance(start, (tuple, list)) and start:
            if start[0] == "invoke":                                  # the prompt already holds `<|DSML| calls>` + `<|DSML| invoke name="NAME">`: the model only writes the parameters
                self._start_invoke(str(start[1] or ""))
            elif start[0] == "invoke_name":                            # forced call, several tools: the prompt stops after `name="`, the model writes the name
                self.mode = "invoke_name"

    def _start_invoke(self, name: str) -> None:
        """A call the prompt opened: its tool_start goes out before anything the model writes, and the parameter schemas are the named tool's."""
        self._props = self._schemas.get(name, {})
        self._args_open, self._param_first = False, True
        self._pending.append(("tool_start", self.tool_count, f"call_{uuid.uuid4().hex[:24]}", name, None))
        self.mode = "invoke"

    def _invoke_name(self, out: list[Event], final: bool) -> None:
        """The name the model wrote for a forced call with several tools; a name that never closes is malformed, not a call."""
        pos = self.buf.find('">')
        if pos < 0:
            if final:
                self._malformed(out)                                   # a name that never closes: not a call, the text stands
                self._pending = []
            return
        name, self.buf = self.buf[:pos], self.buf[pos + 2:]
        self._start_invoke(name)
        out.extend(self._pending)
        self._pending = []

    # ---- public ----------------------------------------------------------------------------------------

    def feed(self, chunk: str) -> list[Event]:
        if self._finished:
            raise RuntimeError("feed() after finish()")
        self.buf += chunk
        return self._run(final=False)

    def finish(self) -> list[Event]:
        if self._finished:
            return []
        events = self._run(final=True)
        self._finished = True
        return events

    # ---- machine ---------------------------------------------------------------------------------------

    def _run(self, final: bool) -> list[Event]:
        out: list[Event] = []
        if self._pending:                                    # the prompt opened the call: its events come first
            out, self._pending = self._pending, []
        while self.mode != "end":
            before = (self.mode, len(self.buf))
            step = {"reasoning": self._text, "content": self._text, "calls": self._calls,
                    "invoke": self._invoke, "param": self._param, "invoke_name": self._invoke_name}[self.mode]
            step(out, final)
            if (self.mode, len(self.buf)) == before or not (self.buf or final):      # nothing moved, or nothing left to read
                break
        if final:
            self._close(out)
        return out

    def _text(self, out: list[Event], final: bool) -> None:
        reasoning = self.mode == "reasoning"
        kind = "reasoning" if reasoning else "content"
        if self._strip_lead:
            self.buf = self.buf.lstrip()
            if not self.buf:
                return
            self._strip_lead = False
        markers = ((THINK_CLOSE,) if reasoning else ()) + (EOS,) + ((CALLS_OPEN,) if self.parse_tools else ())
        hits = [(self.buf.find(m), m) for m in markers if self.buf.find(m) >= 0]
        if hits:
            pos, marker = min(hits)
            text = self.buf[:pos]
            self.buf = self.buf[pos + len(marker):]
            if marker == CALLS_OPEN:
                n_nl = _trailing_newlines(text)
                nl = text[len(text) - n_nl:] if n_nl else ""
                text = text[:len(text) - n_nl]                           # the "\n\n" the template puts before it
            self._emit(out, kind, text)
            if marker == THINK_CLOSE:
                self.mode = "content"
            elif marker == EOS:
                self.buf = ""
                self.mode = "end"
            else:
                self._calls_open = (kind, nl)
                self.mode = "calls"
            return
        if final:
            self._emit(out, kind, self.buf)
            self.buf = ""
            return
        held = partial_suffix(self.buf, markers)
        if self.parse_tools:
            held += _trailing_newlines(self.buf[:len(self.buf) - held])  # "\n\n" before <｜DSML｜ calls> is not text
        safe = len(self.buf) - held
        self._emit(out, kind, self.buf[:safe])
        self.buf = self.buf[safe:]

    def _structure(self, options: list[tuple[str, re.Pattern | str, str]], final: bool):
        """Next tag in buf after whitespace: (kind, match-or-None) / "wait" / None when the text is no tag at all."""
        s = self.buf.lstrip()
        if not s:
            return "wait"
        for kind, pattern, _ in options:
            m = pattern.match(s) if isinstance(pattern, re.Pattern) else (s.startswith(pattern) and pattern)
            if m:
                self.buf = s[(m.end() if isinstance(m, re.Match) else len(m)):]
                return kind, m
        for _, _, literal in options:
            if literal.startswith(s) or (s.startswith(literal) and "\n" not in s and len(s) < _MAX_TAG):
                return "drop" if final else "wait"       # a tag that was cut off by the end of the reply
        return None

    def _calls(self, out: list[Event], final: bool) -> None:
        got = self._structure([("invoke", _INVOKE_RE, INVOKE_OPEN), ("close", CALLS_CLOSE, CALLS_CLOSE)], final)
        if got == "wait":
            if final and self._calls_open is not None:
                ck, cnl = self._calls_open
                self._calls_open = None
                if not cnl:                             # after a newline it is a call block the end of the reply cut off: left out
                    self._emit(out, ck, CALLS_OPEN + self.buf)
                self.buf, self.mode = "", ck
            return
        if got == "drop":
            self._calls_open = None
            self.truncated, self.buf, self.mode = True, "", "end"
            return
        if got is None:
            if self._calls_open is not None:
                ck, cnl = self._calls_open
                self._calls_open = None
                self._emit(out, ck, cnl + CALLS_OPEN)
                self.mode = ck
                return
            self._malformed(out)
            return
        self._calls_open = None
        kind, m = got
        if kind == "close":
            self.mode, self._strip_lead = "content", True
            return
        raw_name = m.group(1)
        namespace, sep, bare = raw_name.partition("::")
        if sep and raw_name not in self._schemas:
            name, ns = resolve_tool_name(bare, self._schemas), namespace
        else:
            name, ns = resolve_tool_name(raw_name, self._schemas), None
        self._props = self._schemas.get(name, self._schemas.get(raw_name, self._schemas.get(bare, {})))
        out.append(("tool_start", self.tool_count, f"call_{uuid.uuid4().hex[:24]}", name, ns))
        self._args_open, self._param_first = False, True
        self.mode = "invoke"

    def _invoke(self, out: list[Event], final: bool) -> None:
        got = self._structure([("param", _PARAM_RE, PARAM_OPEN), ("close", INVOKE_CLOSE, INVOKE_CLOSE), ("next", _INVOKE_RE, INVOKE_OPEN)], final)
        if got == "wait":
            return
        if got == "drop":
            self.buf = ""
            return                                      # _close() ends the call
        if got is None:
            self._end_call(out)
            self._malformed(out)
            return
        kind, m = got
        if kind == "next":                              # the next call opens: its close tag was left out
            self._end_call(out)
            self.buf, self.mode = m.group(0) + self.buf, "calls"
            return
        if kind == "close":
            self._end_call(out)
            self.mode = "calls"
            return
        key = json.dumps(m.group(1), ensure_ascii=False)
        flag_string = m.group(2) == "true"
        schema = self._props.get(m.group(1))
        schema = schema if isinstance(schema, dict) else None
        kinds = schema_types(schema)
        single = kinds[0] if len(kinds) == 1 else None
        if flag_string and single not in (None, "string"):
            self._param_string, self._param_emit = False, "coerce"       # "3" for an integer parameter -> 3
        elif not flag_string and single == "string":
            self._param_string, self._param_emit = False, "string"       # 5 for a string parameter -> "5"
        else:
            self._param_string, self._param_emit = flag_string, "json"
        self._param_schema = schema
        head = ("{" if not self._args_open else ", ") + key + ": "
        self._args_open = True
        out.append(("tool_args", self.tool_count, head + ('"' if self._param_string else "")))
        self._param_raw = []
        self.mode = "param"

    def _param_follows(self, after: str):
        after = after.lstrip()
        p = _may_tag(after, PARAM_OPEN, _PARAM_RE)
        if p:
            return True
        n = _may_tag(after, INVOKE_OPEN, _INVOKE_RE)
        if n:
            return True
        c, b = _may_tag(after, INVOKE_CLOSE), _may_tag(after, CALLS_CLOSE)
        if c or b:
            return True
        return None if n is None or p is None or c is None or b is None else False

    def _param(self, out: list[Event], final: bool) -> None:
        at = 0
        while (pos := self.buf.find(PARAM_CLOSE, at)) >= 0:
            verdict = self._param_follows(self.buf[pos + len(PARAM_CLOSE):])
            if verdict is None and final:
                verdict = True
            if verdict is False:
                at = pos + len(PARAM_CLOSE)
                continue
            if verdict is None:
                self._value(out, self.buf[:pos])
                self.buf = self.buf[pos:]
                return
            value, self.buf = self.buf[:pos], self.buf[pos + len(PARAM_CLOSE):]
            self._value(out, value)
            self._finish_param(out)
            self.mode = "invoke"
            return
        held = 0 if final else partial_suffix(self.buf, (PARAM_CLOSE,))
        safe = len(self.buf) - held
        self._value(out, self.buf[:safe])
        self.buf = self.buf[safe:]

    def _value(self, out: list[Event], text: str) -> None:
        if not text:
            return
        if self._param_string:
            out.append(("tool_args", self.tool_count, json.dumps(text, ensure_ascii=False)[1:-1]))
        else:
            self._param_raw.append(text)               # JSON values are short: held until the closing tag

    def _finish_param(self, out: list[Event]) -> None:
        if self._param_string:
            out.append(("tool_args", self.tool_count, '"'))
            return
        raw = "".join(self._param_raw)
        if self._param_emit == "coerce":
            value = coerce(raw, self._param_schema)
            if isinstance(value, str):                 # the schema type does not fit the text: repair, else keep the text
                ok, fixed_value = repair_json(raw) if raw.strip()[:1] in ("[", "{") else (False, None)
                value = fixed_value if ok else raw
            fixed = json.dumps(value, ensure_ascii=False)
        elif self._param_emit == "string":
            ok, value = repair_json(raw)
            fixed = json.dumps(value if ok and isinstance(value, str) else raw, ensure_ascii=False)
        else:
            try:
                json.loads(raw)
                fixed = raw
            except ValueError:                         # not JSON despite string="false": repair it, else keep it as a string
                ok, value = repair_json(raw)
                fixed = json.dumps(value if ok else raw, ensure_ascii=False)
        out.append(("tool_args", self.tool_count, fixed))

    def _end_call(self, out: list[Event]) -> None:
        out.append(("tool_args", self.tool_count, "}" if self._args_open else "{}"))
        out.append(("tool_end", self.tool_count))
        self.tool_count += 1

    def _malformed(self, out: list[Event]) -> None:
        """Text where a tag belongs: give up on markup, the rest of the reply is plain answer text."""
        self.parse_tools = False
        self.mode = "content"
        self._strip_lead = False

    def _close(self, out: list[Event]) -> None:
        """End of the reply: cut-off markup is closed so every call the client saw ends in valid JSON."""
        if self.mode == "param":
            self.truncated = True
            self._finish_param(out)
            self.mode = "invoke"
        if self.mode == "invoke":
            self.truncated = True
            self._end_call(out)
        self.mode = "end"
        self.buf = ""

    def _emit(self, out: list[Event], kind: str, text: str) -> None:
        if text:
            out.append((kind, text))


def parse_completion(text: str, thinking: bool = True, parse_tools: bool = True,
                     tools: list | None = None) -> dict[str, Any]:
    """The whole reply at once. Adds "truncated" (a tool call was cut short) to split_events()."""
    parser = StreamParser(thinking, parse_tools, tools)
    events = parser.feed(text) + parser.finish()
    message = split_events(events)
    message["truncated"] = parser.truncated
    return message
