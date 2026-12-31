# SPDX-License-Identifier: MIT
"""Inkling 2 Mini chat family: the model's own chat_template.jinja (rendered as transformers does) and a stream parser for its reply format.

Prompt: blocks `<|message_ROLE|><|content_text|>TEXT<|end_message|>`; the first non-system turn is preceded by `Thinking effort level: X` (X from
reasoning_effort: none 0, minimal .1, low .2, medium .7, high .9 (default), xhigh / max .99, or a number in [0, .99]); tools are one `tool_declare` block. There is NO
generation prompt: the model writes `<|message_model|>` itself.
Reply: `<|message_model|>[NAME]<|content_thinking|>REASONING<|end_message|>` blocks, then `<|message_model|><|content_text|>TEXT<|end_message|>` blocks, or a call
`<|message_model|>NAME<|content_invoke_tool_json|>{"name":N,"args":{..}}<|end_message|>`; the turn ends with `<|content_model_end_sampling|>` (id 200006, the only stop id:
`<|end_message|>` closes every block, never the turn). Parsing follows tokenizer_config.json `response_template`; the shared vectors are
models/inkling2-mini/serving/chat_vectors.json (tools/ink2_serving_vectors.py)."""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from .base import ChatError, Rendered, _compiled, _json_value, jinja_cut_texts, resolve_tool_name   # noqa: F401
from kyojin_core.chat.family_base import FamilyBase
from kyojin_core.chat.events import ParserBase

MODEL, USER, SYSTEM, TOOL = "<|message_model|>", "<|message_user|>", "<|message_system|>", "<|message_tool|>"
TEXT, IMAGE, THINK, ERR = "<|content_text|>", "<|content_image|>", "<|content_thinking|>", "<|content_tool_error|>"
TOOLJ, TOOLT, XML = "<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_xml|>"
END, EOS, PAD, BOS = "<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>", "<|begin_of_text|>"
MARKERS = (MODEL, USER, SYSTEM, TOOL, TEXT, IMAGE, THINK, ERR, TOOLJ, TOOLT, XML, END, EOS, PAD, BOS)
ROLE_MARKERS = (USER, SYSTEM, TOOL)
CONTENT_OPEN = {TEXT: "content", ERR: "content", TOOLT: "content", THINK: "reasoning", TOOLJ: "tool"}
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
_MAXTAIL = 40                                   # longest `<|name|>` lookalike held back while it may still become a marker
CALLJSON = '{"name": "'                         # forced call with SEVERAL tools: the prompt ends inside the JSON body, at the name value


def render(template: str, messages: Any, tools: list | None, effort: Any = None) -> str:
    """The template on an OpenAI-shaped conversation: `developer` = system, JSON-string tool-call arguments parsed to objects, null content = "", list
    content kept as parts (the template writes one block per part). The prompt is the whole conversation: the model starts its own turn."""
    if not isinstance(messages, list) or not messages:
        raise ChatError("messages must be a non-empty array")
    fixed = []
    for m in messages:
        if not isinstance(m, dict):
            raise ChatError("each message must be an object")
        m = dict(m)
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function") if isinstance(c, dict) else None
                if not isinstance(fn, dict):
                    raise ChatError("tool_calls entries need a function object")
                if isinstance(fn.get("arguments"), str):
                    fn = dict(fn, arguments=_json_value(fn["arguments"]))
                calls.append(dict(c, function=fn))
            m["tool_calls"] = calls
        fixed.append(m)
    kw = {} if effort is None else {"reasoning_effort": effort}
    try:
        return _compiled(template).render(messages=fixed, tools=tools or [], add_generation_prompt=False, **kw)
    except ChatError:
        raise
    except Exception as e:                                                  # noqa: BLE001  (jinja undefined / type errors on a malformed request)
        raise ChatError(f"cannot render the conversation: {type(e).__name__}: {e}") from None


MEDIA_TYPES = {"image": ("image", "image_url", "input_image"), "audio": ("input_audio", "audio"), "file": ("file", "input_file")}
MEDIA_KIND = {t: k for k, ts in MEDIA_TYPES.items() for t in ts}


def media_parts(messages: Any, mode: str | None = None, only: tuple | None = None) -> Any:
    """The model reads text only. Image, audio and file content parts (any role, tool results included) are replaced by one short text note each, so an agent client that sends a screenshot
    or an attachment keeps its session; any other part type is left to the template, which refuses it. mode="reject" refuses the part instead: HTTP 400 naming the
    message, the part and its type. `only` limits the kinds that are rewritten (a model that does read images keeps them)."""
    mode = mode if mode is not None else "note"
    out, changed = [], False
    for i, m in enumerate(messages if isinstance(messages, list) else []):
        parts = m.get("content") if isinstance(m, dict) else None
        if not isinstance(parts, list):
            out.append(m)
            continue
        new = []
        for j, p in enumerate(parts):
            kind = MEDIA_KIND.get(p.get("type")) if isinstance(p, dict) else None
            if kind is None or (only is not None and kind not in only):
                new.append(p)
            elif mode != "note":
                raise ChatError(f"message {i}, part {j}: type {p.get('type')!r} is not supported by this model (it reads text only)")
            else:
                new.append({"type": "text", "text": f"[{kind} omitted: this model reads text only]"})
                changed = True
        out.append(dict(m, content=new))
    return out if changed else messages


class Inkling2Family(FamilyBase):
    """Chat family `inkling2`. Thinking: `reasoning_effort` (string or number), `reasoning.effort`, thinking / enable_thinking false = effort none (0). The server default
    effort is the template's own (0.9)."""
    name = "inkling2"
    think_tags = (THINK, END)
    resume_close = END + MODEL + TEXT

    def __init__(self, tokenizer, model_dir: str, template: str | None = None, defaults: dict | None = None):
        p = Path(model_dir) / "chat_template.jinja"
        self.template = template or getattr(tokenizer, "chat_template", None) or (p.read_text() if p.is_file() else None)
        if not isinstance(self.template, str) or not self.template:
            raise ChatError(f"no chat template in {model_dir}")
        self.defaults = dict(defaults or {})
        self.vision = None

    def effort(self, body: dict) -> Any:
        """The template's reasoning_effort for a request (None = the template default 0.9). A request's own words win over the server defaults; a boolean (`reasoning_effort: false`,
        `thinking: false`, `enable_thinking: false`, `reasoning.enabled: false`) is a thinking switch: false = none, true = the default."""
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            raise ChatError("chat_template_kwargs must be an object")
        r = body.get("reasoning")
        if r is not None and not isinstance(r, dict):
            raise ChatError("reasoning must be an object")
        r = r or {}

        def read(src, switches, effort_key):                                  # (thinking switch, effort) one source names
            sw = next((src[k] for k in switches if isinstance(src.get(k), bool)), None)
            eff = src.get(effort_key)
            if isinstance(eff, bool):
                sw, eff = (eff if sw is None else sw), None
            return sw, eff
        sw = eff = None
        for src, switches, key in ((ctk, ("enable_thinking", "thinking"), "reasoning_effort"), (body, ("enable_thinking", "thinking"), "reasoning_effort"),
                                   (r, ("enabled",), "effort"), (self.defaults, ("enable_thinking", "thinking"), "reasoning_effort")):
            sw, eff = read(src, switches, key)
            if sw is not None or eff is not None:
                break
        if sw is False:
            return "none"
        if isinstance(eff, str):
            try:                                                           # "0.5" as a string: the template only knows names, so a numeric string becomes a number
                return float(eff)
            except ValueError:
                return eff.strip()
        return eff

    def render(self, body: dict) -> Rendered:
        tools = body.get("tools")
        tc = body.get("tool_choice")
        parse_tools = tc != "none"
        if not parse_tools:
            tools = None
        images: list = []
        if self.vision is not None and self.vision.available():        # image input: the image parts stay (the template writes one image token each, the server expands it to the tower's rows)
            from .base import split_images
            messages, images = split_images(media_parts(body.get("messages"), only=("audio", "file")))
        else:
            messages = media_parts(body.get("messages"))               # no vision tower: each image, audio or file part becomes a text note
        force, name = False, None
        if tools and (tc == "required" or isinstance(tc, dict)):       # a call is forced: the prompt ends with the call header the model would write
            force = True
            names = [(t.get("function") or t).get("name") for t in tools]
            if isinstance(tc, dict):
                name = (tc.get("function") or {}).get("name")
                if name not in names:
                    raise ChatError(f"tool_choice names {name!r}, which is not in tools")
                tools = [t for t in tools if (t.get("function") or t).get("name") == name]
            elif len(names) == 1:
                name = names[0]
        eff = self.effort(body)
        if force and eff is None:
            eff = "none"                                                   # a forced call needs no thinking
        cont, start = "", None
        last = messages[-1] if isinstance(messages, list) and messages and isinstance(messages[-1], dict) else None
        if last and last.get("role") == "assistant" and not last.get("tool_calls") and (last.get("content") or last.get("reasoning_content")):
            messages, (cont, start) = messages[:-1], self._prefill(last)     # the last assistant turn is the start of the reply: continue it
        elif not tools and _off(eff):
            cont, start = MODEL + TEXT, "text"                         # thinking off: the reply opens as answer text (see _off)
        elif force:
            if name:
                cont, start = MODEL + f"{name}{TOOLJ}", ("call", name)
            else:                                                      # several tools: prefill the call opener AND the name key, so a call is the only continuation; the parser re-attaches the prefix
                cont, start = MODEL + TOOLJ + CALLJSON, ("call_json", CALLJSON)
        prompt = render(self.template, messages, tools, eff) + cont
        cuts = jinja_cut_texts(self.template, messages, tools, prompt, **({} if eff is None else {"reasoning_effort": eff}))
        opts = {"reasoning_effort": eff if eff is not None else 0.9, "start": start, "ignore_eos": body.get("ignore_eos") is True}
        return Rendered(prompt, False, parse_tools, tools, opts, cut_texts=cuts, images=images)

    @staticmethod
    def _prefill(m: dict) -> tuple:
        content, reasoning = _plain(m.get("content")), m.get("reasoning_content") or ""
        if reasoning and content:
            return MODEL + THINK + reasoning + END + MODEL + TEXT + content, "text"
        if reasoning:
            return MODEL + THINK + reasoning, "think"
        return MODEL + TEXT + content, "text"

    def parser(self, r: Rendered):
        o = r.opts or {}
        return Inkling2Parser(r.parse_tools, r.tools, start=o.get("start"), ignore_eos=bool(o.get("ignore_eos")))


def _off(eff) -> bool:
    """thinking switched off (effort none / 0). The template's level 0 only LOWERS the effort: the model card says the model still usually writes a
    short thought (29-345 tokens on short prompts), which came out as reasoning_content with thinking off. Without tools the prompt then ends
    with the answer block opener (`<|message_model|><|content_text|>`, the form the history renders an answer in), so the reply starts as the
    answer; with tools the opener stays free (a call block must be able to start the reply)."""
    if isinstance(eff, str):
        return eff.strip().lower() == "none"
    return isinstance(eff, (int, float)) and not isinstance(eff, bool) and float(eff) <= 0.0


def _plain(content) -> str:
    if isinstance(content, list):
        return "".join(p if isinstance(p, str) else (p.get("text") or "") for p in content)
    return content or ""


def _held(tail: str) -> bool:
    """`tail` (text from the last '<' on) may still grow into a marker."""
    if len(tail) > _MAXTAIL:
        return False
    if any(m.startswith(tail) for m in MARKERS):
        return True
    return tail.startswith("<|") and "|>" not in tail and tail[2:].replace("_", "").isalnum() or tail == "<|"


class Inkling2Parser(ParserBase):
    """Stream parser of the Inkling 2 reply. feed(text) / finish() -> events ("reasoning", t) ("content", t) ("tool_start", i, id, name, None) ("tool_args", i, json) ("tool_end", i).
    The text is what the tokenizer decodes with special tokens kept. Same events whatever the chunking: only a lookalike of a marker at the end of the buffer waits for more text.

    idle --<|message_model|>--> header (the text up to the next marker is the block's name, never content) --<|content_*|>--> block --<|end_message|>--> idle.
    A call block is held and read at its end: JSON {"name", "args"} of a DECLARED tool -> one tool call. Any other call block (broken or cut JSON, an undeclared name, no tools declared,
    tool_choice none) goes out as content, verbatim: NAME<|content_invoke_tool_json|>BODY (the `<|message_model|>` and `<|end_message|>` markers left out), so nothing the model wrote is lost.
    EOS, a role marker of another turn or <|endoftext|> end the reply and whatever follows is dropped; with ignore_eos (benchmarks) EOS is skipped and the reply goes on.
    start: the prompt ended inside a block (continue / forced call): "text" | "think" | ("call", NAME) | "header" (forced call, name not yet written) |
    ("call_json", PREFIX) (forced call with several tools: the prompt already holds PREFIX, the call body is read as PREFIX + written text)."""

    def __init__(self, parse_tools: bool = True, tools: list | None = None, start=None, ignore_eos: bool = False):
        self.parse_tools, self.tools, self.ignore_eos = parse_tools, tools, ignore_eos
        self.declared = {(t.get("function") or t).get("name") for t in tools or [] if isinstance(t, dict)}
        self.buf = ""
        self._st = "idle"                       # idle | header | block | done
        self._kind = None                       # content | reasoning | tool
        self._name = ""
        self._prefix = ""                       # prompt-side text of a forced call with several tools (`call_json`): re-attached before the JSON is read
        self._hold: list[str] = []
        self.n_calls = 0
        self.ended = False                      # the reply closed on EOS / a foreign marker
        if start in ("text", "think"):
            self._st, self._kind = "block", "content" if start == "text" else "reasoning"
        elif start == "header":
            self._st = "header"
        elif isinstance(start, (tuple, list)) and start[0] == "call":
            self._st, self._kind, self._name = "block", "tool", start[1] or ""
        elif isinstance(start, (tuple, list)) and start[0] == "call_json":
            self._st, self._kind, self._prefix = "block", "tool", start[1] or ""

    @property
    def think_mode(self) -> str:
        return (self._kind or "content") if self._st == "block" else "content"

    # ---- block bookkeeping
    def _close(self, out: list, complete: bool) -> None:
        if self._kind == "tool":
            self._call(self._prefix + "".join(self._hold), out)
        self._st, self._kind, self._name, self._hold, self._prefix = "idle", None, "", [], ""

    def _call(self, raw: str, out: list) -> None:
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("not an object")
            name = obj.get("name") if isinstance(obj.get("name"), str) and obj.get("name") else self._name
            name = resolve_tool_name(name, self.declared)
            if not self.parse_tools or name not in self.declared:
                raise ValueError("not a declared tool")
        except ValueError:
            out.append(("content", raw[len(self._prefix):] if self._prefix else f"{self._name}{TOOLJ}{raw}"))
            return
        args = obj.get("args", obj.get("arguments", {}))
        i = self.n_calls
        self.n_calls += 1
        out.append(("tool_start", i, f"call_{uuid.uuid4().hex[:24]}", name, None))
        out.append(("tool_args", i, args if isinstance(args, str) else json.dumps({} if args is None else args, ensure_ascii=False)))
        out.append(("tool_end", i))

    def _emit(self, text: str, out: list) -> None:
        if not text:
            return
        if self._st == "block":
            if self._kind == "tool":
                self._hold.append(text)
            else:
                out.append((self._kind, text))
        elif self._st == "header":
            self._name += text
        elif self._st == "idle" and text.strip():
            out.append(("content", text))                                  # text outside any block (a model that skips the markers)

    def _marker(self, m: str, out: list) -> None:
        if self._st == "done":
            return
        if m == END:
            if self._st == "block":
                self._close(out, True)
            else:
                self._st, self._name = "idle", ""
        elif m in (EOS, PAD) and self.ignore_eos:
            if self._st == "block":
                self._close(out, False)
            self._st, self._name = "idle", ""
        elif m in (EOS, PAD) or m in ROLE_MARKERS:
            if self._st == "block":
                self._close(out, False)
            self._st, self.ended = "done", True
        elif m == MODEL:
            if self._st == "block":
                self._close(out, False)                                    # a new message without <|end_message|>
            self._st, self._name = "header", ""
        elif m in CONTENT_OPEN:
            if self._st == "block":
                self._close(out, False)
            self._st, self._kind, self._hold = "block", CONTENT_OPEN[m], []
        else:                                                              # image / xml / begin_of_text: no meaning in a reply, kept as text inside a block
            self._emit(m, out)

    def feed(self, text: str) -> list:
        out: list = []
        if self._st == "done" or not text:
            return out
        self.buf += text
        while self.buf and self._st != "done":
            i = self.buf.find("<|")
            if i < 0:
                cut = self.buf.rfind("<")
                if cut >= 0 and _held(self.buf[cut:]):
                    self._emit(self.buf[:cut], out)
                    self.buf = self.buf[cut:]
                    break
                self._emit(self.buf, out)
                self.buf = ""
                break
            j = self.buf.find("|>", i + 2)
            if j < 0:
                if _held(self.buf[i:]):                                    # may still become a marker
                    self._emit(self.buf[:i], out)
                    self.buf = self.buf[i:]
                    break
                self._emit(self.buf[:i + 2], out)                          # '<|' that cannot be a marker: text
                self.buf = self.buf[i + 2:]
                continue
            cand = self.buf[i:j + 2]
            if cand in MARKERS:
                self._emit(self.buf[:i], out)
                self._marker(cand, out)
                self.buf = self.buf[j + 2:]
            else:                                                          # '<|' not followed by a marker name: text, rescan after it
                self._emit(self.buf[:i + 2], out)
                self.buf = self.buf[i + 2:]
        return out

    def finish(self) -> list:
        out: list = []
        if self._st != "done" and self.buf:
            self._emit(self.buf, out)
        self.buf = ""
        if self._st == "block":
            self._close(out, False)
        self._st = "done"
        return out
