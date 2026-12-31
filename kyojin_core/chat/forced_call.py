"""tool_choice "required" / a named function for the chat families whose render had no forced-call path (qwen, glm): the prompt ends inside
the call the model must write, so a text answer is no longer a possible continuation, as the hy4 / inkling2 / ds41 families already do.

  forced(tools, tool_choice) -> (tools to render: ALWAYS all of them, so the prompt prefix and its cache survive; the forced name or None; forced?)
      "required" with one tool, or {"type": "function", "function": {"name": N}}: that name (the call head names it);
      "required" with several tools: no name (the prompt opens the call, the model picks the tool).
  qwen_start(template, name): the call head of the Qwen templates: XML (<tool_call>\\n<function=N>\\n) when the template writes calls that
      way (Qwen 3.5 / Coder / Qwen4Exp), else the JSON form (<tool_call>\\n{"name": "N", "arguments": ).
  glm_start(name): <tool_call>N (GLM 5.x).
A forced call renders without thinking (the prompt ends in the call itself). The family's parser holds the head as call text
(Splitter.start_tool), so the reply comes back as tool_calls and finish_reason tool_calls."""
from __future__ import annotations

import json

from .base import ChatError

QWEN_OPEN, GLM_OPEN = "<tool_call>", "<tool_call>"


def _name(t):
    return (t.get("function") or t).get("name") if isinstance(t, dict) else None


def forced(tools, tc) -> tuple:
    if not tools or not (tc == "required" or isinstance(tc, dict)):
        return tools, None, False
    names = [_name(t) for t in tools]
    if isinstance(tc, dict):
        name = (tc.get("function") or {}).get("name")
        if name not in names:
            raise ChatError(f"tool_choice names {name!r}, which is not in tools")
        return tools, name, True
    return tools, names[0] if len(names) == 1 else None, True


def qwen_start(template: str, name: str | None) -> str:
    if "<function=" in (template or ""):
        return QWEN_OPEN + "\n" + (f"<function={name}>\n" if name else "")
    return QWEN_OPEN + "\n" + ('{"name": ' + json.dumps(name, ensure_ascii=False) + ', "arguments": ' if name else "")


def glm_start(name: str | None) -> str:
    return GLM_OPEN + (name or "")
