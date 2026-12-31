# SPDX-License-Identifier: MIT
"""System messages after the first one, for templates that refuse them: the one merge every route uses."""
from __future__ import annotations

from .base import _text
from .family_base import ask

SYSTEM_ROLES = ("system", "developer")


def system_anywhere(family) -> bool:
    """does the family render a system message after the first turn? (some templates refuse it, clients send them at any point)"""
    def probe() -> bool:
        try:
            return "KYOPROBE" in family.render({"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                                                             {"role": "system", "content": "KYOPROBE"}, {"role": "user", "content": "V"}]}).prompt
        except Exception:                                              # noqa: BLE001  (each family refuses in its own way)
            return False
    return ask(family, "system anywhere", probe)


def _reminder(text: str) -> str:
    return text if text.lstrip().startswith("<system-reminder>") else f"<system-reminder>\n{text}\n</system-reminder>"


def append_text(msg: dict, text: str) -> None:
    c = msg.get("content")
    if isinstance(c, list):
        msg["content"] = [*c, {"type": "text", "text": "\n\n" + text}]
    else:
        msg["content"] = f"{c}\n\n{text}" if c else text


def add_system(out: list, held: list, text: str) -> None:
    """Place one system text after the messages in `out`: it is the system prompt, or part of it, before any turn; later it goes into the turn
    it follows, in <system-reminder> tags; after an assistant turn it is `held` to open the next user turn."""
    if not out:
        out.append({"role": "system", "content": text})
        return
    role = out[-1].get("role")
    if role == "assistant":
        held.append(_reminder(text))
        return
    out[-1] = dict(out[-1])
    append_text(out[-1], text if role in SYSTEM_ROLES else _reminder(text))


def late_system(messages) -> bool:
    """is there a system / developer message after the first one?"""
    return isinstance(messages, list) and any(isinstance(m, dict) and m.get("role") in SYSTEM_ROLES for m in messages[1:])


def fold_system(messages: list) -> list:
    """OpenAI chat messages with one system message at most, at the front; every other system text keeps its place inside a turn."""
    out: list = []
    held: list = []

    def flush():
        if held:
            out.append({"role": "user", "content": "\n\n".join(held)})
            held.clear()

    for i, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        if role in SYSTEM_ROLES:
            if text := _text(m.get("content")):
                add_system(out, held, text)
            continue
        if held and role == "tool":                     # the results of the call the reminder followed: it goes after the last of them
            out.append(dict(m))
            if next((n.get("role") for n in messages[i + 1:] if isinstance(n, dict) and n.get("role") not in SYSTEM_ROLES), None) != "tool":
                append_text(out[-1], "\n\n".join(held))
                held.clear()
            continue
        if held and role == "user":
            text, c = "\n\n".join(held), m.get("content")
            held.clear()
            if isinstance(c, list):
                m = {**m, "content": [{"type": "text", "text": text + ("\n\n" if c else "")}, *c]}
            else:
                m = {**m, "content": f"{text}\n\n{c}" if c else text}
        else:
            flush()
        out.append(m)
    flush()
    return out
