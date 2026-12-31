"""--default-reasoning-effort / --no-thinking: the server's own reasoning defaults, used when a request says nothing about reasoning.

Every chat family already reads a `defaults` dict after the request's own fields (chat_template_kwargs, body fields, `reasoning`):
reasoning_effort (qwen / jinja / harmony / ernie / glm / hy4 / inkling2 / ds41) and thinking on/off (`enable_thinking`: qwen, ernie,
inkling2, hy4; `thinking`: ds41, glm, hy4). from_args() builds that dict from the CLI, the server passes it to registry.get_family, and a
request that sets reasoning_effort / enable_thinking / thinking / reasoning itself still wins (the family's order). Each family checks the
effort against its own vocabulary: check() renders one probe request at startup so a bad value stops the server by name instead of
failing every request.

Without --default-reasoning-effort the server applies DEFAULT_EFFORT ("medium", the V1 default) when the loaded chat template reads
`reasoning_effort` (apply_auto: one probe render with and without it must give different prompts; no model name anywhere). `--default-reasoning-effort
unset` keeps the template's own default; any other value is the explicit default (as before, incl. none). The resolved value and its source
(flag / auto / unset / template-ignores-it) is `chat_defaults` in /health."""
from __future__ import annotations


def add_args(ap) -> None:
    ap.add_argument("--default-reasoning-effort", default=None, metavar="EFFORT",
                    help="reasoning effort when a request sets none (the family's names: low / medium / high / max / none ..., ds41 also 1..100); default: medium when the template reads reasoning_effort; 'unset' = the template's own default")
    ap.add_argument("--no-thinking", action="store_true", help="thinking off unless a request turns it on")


DEFAULT_EFFORT = "medium"
UNSET = ("unset",)


def _effort(v):
    if isinstance(v, str) and v.strip().isdigit():
        return int(v)
    return v


def from_args(a) -> dict | None:
    d: dict = {}
    if a.default_reasoning_effort is not None and str(a.default_reasoning_effort).strip().lower() not in UNSET:
        d["reasoning_effort"] = _effort(a.default_reasoning_effort)
    if a.no_thinking:
        d["enable_thinking"] = False
        d["thinking"] = False
    return d or None


def check(fam, defaults: dict | None) -> str | None:
    """None, or why the family refuses these defaults: probe renders of a silent request and of one that turns thinking on (with --no-thinking
    the effort default is only read then)."""
    if not defaults:
        return None
    from kyojin_core.chat import ChatError
    try:
        for request in ({}, {"thinking": True}):
            fam.render({"messages": [{"role": "user", "content": "Say hello."}], **request})
    except ChatError as e:
        return f"--default-reasoning-effort / --no-thinking: {fam.name} refuses {defaults}: {e}"
    return None


def accepts_effort(fam) -> bool:
    """True when the family's template reads reasoning_effort: a probe request renders another prompt with it than without (a template or family that
    ignores the kwarg, or refuses it, gives False: no default is applied, the prompt stays as it was)"""
    if fam is None:
        return False
    from kyojin_core.chat import ChatError
    msgs = [{"role": "user", "content": "Say hello."}]
    try:
        base = fam.render({"messages": msgs}).prompt
        withe = fam.render({"messages": msgs, "reasoning_effort": DEFAULT_EFFORT}).prompt
    except (ChatError, KeyError, ValueError, TypeError):
        return False
    return base != withe


def apply_auto(a, fam, chat_def, make_family):
    """(family, info). info = {"reasoning_effort": value or None, "source": "flag" | "auto" | "unset" | "template-ignores-it"} for /health and the bench report.
    make_family(defaults) rebuilds the family with the given defaults dict."""
    arg = a.default_reasoning_effort
    if arg is not None:
        if str(arg).strip().lower() in UNSET:
            return fam, {"reasoning_effort": None, "source": "unset"}
        return fam, {"reasoning_effort": (chat_def or {}).get("reasoning_effort"), "source": "flag"}
    if not accepts_effort(fam):
        return fam, {"reasoning_effort": None, "source": "template-ignores-it"}
    d = {**(chat_def or {}), "reasoning_effort": DEFAULT_EFFORT}
    return make_family(d), {"reasoning_effort": DEFAULT_EFFORT, "source": "auto"}
