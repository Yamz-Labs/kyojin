# SPDX-License-Identifier: MIT
"""`kyojin connect`: clean client configuration for OpenAI and Anthropic /v1/messages.

Dry-run is the default: without --write the command only prints the target file
and the exact content it would write. The model name and the context window come
from the running server (GET /v1/models) unless --model / --ctx give them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import servers
from .models import UxError

DEFAULT_MODEL, DEFAULT_CTX = "kyojin", 32768   # written when no server answers and no option is given
CLAUDE_MIN_CTX = 65536


@dataclass(frozen=True)
class Endpoints:
    base_url: str
    openai_url: str
    anthropic_messages_url: str


def endpoints(url: str) -> Endpoints:
    base = url.strip().rstrip("/")
    if base and "://" not in base:
        base = "http://" + base
    if base.endswith("/v1"):
        base = base[:-3].rstrip("/")
    if not base:
        base = servers.DEFAULT_URL
    return Endpoints(base, base + "/v1", base + "/v1/messages")


def served_model(ep: Endpoints, api_key: str, want: str | None = None, timeout: float = 3.0) -> tuple[str, int | None]:
    """(model id, context window) of the running server; the window is None when the server does not say it."""
    url = ep.openai_url + "/models"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            listed = json.loads(resp.read().decode("utf-8"))["data"]
        entry = next((m for m in listed if m["id"] == want), listed[0])
        ctx = entry.get("max_model_len")
        return str(entry["id"]), ctx if isinstance(ctx, int) and ctx > 0 else None
    except urllib.error.HTTPError as exc:
        raise UxError(f"{url} answered HTTP {exc.code}") from exc
    except (OSError, ValueError) as exc:   # refused, timeout, unknown host, not JSON, malformed URL
        if isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
            raise UxError(f"{url} did not answer with a model list") from exc
        raise UxError(f"no server answers at {ep.base_url}") from exc
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise UxError(f"{url} did not answer with a model list") from exc


# Every name Claude Code can ask for (subagents and background work use the aliases): one local model serves them all.
CLAUDE_MODEL_VARS = ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                     "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL")


def claude_config(ep: Endpoints, model: str, api_key: str, ctx: int | None = None) -> dict:
    env = {"ANTHROPIC_BASE_URL": ep.base_url, "ANTHROPIC_AUTH_TOKEN": api_key}
    env.update((name, model) for name in CLAUDE_MODEL_VARS)
    if ctx:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(ctx)
    env.update({"OPENAI_BASE_URL": ep.openai_url, "OPENAI_API_KEY": api_key, "OPENAI_MODEL": model})
    return {"env": env}


def opencode_config(ep: Endpoints, model: str, api_key: str, ctx: int | None = None) -> dict:
    entry: dict = {"name": model}
    if ctx:
        entry["limit"] = {"context": ctx, "output": min(32000, ctx // 4)}
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"kyojin/{model}",
        "provider": {
            "kyojin": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Kyojin (OpenAI compatible)",
                "options": {"baseURL": ep.openai_url, "apiKey": api_key},
                "models": {model: entry},
            },
            "kyojin-anthropic": {
                "npm": "@ai-sdk/anthropic",
                "name": "Kyojin (Anthropic Messages)",
                "options": {"baseURL": ep.openai_url, "apiKey": api_key},
                "models": {model: entry},
            },
        },
    }


def hermes_snippet(ep: Endpoints, model: str, api_key: str, ctx: int) -> str:
    return (
        "custom_providers:\n"
        "  - name: Kyojin\n"
        f"    base_url: {ep.openai_url}\n"
        f"    api_key: {api_key}\n"
        "    models:\n"
        f"      {model}:\n"
        f"        context_length: {ctx}\n"
        f"# Anthropic Messages endpoint: {ep.anthropic_messages_url}\n"
    )


def codex_settings(ep: Endpoints, model: str, api_key: str, ctx: int | None = None) -> tuple[dict, dict]:
    """(top-level keys, [model_providers.kyojin] keys) of Codex's config.toml."""
    top: dict = {"model": model, "model_provider": "kyojin"}
    if ctx:
        top["model_context_window"] = ctx
    provider = {"name": "Kyojin", "base_url": ep.openai_url, "wire_api": "responses"}
    if api_key and api_key != "none":
        provider["experimental_bearer_token"] = api_key
    return top, provider


def _toml_line(key: str, value) -> str:
    return f"{key} = {value if isinstance(value, int) else json.dumps(value, ensure_ascii=False)}\n"


def _toml_set(lines: list[str], values: dict, keep_old: bool) -> list[str]:
    """Set `key = value` lines in one table; a replaced user value stays above as a comment when keep_old."""
    out, left = [], dict(values)
    for line in lines:
        m = re.match(r"\s*([A-Za-z0-9_-]+)\s*=", line)
        if not m or m.group(1) not in left:
            out.append(line)
            continue
        new = _toml_line(m.group(1), left.pop(m.group(1)))
        if keep_old and line.split("#")[0].strip() != new.strip():
            out.append(f"# before kyojin connect: {line.strip()}\n")
        out.append(new)
    return [_toml_line(k, v) for k, v in left.items()] + out


def merge_codex(existing: str, top: dict, provider: dict) -> str:
    """Set our keys line by line, so the user's settings, comments and order stay; the result is parsed and compared before it is used."""
    try:
        before = tomllib.loads(existing)
    except tomllib.TOMLDecodeError as exc:
        raise UxError(f"existing Codex config is not valid TOML: {exc}") from exc
    lines = existing.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    heads = [i for i, line in enumerate(lines) if re.match(r"\s*\[", line)] + [len(lines)]
    ours = next((n for n, i in enumerate(heads[:-1]) if re.match(r"\s*\[\s*model_providers\s*\.\s*[\"']?kyojin[\"']?\s*\]", lines[i])), None)
    if ours is None:
        tail = lines[heads[0]:] + ["\n", "[model_providers.kyojin]\n"] + [_toml_line(k, v) for k, v in provider.items()]
    else:
        a, b = heads[ours], heads[ours + 1]
        tail = lines[heads[0]:a + 1] + _toml_set(lines[a + 1:b], provider, False) + lines[b:]
    text = "".join(_toml_set(lines[:heads[0]], top, before.get("model_provider") != "kyojin") + tail)
    want = {**before, **top}
    providers = before.get("model_providers", {})
    want["model_providers"] = {**providers, "kyojin": {**providers.get("kyojin", {}), **provider}}
    try:
        same = tomllib.loads(text) == want
    except tomllib.TOMLDecodeError:
        same = False
    if not same:                           # a layout this line editor does not read (inline or dotted tables): never risk the file
        raise UxError("cannot merge into this Codex config safely. Run the command without --write on an empty --config path "
                      "and copy the keys by hand")
    return text


def render_content(target: str, ep: Endpoints, model: str, api_key: str, ctx: int | None) -> str:
    if target == "claude":
        return json.dumps(claude_config(ep, model, api_key, ctx), indent=2) + "\n"
    if target == "opencode":
        return json.dumps(opencode_config(ep, model, api_key, ctx), indent=2) + "\n"
    if target == "codex":
        return merge_codex("", *codex_settings(ep, model, api_key, ctx))
    return hermes_snippet(ep, model, api_key, ctx or DEFAULT_CTX)


def default_path(target: str) -> Path:
    """The file the client reads, at the place its own environment variable names when set."""
    home, env = Path.home(), os.environ.get
    if target == "claude":
        return Path(env("CLAUDE_CONFIG_DIR") or home / ".claude").expanduser() / "settings.json"
    if target == "opencode":
        return Path(env("XDG_CONFIG_HOME") or home / ".config").expanduser() / "opencode" / "opencode.json"
    if target == "codex":
        return Path(env("CODEX_HOME") or home / ".codex").expanduser() / "config.toml"
    return Path(env("HERMES_HOME") or home / ".hermes").expanduser() / "config.yaml"


def _load_json_object(existing: str, label: str, verb: str) -> dict:
    if not existing.strip():
        return {}
    try:
        data = json.loads(existing)
    except ValueError as exc:
        raise UxError(f"existing {label} {verb} not valid JSON: {exc}. Nothing was written: run without --write and copy the block by hand") from exc
    if not isinstance(data, dict):
        raise UxError(f"existing {label} must be a JSON object")
    return data


def merge_claude(existing: str, cfg: dict) -> str:
    data = _load_json_object(existing, "Claude settings", "are")
    env = data.get("env") if isinstance(data.get("env"), dict) else {}
    env.update(cfg["env"])
    data["env"] = env
    return json.dumps(data, indent=2) + "\n"


def merge_opencode(existing: str, cfg: dict) -> str:
    data = _load_json_object(existing, "OpenCode config", "is")
    providers = data.get("provider") if isinstance(data.get("provider"), dict) else {}
    providers["kyojin"] = cfg["provider"]["kyojin"]
    providers["kyojin-anthropic"] = cfg["provider"]["kyojin-anthropic"]
    data.setdefault("$schema", cfg["$schema"])
    if str(data.get("model") or "kyojin/").startswith("kyojin/"):   # a default model the user chose elsewhere stays
        data["model"] = cfg["model"]
    data["provider"] = providers
    return json.dumps(data, indent=2) + "\n"


def _find_hermes_kyojin_span(lines: list[str]) -> tuple[int, int, int] | None:
    """Locate an existing Kyojin entry inside `custom_providers:` regardless of key order -> (start, end, dash_indent) or None."""
    idx = next((i for i, line in enumerate(lines) if line.startswith("custom_providers:")), None)
    if idx is None:
        return None
    n = len(lines)
    block_end = n
    for j in range(idx + 1, n):
        stripped = lines[j].strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not lines[j].startswith(" ") and not re.match(r"^-\s", lines[j]):
            block_end = j
            break
    i = idx + 1
    while i < block_end:
        m = re.match(r"^(\s*)-\s", lines[i])
        if not m:
            i += 1
            continue
        dash = len(m.group(1))
        b = next((k for k in range(i + 1, block_end) if lines[k].strip() and not lines[k].lstrip().startswith("#")
                  and len(lines[k]) - len(lines[k].lstrip()) <= dash), block_end)
        if any(re.match(r"^\s*(?:-\s*)?name:\s*['\"]?Kyojin['\"]?(?:\s*(?:#.*)?)?$", line) for line in lines[i:b]):
            return i, b, dash
        i = b
    return None


def _refresh_hermes(existing: str, snippet: str, span: tuple[int, int, int]) -> str:
    """Point an existing Kyojin entry at the current address, model and window; its other lines stay."""
    url, model, ctx = re.search(r"base_url: (.*)\n[\s\S]*models:\n\s+(.*):\n\s+context_length: (\d+)", snippet).groups()
    lines = existing.splitlines(keepends=True)
    a, b, dash = span
    item = [re.sub(r"^(\s*(?:-\s*)?base_url:\s*)[^\s#]+", lambda m: m.group(1) + url, line) for line in lines[a:b]]
    known = next((i for i, line in enumerate(item) if line.strip().split("#")[0].strip() in (f"{model}:", f'"{model}":', f"'{model}':")), None)
    if known is not None and known + 1 < len(item) and re.match(r"\s*context_length:", item[known + 1]):
        item[known + 1] = re.sub(r"(context_length:\s*)\d+", lambda m: m.group(1) + ctx, item[known + 1])
    elif known is None:
        at = next((i for i, line in enumerate(item) if re.match(r"\s*(?:-\s*)?models:\s*$", line)), None)
        pad = " " * (dash + 2)
        new = [f"{pad}  {model}:\n", f"{pad}    context_length: {ctx}\n"]
        item[at + 1 if at is not None else len(item):at + 1 if at is not None else len(item)] = new if at is not None else [f"{pad}models:\n", *new]
    return "".join(lines[:a] + item + lines[b:])


def _parse_hermes_yaml(text: str, label: str) -> dict | None:
    try:
        import yaml
    except ImportError:
        return None
    if not text.strip():
        return {}
    try:
        parsed = yaml.safe_load(text)
    except Exception as exc:
        raise UxError(f"{label} is not valid YAML: {exc}") from exc
    if not isinstance(parsed, dict):
        raise UxError(f"{label} must be a YAML mapping")
    return parsed


def _other_hermes_providers(data: dict) -> list:
    raw = data.get("custom_providers")
    if not isinstance(raw, list):
        return []
    return [p for p in raw if not (isinstance(p, dict) and p.get("name") == "Kyojin")]


def _validate_hermes_yaml(text: str, before: dict | None = None) -> str:
    after = _parse_hermes_yaml(text, "merged Hermes config")
    if after is None:
        return text
    providers = after.get("custom_providers")
    has_kyojin = isinstance(providers, list) and any(isinstance(p, dict) and p.get("name") == "Kyojin" for p in providers)
    if not has_kyojin:
        raise UxError("cannot merge into this Hermes config safely. Run without --write and add the Kyojin provider by hand")
    if before is not None:
        other_keys_ok = all(k in after and after[k] == v for k, v in before.items() if k != "custom_providers")
        if not other_keys_ok or _other_hermes_providers(after) != _other_hermes_providers(before):
            raise UxError("cannot merge into this Hermes config safely. Run without --write and add the Kyojin provider by hand")
    return text


def merge_hermes(existing: str, snippet: str) -> str:
    """Idempotently merge the Kyojin provider while preserving unrelated YAML."""
    before = _parse_hermes_yaml(existing, "existing Hermes config") if existing.strip() else {}
    start, end = "# >>> kyojin", "# <<< kyojin"
    if start in existing and end in existing:
        a = existing.index(start)
        b = existing.index(end, a) + len(end)
        tail = existing[b:].lstrip("\n")
        body = existing[:a] + snippet.rstrip("\n") + ("\n" + tail if tail else "\n")
        return _validate_hermes_yaml(body, before)
    if not existing.strip():
        return _validate_hermes_yaml(snippet, before)
    has_block_key = bool(re.search(r"^custom_providers:\s*(?:\[\])?\s*(?:#.*)?$", existing, re.M))
    if not has_block_key:
        if before is not None and "custom_providers" in before:
            raise UxError("cannot merge into this Hermes config safely. Run without --write and add the Kyojin provider by hand")
        return _validate_hermes_yaml(existing.rstrip("\n") + "\n\n" + snippet, before)
    text = existing if existing.endswith("\n") else existing + "\n"
    lines = text.splitlines(keepends=True)
    span = _find_hermes_kyojin_span(lines)
    if span is not None:
        return _validate_hermes_yaml(_refresh_hermes(text, snippet, span), before)
    # Insert the new list item at the end of the existing custom_providers block (supports both indented and column-0 YAML lists).
    idx = next(i for i, line in enumerate(lines) if line.startswith("custom_providers:"))
    if re.match(r"^custom_providers:\s*\[\]\s*(?:#.*)?$", lines[idx]):
        lines[idx] = "custom_providers:\n"
    end_idx, dash_indent = len(lines), None
    for j in range(idx + 1, len(lines)):
        stripped = lines[j].strip()
        if not stripped or stripped.startswith("#"):
            continue
        if re.match(r"^(\s*)-\s", lines[j]):
            if dash_indent is None:
                dash_indent = len(lines[j]) - len(lines[j].lstrip())
            continue
        if not lines[j].startswith(" "):
            end_idx = j
            break
    if dash_indent is None:
        dash_indent = 2
    raw = [line for line in snippet.splitlines() if line.strip() and not line.startswith("custom_providers:") and not line.startswith("# Anthropic")]
    base_indent = next((len(line) - len(line.lstrip()) for line in raw if line.lstrip().startswith("-")), 2)
    delta = dash_indent - base_indent
    block = []
    for line in raw:
        if delta >= 0:
            block.append(" " * delta + line + "\n")
        else:
            cut = min(-delta, len(line) - len(line.lstrip()))
            block.append(line[cut:] + "\n")
    lines[end_idx:end_idx] = block
    return _validate_hermes_yaml("".join(lines), before)


def write_text(path: Path, text: str) -> Path | None:
    """Replace a client's config. It can hold keys: the new file has the old one's permissions (0600 when there was none). The file as it was before
    the first write is kept beside it; returns that copy when this call made it."""
    path = path.resolve()                                    # a config kept in a dotfiles repository is a link: write its target, keep the link
    path.parent.mkdir(parents=True, exist_ok=True)
    kept, mode = None, 0o600
    if path.exists():
        mode = path.stat().st_mode & 0o777
        copy = path.with_name(path.name + ".before-kyojin")
        if not copy.exists():
            _write_private(copy, path.read_bytes(), mode)
            kept = copy
    tmp = path.with_name(path.name + ".tmp")
    _write_private(tmp, text.encode("utf-8"), mode)
    tmp.replace(path)
    return kept


def _write_private(path: Path, data: bytes, mode: int) -> None:
    path.unlink(missing_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
        f.write(data)
    path.chmod(mode)


def resolve_model(args, ep: Endpoints) -> tuple[str, int | None]:
    """Model id and window: the options first, then the running server; says on stderr what could not be learned."""
    model, ctx = args.model, args.ctx
    if model and ctx:
        return model, ctx
    say = lambda text: print(f"kyojin connect: {text}", file=sys.stderr)  # noqa: E731
    try:
        served, window = served_model(ep, args.api_key, model)
    except UxError as exc:
        say(f"{exc}, so the model name and its context window are not known.")
        say(f"Using model name {model or DEFAULT_MODEL!r}" + (f" and a window of {ctx} tokens." if ctx else ", context window not set."
            if args.target != "hermes" else f" and a window of {DEFAULT_CTX} tokens."))
        say("Start the server (`kyojin launch`) and run this command again, or give --url, --model and --ctx.")
        return model or DEFAULT_MODEL, ctx
    if model and model != served:
        say(f"the server serves {served!r}, not {model!r}; keeping --model {model}.")
    if not (ctx or window):
        say("the server does not say its context window; give it with --ctx.")
    return model or served, ctx or window


def claude_warnings(model: str, ctx: int | None) -> list[str]:
    """What the window variable cannot fix (measured with Claude Code 2.1.353: it compacts about 33K tokens before the window)."""
    out = []
    if ctx and ctx < CLAUDE_MIN_CTX:
        out.append(f"a window of {ctx} tokens is too small for Claude Code: its own prompt takes 15K to 25K tokens and it keeps about 33K free, "
                   f"so it would compact at every turn. Restart the server without -c (uses the full window that fits in memory), "
                   f"or raise -c to at least {CLAUDE_MIN_CTX}.")
    if ctx and "claude" in model.lower():
        out.append(f"Claude Code may take {model!r} for one of Anthropic's models and ignore the window. Start the server with another --model-id.")
    return out


def server_url(url: str | None, api_key: str = "none", command: str = "connect") -> str:
    """--url as given; without it, the local server: the one `kyojin launch` started, else port 8080"""
    if url is not None:
        return url

    def answers(url: str) -> bool:
        try:
            served_model(endpoints(url), api_key)
        except UxError:
            return False
        return True
    url, note = servers.find(answers)
    if note:
        print(f"kyojin {command}: {note}", file=sys.stderr)
    return url


def connect_main(args) -> int:
    try:
        ep = endpoints(server_url(args.url, args.api_key))
        model, ctx = resolve_model(args, ep)
        if args.target == "claude":
            for text in claude_warnings(model, ctx):
                print(f"kyojin connect: {text}", file=sys.stderr)
        content = render_content(args.target, ep, model, args.api_key, ctx)
        path = Path(args.config).expanduser() if args.config else default_path(args.target)
        merged = content
        if args.write and path.exists():
            existing = path.read_text(encoding="utf-8")
            if args.target == "claude":
                merged = merge_claude(existing, claude_config(ep, model, args.api_key, ctx))
            elif args.target == "opencode":
                merged = merge_opencode(existing, opencode_config(ep, model, args.api_key, ctx))
            elif args.target == "codex":
                merged = merge_codex(existing, *codex_settings(ep, model, args.api_key, ctx))
            else:
                merged = merge_hermes(existing, content)
    except (UxError, OSError) as exc:
        print(f"kyojin connect: {exc}", file=sys.stderr)
        return 2

    dry = args.dry_run or not args.write
    if dry:
        print(f"# kyojin connect {args.target} (dry-run, nothing written)")
        print(f"# OpenAI: {ep.openai_url}")
        print(f"# Anthropic Messages: {ep.anthropic_messages_url}")
        print(f"# file: {path}")
        print(merged, end="")
        return 0
    try:
        kept = write_text(path, merged)
    except OSError as exc:
        print(f"kyojin connect: cannot write {path}: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {path}")
    if kept:
        print(f"your file as it was: {kept} (copy it back to stop using Kyojin here)")
    print(f"OpenAI: {ep.openai_url}  Anthropic Messages: {ep.anthropic_messages_url}")
    print(f"model: {model}  context window: {ctx or 'not set'}")
    return 0


def add_parser(sub) -> argparse.ArgumentParser:
    p = sub.add_parser("connect", help="print or write client config for a Kyojin server")
    p.add_argument("target", choices=["claude", "opencode", "codex", "hermes"])
    p.add_argument("--url", help="server base URL or /v1 URL (default: the local server `kyojin launch` started, else port 8080)")
    p.add_argument("--model", help="served model id (default: asked from the server)")
    p.add_argument("--api-key", default="none", help="client API key (any non-empty string for a local no-auth server)")
    p.add_argument("-c", "--ctx", type=int, help="context window in tokens (default: asked from the server)")
    p.add_argument("--config", help="override the target config file path")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write/merge the config file (default: print only)")
    mode.add_argument("--dry-run", action="store_true", help="print only; never write (default)")
    return p
