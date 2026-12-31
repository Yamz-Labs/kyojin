#!/usr/bin/env python3
"""Tool-call parity of the V2 chat layer against a V1 kyojin_mlx tree, CPU only (no weights, no GPU).

For each pack: the chat family of V2 (kyojin_core.chat.registry, server defaults as `kyojin_core.server` applies them) and the same
family of V1 (kyojin_mlx.serve.chat.FAMILIES, defaults of the V1 serve line) on the same tokenizer.
  render  : the same agentic request bodies (tools, multi-turn tool results, parallel calls, tool_choice, thinking on/off) -> same prompt
            text and the same token ids.
  parse   : the model's native tool-call text is taken from the template itself (a conversation that holds the assistant call, minus the
            generation prompt, up to the family's stop token: no per-format fixture), then fed to both parsers whole, one character at a
            time and in random chunks, and cut at every prefix (a reply stopped mid-call). Events are compared with call ids normalised;
            the parsed calls are also compared with the calls that were rendered (round trip).

    python tools/agentic_chat_parity.py --v1-tree <realv1-mac/v1.10.3> --pack NAME=PATH [--pack ...] [--family NAME=fid] [--json out.json]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string", "enum": ["c", "f"]}},
        "required": ["city"]}}},
    {"type": "function", "function": {"name": "run_shell", "description": "Run a shell command.", "parameters": {
        "type": "object", "properties": {"cmd": {"type": "string"}, "timeout": {"type": "number"}, "env": {"type": "object"},
                                         "args": {"type": "array", "items": {"type": "string"}}, "dry": {"type": "boolean"}},
        "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "list_tasks", "description": "List the open tasks.", "parameters": {"type": "object", "properties": {}}}},
]

CALLS = {
    "one": [("get_weather", {"city": "Paris", "days": 2})],
    "two": [("get_weather", {"city": "Lyon"}), ("run_shell", {"cmd": "ls -la /tmp", "timeout": 2.5})],
    "nested": [("run_shell", {"cmd": "echo \"a b\"\nprintf '%s' x", "env": {"A": "1", "B": {"c": [1, 2]}}, "args": ["-x", "é ü 中文"], "dry": True})],
    "empty": [("list_tasks", {})],
}


def _call_msg(calls, content="", reasoning=None):
    m = {"role": "assistant", "content": content, "tool_calls": [
        {"id": f"call_{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}} for i, (n, a) in enumerate(calls)]}
    if reasoning:
        m["reasoning_content"] = reasoning
    return m


def bodies() -> list:
    """(name, body) agentic requests."""
    sys_m = {"role": "system", "content": "You are a coding agent. Use the tools."}
    u1 = {"role": "user", "content": "What is the weather in Paris, then list /tmp?"}
    hist = [sys_m, u1, _call_msg(CALLS["one"], reasoning="Need the weather first."),
            {"role": "tool", "tool_call_id": "call_0", "content": json.dumps({"temp": 21, "sky": "sunny"})},
            _call_msg(CALLS["two"], content="Now Lyon and the listing."),
            {"role": "tool", "tool_call_id": "call_0", "content": "cloudy"},
            {"role": "tool", "tool_call_id": "call_1", "content": "total 0\ndrwx  a\n"},
            {"role": "assistant", "content": "Paris is sunny, Lyon cloudy, /tmp is empty."},
            {"role": "user", "content": "Run the nested command."}]
    out = []
    for mode, extra in (("default", {}), ("think_off", {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}),
                        ("think_on", {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}}),
                        ("effort_low", {"reasoning_effort": "low"}), ("effort_high", {"reasoning_effort": "high"})):
        out.append((f"first_turn/{mode}", {"messages": [sys_m, u1], "tools": TOOLS, **extra}))
        out.append((f"multi_turn/{mode}", {"messages": hist, "tools": TOOLS, **extra}))
    out.append(("multi_turn/tool_choice_none", {"messages": hist, "tools": TOOLS, "tool_choice": "none"}))
    out.append(("multi_turn/tool_choice_auto", {"messages": hist, "tools": TOOLS, "tool_choice": "auto"}))
    out.append(("multi_turn/no_tools", {"messages": [m for m in hist if m["role"] != "tool" and not m.get("tool_calls")]}))
    return out


def _norm(events: list) -> list:
    """Events with call ids dropped and adjacent text pieces of one kind merged (chunking must not change the result)."""
    out = []
    for ev in events:
        ev = tuple(ev)
        if ev[0] == "tool_start":
            ev = (ev[0], ev[1], "<id>", *ev[3:])
        if ev[0] in ("content", "reasoning", "tool_args") and out and out[-1][0] == ev[0] and (ev[0] != "tool_args" or out[-1][1] == ev[1]):
            last = out.pop()
            ev = (ev[0], last[1] + ev[1]) if ev[0] != "tool_args" else (ev[0], ev[1], last[2] + ev[2])
        if ev[0] in ("content", "reasoning") and ev[1] == "":
            continue
        out.append(ev)
    return out


def run_parser(family, rendered, text: str, chunks) -> list:
    p = family.parser(rendered)
    ev = []
    for c in chunks(text):
        ev += p.feed(c)
    ev += p.finish()
    return _norm(ev)


def _calls_of(events: list) -> list:
    calls = {}
    for ev in events:
        if ev[0] == "tool_start":
            calls[ev[1]] = [ev[3], ""]
        elif ev[0] == "tool_args":
            calls[ev[1]][1] += ev[2]
    out = []
    for _, (name, args) in sorted(calls.items()):
        try:
            out.append((name, json.loads(args or "{}")))
        except ValueError:
            out.append((name, ("<bad json>", args)))
    return out


def _common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def native_reply(family, stops, body_msgs: list, reply_msg: dict) -> str | None:
    """The text the model writes for `reply_msg`, as the family's own template writes it into a later prompt: render the conversation with
    the reply (+ a next user turn), drop what the generation prompt of the conversation without it already holds, stop at the first stop
    token. None when the template does not show the reply (e.g. it drops tool calls)."""
    base = family.render({"messages": body_msgs, "tools": TOOLS}).prompt
    hist = family.render({"messages": body_msgs + [reply_msg, {"role": "tool", "tool_call_id": "call_0", "content": "ok"},
                                                   {"role": "user", "content": "next"}], "tools": TOOLS}).prompt
    i = _common_prefix(base, hist)
    lt = base.rfind("<", 0, i)
    if lt >= 0 and base.find(">", lt, i) < 0:                                  # the prefixes part inside a tag (<think> vs <tool_call>): back off to it
        i = lt
    rest, gen = hist[i:], base[i:]
    # the reply starts after the generation prompt: drop the longest head of `rest` that the generation prompt ends with
    k = max((j for j in range(min(len(gen), len(rest)) + 1) if gen.endswith(rest[:j])), default=0)
    rest = rest[k:]
    cut = min((rest.find(s) for s in stops if s and rest.find(s) >= 0), default=-1)
    return None if cut < 0 else rest[:cut]


def check_pack(name: str, pack: str, v1chat, fid_override: str | None, rng_seed: int = 0) -> dict:
    from kyojin_core.chat import registry
    from kyojin_core.server.mlx_meta import load_meta
    from kyojin_core.server import chat_defaults
    m = load_meta(pack)
    fid = fid_override or m.family
    td = m.tok_dir
    from transformers import AutoTokenizer, PreTrainedTokenizerFast                # the V1 server's tokenizer load
    t1dir = td
    if pack.endswith(".gguf") or (os.path.isdir(pack) and any(f.endswith(".gguf") for f in os.listdir(pack))):
        from kyojin_mlx.foreign_names import gguf_serve_dir                     # V1 serves a GGUF from its own metadata-built dir (config + tokenizer)
        t1dir = gguf_serve_dir(pack)
    tok1 = (AutoTokenizer.from_pretrained(t1dir) if os.path.isfile(os.path.join(t1dir, "tokenizer_config.json"))
            else PreTrainedTokenizerFast(tokenizer_file=os.path.join(t1dir, "tokenizer.json")))
    v1dir = pack if os.path.isdir(pack) and os.path.isfile(os.path.join(pack, "chat_template.jinja")) else t1dir
    f1 = v1chat.FAMILIES[fid](tok1, v1dir, None, {})                             # V1 serve line: no --thinking / --reasoning-effort
    mk = lambda d: registry.get_family(fid, tokenizer=m.tokenizer, model_dir=td, defaults=d)
    a = argparse.Namespace(default_reasoning_effort=None, no_thinking=False)
    f2, info = chat_defaults.apply_auto(a, mk({}), {}, mk)                      # V2 server defaults (no flag)
    f2raw = mk({})
    stops = list(registry.stop_tokens_of(fid))
    res = {"model": name, "family": fid, "v2_defaults": info, "render": [], "parse": [], "fail": []}

    def rec(kind, label, ok, detail=None):
        res[kind].append({"case": label, "ok": bool(ok)})
        if not ok:
            res["fail"].append({"kind": kind, "case": label, "detail": detail})

    for label, body in bodies():
        r1 = f1.render(copy.deepcopy(body))
        for tag, f2x in (("served", f2), ("same_defaults", f2raw)):
            try:
                r2 = f2x.render(copy.deepcopy(body))
            except Exception as e:  # noqa: BLE001
                rec("render", f"{label}/{tag}", False, f"v2 raised {e!r}")
                continue
            same = r1.prompt == r2.prompt
            ids_same = tok1.encode(r1.prompt, add_special_tokens=False) == m.tokenizer.encode(r2.prompt)
            flags_same = (r1.thinking_first, r1.parse_tools) == (r2.thinking_first, r2.parse_tools)
            d = None
            if not (same and ids_same and flags_same):
                i = _common_prefix(r1.prompt, r2.prompt)
                d = {"prompt_equal": same, "ids_equal": ids_same, "flags": [(r1.thinking_first, r1.parse_tools), (r2.thinking_first, r2.parse_tools)],
                     "at": i, "v1": r1.prompt[max(0, i - 60):i + 120], "v2": r2.prompt[max(0, i - 60):i + 120]}
            rec("render", f"{label}/{tag}", same and ids_same and flags_same, d)

    rng = random.Random(rng_seed)
    whole = lambda t: [t]
    one = lambda t: list(t)

    def rand(t):
        out, i = [], 0
        while i < len(t):
            n = rng.randint(1, 9)
            out.append(t[i:i + n]); i += n
        return out

    base_msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Do it."}]
    for mode, extra in (("think_on", {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}}),
                        ("think_off", {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}})):
        body = {"messages": base_msgs, "tools": TOOLS, **extra}
        r1, r2 = f1.render(copy.deepcopy(body)), f2raw.render(copy.deepcopy(body))
        for cname, calls in CALLS.items():
            for content in ("", "I will call the tool."):
                reply = _call_msg(calls, content=content)
                text = native_reply(f2raw, stops, base_msgs, reply)
                label = f"{mode}/{cname}/{'text+call' if content else 'call'}"
                if text is None:
                    rec("parse", label, False, "template shows no reply text")
                    continue
                close = v1chat.think_tags(f1)[1]
                if r1.thinking_first and close not in text:                    # the template keeps no think block of a past turn: the model writes one
                    text = "Let me use the tool.\n" + close + "\n\n" + text
                want = [(n, a) for n, a in calls]
                e1 = run_parser(f1, r1, text, whole)
                ok_rt = _calls_of(e1) == want
                for cn, ch in (("whole", whole), ("char", one), ("rand", rand)):
                    e2 = run_parser(f2raw, r2, text, ch)
                    e1c = run_parser(f1, r1, text, ch)
                    rec("parse", f"{label}/{cn}", e1c == e2, None if e1c == e2 else {"text": text, "v1": e1c, "v2": e2})
                rec("parse", f"{label}/roundtrip_v1", ok_rt, None if ok_rt else {"text": text, "want": want, "got": _calls_of(e1)})
                ok_rt2 = _calls_of(run_parser(f2raw, r2, text, whole)) == want
                rec("parse", f"{label}/roundtrip_v2", ok_rt2, None if ok_rt2 else {"text": text, "want": want, "got": _calls_of(run_parser(f2raw, r2, text, whole))})
                bad = [j for j in range(len(text)) if run_parser(f1, r1, text[:j], whole) != run_parser(f2raw, r2, text[:j], whole)]
                rec("parse", f"{label}/every_cut", not bad, None if not bad else {"text": text, "first_cut": bad[0], "n_bad": len(bad),
                                                                                  "v1": run_parser(f1, r1, text[:bad[0]], whole),
                                                                                  "v2": run_parser(f2raw, r2, text[:bad[0]], whole)})
        # tool_choice none: the same call text is content on both sides
        body_none = {**body, "tool_choice": "none"}
        r1n, r2n = f1.render(copy.deepcopy(body_none)), f2raw.render(copy.deepcopy(body_none))
        text = native_reply(f2raw, stops, base_msgs, _call_msg(CALLS["one"])) or ""
        e1, e2 = run_parser(f1, r1n, text, whole), run_parser(f2raw, r2n, text, whole)
        rec("parse", f"{mode}/tool_choice_none", e1 == e2, None if e1 == e2 else {"text": text, "v1": e1, "v2": e2})
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v1-tree", required=True)
    ap.add_argument("--pack", action="append", default=[], help="NAME=PATH")
    ap.add_argument("--family", action="append", default=[], help="NAME=family id (the V1 serve dir's family when it is not the config row's)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.v1_tree)
    from kyojin_mlx.serve import chat as v1chat
    fam = dict(x.split("=", 1) for x in a.family)
    out = []
    for spec in a.pack:
        name, path = spec.split("=", 1)
        try:
            r = check_pack(name, path, v1chat, fam.get(name))
        except Exception as exc:  # noqa: BLE001  (a pack the V1 serve line cannot open: V1 has no such model, nothing to compare)
            out.append({"model": name, "v1_unsupported": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"})
            print(f"{name:8s} V1 n/a: {out[-1]['v1_unsupported']}", flush=True)
            continue
        out.append(r)
        rs = [c for c in r["render"] if c["case"].endswith("/same_defaults")]
        rv = [c for c in r["render"] if c["case"].endswith("/served")]
        np_ = sum(c["ok"] for c in r["parse"])
        print(f"{name:8s} family={r['family']:8s} v2_defaults={r['v2_defaults']['reasoning_effort']}({r['v2_defaults']['source']}) "
              f"render same-defaults {sum(c['ok'] for c in rs)}/{len(rs)} served-defaults {sum(c['ok'] for c in rv)}/{len(rv)} "
              f"parse {np_}/{len(r['parse'])}", flush=True)
        for fl in r["fail"][:12]:
            print(f"   FAIL {fl['kind']} {fl['case']}: {json.dumps(fl['detail'], ensure_ascii=False)[:400]}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False, default=str)
    return 0 if all(not r.get("fail") for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
