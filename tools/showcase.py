#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""showcase: one-shot interactive web / animation demos against a RUNNING OpenAI-compatible Kyojin server (standard library only).

    python3 tools/showcase.py --base http://127.0.0.1:8080 --out showcase_out [--label "ERNIE 5.5"] [--command "python -m kyojin_core.server ..."]
                              [--only landing,game] [--temperature 0.7] [--max-tokens 12288] [--reasoning-effort 0.5] [--seed 7]

For each demo it streams one chat request, measures TTFT and decode tok/s, extracts the HTML, checks it (parses, has a <script>, no token loop,
`node --check` on the inline scripts when node is installed), and saves OUT/<name>.html, <name>.prompt.txt, <name>.json (prompt, settings, tok/s,
TTFT, finish, checks, the server /health identity and the command given with --command). OUT/index.html lists the runs side by side.
Exit 0 when every demo passes its checks, 1 otherwise, 2 when the server is unreachable. Nothing is sent anywhere but --base."""
import argparse
import html as htmllib
import html.parser
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse

DEMOS = {
    "landing": "Write a complete single-file HTML landing page for a fictional local-LLM startup called 'Yamz Labs': hero section, "
               "feature grid, pricing table, FAQ accordion, footer. Inline all CSS and JavaScript (the accordion and a mobile menu need JS). "
               "Answer with only the HTML file in one ```html code block.",
    "animation": "Write a single-file HTML page with an impressive CSS + JavaScript animation: a starfield with parallax layers, a glowing "
                 "animated title, and a button that toggles the animation speed. Inline all CSS and JavaScript. "
                 "Answer with only the HTML file in one ```html code block.",
    "game": "Write a complete single-file HTML canvas mini-game: a Breakout clone with a paddle (keyboard + mouse), bricks, score, lives, "
            "levels, and a game-over / restart screen. Inline all CSS and JavaScript, no external assets. "
            "Answer with only the HTML file in one ```html code block.",
}


class _Tags(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = {}

    def handle_starttag(self, tag, attrs):
        self.tags[tag] = self.tags.get(tag, 0) + 1


def extract_html(text: str) -> str:
    """the HTML of a reply: the longest ```html fence (an unterminated last fence counts), else the span from <!doctype / <html to </html>"""
    fences = re.findall(r"```(?:html|HTML)?[ \t]*\n(.*?)(?:```|\Z)", text, re.S)
    fences = [f for f in fences if "<" in f]
    if fences:
        return max(fences, key=len).strip()
    m = re.search(r"(<!doctype html.*?</html>|<html.*?</html>)", text, re.S | re.I)
    return m.group(1).strip() if m else ""


def loop_score(text: str) -> int:
    """the largest number of times one 200-char window repeats (>= 3 = a degenerate loop)"""
    if len(text) < 800:
        return 0
    seen = {}
    for i in range(0, len(text) - 200, 50):
        w = text[i:i + 200]
        seen[w] = seen.get(w, 0) + 1
    return max(seen.values())


def inline_scripts(doc: str) -> str:
    return "\n;\n".join(s for s in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", doc, re.S | re.I) if s.strip())


def js_check(js: str):
    """True / False from `node --check`, None when there is no script or no node"""
    node = shutil.which("node")
    if not js or not node:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as f:
        f.write(js)
    try:
        return subprocess.run([node, "--check", f.name], capture_output=True, timeout=60).returncode == 0
    finally:
        os.unlink(f.name)


def check_html(doc: str, text: str) -> dict:
    p = _Tags()
    parsed = True
    try:
        p.feed(doc)
        p.close()
    except Exception:
        parsed = False
    js = inline_scripts(doc)
    c = {"html_found": bool(doc), "parses": parsed and bool(doc), "has_body": "body" in p.tags or "canvas" in p.tags,
         "has_script": bool(js), "loop": loop_score(text), "js_syntax": js_check(js)}
    c["ok"] = bool(c["html_found"] and c["parses"] and c["has_body"] and c["has_script"] and c["loop"] < 3 and c["js_syntax"] is not False)
    return c


class Client:
    def __init__(self, base: str, timeout: float = 3600):
        u = urllib.parse.urlparse(base)
        self.host, self.port, self.prefix, self.timeout = u.hostname, u.port or 80, u.path.rstrip("/"), timeout
        if self.prefix.endswith("/v1"):
            self.prefix = self.prefix[:-3]

    def get(self, path: str):
        c = http.client.HTTPConnection(self.host, self.port, timeout=30)
        c.request("GET", self.prefix + path)
        r = c.getresponse()
        d = r.read()
        c.close()
        return r.status, (json.loads(d) if d else {})

    def stream(self, messages, **kw) -> dict:
        body = {"model": kw.pop("model", "kyojin"), "messages": messages, "stream": True, "stream_options": {"include_usage": True}, **kw}
        c = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        t0 = time.perf_counter()
        c.request("POST", self.prefix + "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {r.read()[:300]!r}")
        content, reasoning, usage, finish, t_first, t_last, n = [], [], {}, None, None, None, 0
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                think = d.get("reasoning_content") or ""
                if piece or think:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    n += 1
                    (content if piece else reasoning).append(piece or think)
                finish = ch.get("finish_reason") or finish
        c.close()
        ntok = usage.get("completion_tokens") or n
        dt = (t_last - t_first) if (t_first and t_last) else 0.0
        return {"content": "".join(content), "reasoning": "".join(reasoning), "finish": finish, "completion_tokens": ntok,
                "prompt_tokens": usage.get("prompt_tokens"), "ttft_s": (t_first - t0) if t_first else None,
                "decode_tok_s": ((ntok - 1) / dt) if dt > 0 and ntok > 1 else None, "wall_s": time.perf_counter() - t0}


def run_demo(cl: Client, name: str, prompt: str, a) -> dict:
    kw = {"temperature": a.temperature, "max_tokens": a.max_tokens, "seed": a.seed}
    if a.reasoning_effort is not None:
        kw["reasoning_effort"] = a.reasoning_effort
    r = cl.stream([{"role": "user", "content": prompt}], model=a.model, **kw)
    doc = extract_html(r["content"])
    chk = check_html(doc, r["content"])
    chk["finished"] = r["finish"] == "stop"
    chk["ok"] = chk["ok"] and chk["finished"]
    return {"name": name, "label": a.label, "prompt": prompt, "settings": kw, "command": a.command, "html": doc,
            "result": {k: r[k] for k in ("finish", "completion_tokens", "prompt_tokens", "ttft_s", "decode_tok_s", "wall_s")}, "checks": chk}


def write_run(out: str, run: dict) -> None:
    n = run["name"]
    with open(os.path.join(out, n + ".html"), "w") as f:
        f.write(run["html"])
    with open(os.path.join(out, n + ".prompt.txt"), "w") as f:
        f.write(run["prompt"] + "\n")
    with open(os.path.join(out, n + ".json"), "w") as f:
        json.dump({k: v for k, v in run.items() if k != "html"}, f, indent=1)


def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"


def write_index(out: str, runs: list, ident: dict) -> None:
    rows = []
    for r in runs:
        res, chk = r["result"], r["checks"]
        rows.append(
            f"<section><h2>{htmllib.escape(r['name'])} <small>{'PASS' if chk['ok'] else 'FAIL'}</small></h2>"
            f"<p>{htmllib.escape(r['prompt'])}</p>"
            f"<p>{res['completion_tokens']} tokens, {fmt(res['decode_tok_s'])} tok/s, first token {fmt(res['ttft_s'], 2)} s, finish {res['finish']}, "
            f"temperature {r['settings']['temperature']}</p><iframe sandbox=\"allow-scripts\" src=\"{r['name']}.html\" width=\"100%\" height=\"480\"></iframe></section>")
    head = htmllib.escape(f"{(runs[0]['label'] if runs else '')} | engine {ident.get('engine_sha', '?')}")
    cmd = htmllib.escape(runs[0]["command"] or "") if runs else ""
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(f"<!doctype html><meta charset=utf-8><title>Kyojin showcase</title><body style=\"font-family:sans-serif;max-width:1000px;margin:auto\">"
                f"<h1>Kyojin showcase</h1><p>{head}</p><pre>{cmd}</pre>{''.join(rows)}</body>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="kyojin")
    ap.add_argument("--label", default="")
    ap.add_argument("--command", default="", help="the server command line, recorded verbatim in each run's JSON")
    ap.add_argument("--only", default="", help="comma list of demos (default: all): " + ",".join(DEMOS))
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--reasoning-effort", default=None, help="a number (0.5) or a word (low, none)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    if a.reasoning_effort is not None:
        try:
            a.reasoning_effort = float(a.reasoning_effort)
        except ValueError:
            pass
    names = [n for n in a.only.split(",") if n] or list(DEMOS)
    bad = [n for n in names if n not in DEMOS]
    if bad:
        print(f"unknown demo {bad}; choose from {list(DEMOS)}", file=sys.stderr)
        return 2
    cl = Client(a.base)
    try:
        st, ident = cl.get("/health")
    except OSError as e:
        print(f"server unreachable at {a.base}: {e}", file=sys.stderr)
        return 2
    os.makedirs(a.out, exist_ok=True)
    runs = []
    for n in names:
        try:
            run = run_demo(cl, n, DEMOS[n], a)
        except (RuntimeError, OSError, ValueError) as e:
            print(f"[{n}] FAIL request: {e}")
            run = {"name": n, "label": a.label, "prompt": DEMOS[n], "settings": {"temperature": a.temperature}, "command": a.command, "html": "",
                   "result": {"finish": "error", "completion_tokens": 0, "prompt_tokens": None, "ttft_s": None, "decode_tok_s": None, "wall_s": 0.0},
                   "checks": {"ok": False, "error": str(e)}}
        run["engine"] = {k: ident.get(k) for k in ("engine_sha", "native", "family") if k in ident}
        write_run(a.out, run)
        runs.append(run)
        res = run["result"]
        print(f"[{n}] {'PASS' if run['checks']['ok'] else 'FAIL'} {res['completion_tokens']} tok, {fmt(res['decode_tok_s'])} tok/s, "
              f"ttft {fmt(res['ttft_s'], 2)} s, finish {res['finish']}")
    write_index(a.out, runs, ident)
    return 0 if all(r["checks"]["ok"] for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
