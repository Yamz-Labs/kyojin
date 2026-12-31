"""An agent's conversation over the real HTTP server and a toy pack: how many tokens each turn reads again.

An agent sends the whole conversation back at each turn. `run(server, turns, mode)` plays such a client against `python -m kyojin_core.server`
(CPU, torch or MLX) and compares, turn by turn, the tokens the server read (prompt_tokens - cached_tokens) with the floor: the tokens after the
longest prefix the new prompt shares with anything the engine has read before (an earlier prompt + its reply). The toy tokenizer is one token per
character, so the floor is computed on the texts alone.

    python -m tests.server.agent_turns --device mlx --arch recurrent --mode agent
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from tests.formats import packs

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
END = packs.END
CTX = 8192
# the reasoning of the assistant turns before the last user message is dropped, the later ones (a tool loop) keep it: the Qwen / GLM rule
TEMPLATE = (
    "{% if tools %}system\nTOOLS:{% for t in tools %} {{ t.function.name }}{% endfor %}" + END + "\n{% endif %}"
    "{% set ns = namespace(last=0) %}{% for m in messages %}{% if m.role == 'user' %}{% set ns.last = loop.index0 %}{% endif %}{% endfor %}"
    "{% for m in messages %}{{ m.role }}\n"
    "{% if m.role == 'assistant' %}"
    "{% if enable_thinking is not defined or enable_thinking %}{% if m.reasoning_content and loop.index0 > ns.last %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}{% endif %}"
    "{{ m.content }}"
    "{% for c in m.tool_calls or [] %}\n<tool_call>\n{\"name\": \"{{ c.function.name }}\", \"arguments\": {{ c.function.arguments | tojson }}}\n</tool_call>{% endfor %}"
    "{% else %}{{ m.content }}{% endif %}" + END + "\n{% endfor %}"
    "{% if add_generation_prompt %}assistant\n{% if enable_thinking is not defined or enable_thinking %}<think>\n{% endif %}{% endif %}")
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
MODES = ("echo", "edit", "agent")


def write_pack(root: str, arch: str) -> str:
    """the dense toy pack of `arch` (tests/formats/packs) with room for a conversation"""
    path = packs.write(root, arch, "bf16")[1]
    cfg = json.load(open(os.path.join(path, "config.json")))
    for c in (cfg, cfg.get("text_config") or {}):
        if "max_position_embeddings" in c:
            c["max_position_embeddings"] = CTX
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    json.dump({"eos_token_id": [packs.V - 1]}, open(os.path.join(path, "generation_config.json"), "w"))
    with open(os.path.join(path, "chat.jinja"), "w") as f:
        f.write(TEMPLATE)
    return path


class Server:
    """the real CLI entry in a child process"""

    def __init__(self, pack: str, device: str, log_path: str, slots: int = 1, env=None, args=()):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        code = f"import sys; sys.path.insert(0, {REPO!r})\n"
        if device == "mlx":
            code += "import mlx.core as mx; mx.set_default_device(mx.cpu)\n"
        code += "from kyojin_core.server.__main__ import main; main(sys.argv[1:])"
        self.log_path, self.log = log_path, open(log_path, "w")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code, "--model", pack, "--arch", "qwen", "--device", device, "--port", str(self.port), "--slots", str(slots), "-c", str(CTX),
             "--reserve-ahead", "0", "--chat-template", os.path.join(pack, "chat.jinja"), *args],
            stdout=self.log, stderr=subprocess.STDOUT, cwd=REPO,       # KYOJIN_TQ=0: fp16 rows whatever the free memory (the packed store has Metal kernels only)
            env={**os.environ, "KYOJIN_KV_DISK_OFF": "1", **({"KYOJIN_TQ": "0"} if device == "mlx" else {}), **(env or {})})
        t0 = time.time()
        while time.time() - t0 < 180:
            if self.proc.poll() is not None:
                break
            try:
                self.get("/health")
                return
            except OSError:
                time.sleep(0.2)
        self.stop()
        raise RuntimeError("the server did not start:\n" + self.tail())

    def tail(self, n: int = 4000) -> str:
        with open(self.log_path) as f:
            return f.read()[-n:]

    def get(self, path: str):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as r:
            return json.loads(r.read())

    def post(self, path: str, body: dict):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.log.close()


def shared(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def tokens(text: str) -> int:
    return len(text) - text.count(END) * (len(END) - 1)


class Client:
    """one agent: its messages, and the texts the engine has read for it"""

    def __init__(self, server: Server, mode: str, name: str = "a", new: int = 40, tool_rows: int = 160):
        assert mode in MODES
        self.server, self.mode, self.name, self.new, self.tool_rows = server, mode, name, new, tool_rows
        self.messages = [{"role": "system", "content": f"You are agent {name}. " + "Follow the rules of the house. " * 12}]
        self.held, self.turn, self.rows = [], 0, []

    def body(self) -> dict:
        b = {"messages": self.messages, "max_tokens": self.new, "temperature": 0}
        return {**b, "tools": TOOLS} if self.mode == "agent" else {**b, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}

    def ask(self) -> dict:
        """one turn: {prompt, read, floor, text}"""
        t, self.turn = self.turn, self.turn + 1
        user = self.mode != "agent" or t % 4 == 0                    # agent: a user message, then three tool results
        text = f"{self.name}{t}: " + "".join(chr(97 + (i * 7 + t * 3 + i * i) % 26) for i in range(self.tool_rows))
        self.messages.append({"role": "user" if user else "tool", "content": text, **({} if user else {"tool_call_id": f"c{t - 1}"})})
        body = self.body()
        prompt = self.server.post("/apply-template", body)["prompt"]
        out = self.server.post("/v1/chat/completions", body)
        msg, use = out["choices"][0]["message"], out["usage"]
        said = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        assert use["prompt_tokens"] == tokens(prompt), (use, tokens(prompt))
        floor = tokens(prompt) - max((tokens(prompt[:shared(prompt, h)]) for h in self.held), default=0)
        self.held.append(prompt + said)
        row = {"turn": t, "prompt": use["prompt_tokens"], "read": use["prompt_tokens"] - use["prompt_tokens_details"]["cached_tokens"], "floor": floor, "text": said}
        self.rows.append(row)
        self.messages.append(self.reply(t, msg))
        return row

    def reply(self, t: int, msg: dict) -> dict:
        """the assistant message as the client sends it back"""
        if self.mode == "agent":
            return {"role": "assistant", "content": "", "reasoning_content": msg.get("reasoning_content") or "",
                    "tool_calls": [{"id": f"c{t}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/{t}.py"})}}]}
        text = msg.get("content") or ""
        return {"role": "assistant", "content": text[:-8] + "." if self.mode == "edit" else text}


def show(rows: list) -> str:
    return "\n".join(["turn prompt  read floor  over"] + [f"{r['turn']:4d} {r['prompt']:6d} {r['read']:5d} {r['floor']:5d} {r['read'] - r['floor']:5d}" for r in rows]
                     + [f" sum        {sum(r['read'] for r in rows):5d} {sum(r['floor'] for r in rows):5d} {sum(r['read'] - r['floor'] for r in rows):5d}"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=("cpu", "mlx"))
    ap.add_argument("--arch", default="gqa", choices=("gqa", "sliding", "moe", "recurrent"))
    ap.add_argument("--mode", default="agent", choices=MODES)
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--slots", type=int, default=1)
    ap.add_argument("--agents", type=int, default=1, help="agents taking turns")
    a = ap.parse_args()
    root = tempfile.mkdtemp(prefix="agent_turns_")
    try:
        srv = Server(write_pack(root, a.arch), a.device, os.path.join(root, "log"), slots=a.slots)
        try:
            cl = [Client(srv, a.mode, chr(97 + i)) for i in range(a.agents)]
            for _ in range(a.turns):
                for c in cl:
                    c.ask()
        finally:
            srv.stop()
        for c in cl:
            print(f"{a.device} {a.arch} {a.mode} slots={a.slots} agent {c.name}\n{show(c.rows)}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
