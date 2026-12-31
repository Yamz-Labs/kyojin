# SPDX-License-Identifier: MIT
"""A NEW model family served by `python -m kyojin_core.server` with a builder + a weights pack + a chat family registration, and no change in the server.

The family "toyfam" (a tiny dense GQA decoder) is registered here exactly as docs/SERVE_ANY_MODEL.md says: graph builder (kyojin_core.graph.builders.register), chat family
(kyojin_core.chat.registry.register_family: id, model_types, stop strings). The pack is written to disk (config.json, tokenizer.json, safetensors with canonical tensor names,
generation_config.json) and the REAL CLI entry (kyojin_core.server.__main__.main, --slots 4, CPU torch_ref backend) runs in a child process. The checks go through HTTP:
single request, 3 concurrent requests batched in one step, a cancelled stream, a second turn that reuses the kept session (cached_tokens > 0); every output == the greedy
oracle computed in this process (load_pack + SessionPool, one session, plain decode). `toyfam_rs` is the same model with a row_select node (graph input head_rows).
Needs the `tokenizers` package (the server's tokenizer); the test skips without it."""
from __future__ import annotations

import json
import os
import socket
import string
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
st = pytest.importorskip("safetensors.torch")

from kyojin_core.chat import Rendered, registry  # noqa: E402
from kyojin_core.chat.events import ParserBase  # noqa: E402
from kyojin_core.chat.family_base import FamilyBase  # noqa: E402
from kyojin_core.graph import builders  # noqa: E402
from kyojin_core.graph.spec import Graph, Node  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRATCH = os.path.expanduser(os.environ.get("KYOJIN_SCRATCH", "~/work/scratch_serve"))
FAMILY, FAMILY_RS = "toyfam", "toyfam_rs"
END = "<|toy_end|>"
CHARS = string.ascii_letters + string.digits + " :.,-!?\n"
NL, NH, NKV, HD, D, FF = 2, 2, 1, 8, 16, 32


# ------------------------------------------------------------------------------------------------ 1. the graph builder (kyojin_core/graph/builders/<family>.py)
def build_toyfam(c: dict, tensors=None) -> Graph:
    """config -> Graph from catalog blocks only; canonical weight names; the row_select variant ends on the needed rows only"""
    eps, n = float(c["rms_norm_eps"]), int(c["num_hidden_layers"])
    nodes, states = [], {}

    def add(id_, block, ins, outs, params=None, weights=None, state=""):
        nodes.append(Node(id_, block, tuple(ins), tuple(outs), params or {}, weights or {}, state, {}))
        return outs[0]
    h = add("embed", "embed", ["tokens"], ["h"], {"norm_eps": 0.0}, {"table": "embed.weight"})
    for i in range(n):
        L, t = f"layers.{i}", f"l{i}"
        states[f"kv{i}"] = {"kind": "kv", "n_kv": NKV, "head_dim": HD}
        x = add(f"{t}.an", "rmsnorm", [h], [f"{t}.x"], {"eps": eps}, {"weight": f"{L}.attn_norm.weight"})
        q = add(f"{t}.q", "linear", [x], [f"{t}.q"], {}, {"weight": f"{L}.attn.q.weight"})
        k = add(f"{t}.k", "linear", [x], [f"{t}.k"], {}, {"weight": f"{L}.attn.k.weight"})
        v = add(f"{t}.v", "linear", [x], [f"{t}.v"], {}, {"weight": f"{L}.attn.v.weight"})
        rp = {"dims": HD, "base": 10000.0, "head_dim": HD, "mode": "neox"}
        q = add(f"{t}.qr", "rope_heads", [q, "pos"], [f"{t}.qr"], rp)
        k = add(f"{t}.kr", "rope_heads", [k, "pos"], [f"{t}.kr"], rp)
        a = add(f"{t}.attn", "attn_gqa", [q, k, v, "pos"], [f"{t}.a"], {"n_head": NH, "n_kv": NKV, "head_dim": HD, "window": 0}, state=f"kv{i}")
        o = add(f"{t}.o", "linear", [a], [f"{t}.op"], {}, {"weight": f"{L}.attn.o.weight"})
        r1 = add(f"{t}.res1", "add", [h, o], [f"{t}.r1"])
        x2 = add(f"{t}.fn", "rmsnorm", [r1], [f"{t}.x2"], {"eps": eps}, {"weight": f"{L}.ffn_norm.weight"})
        f = add(f"{t}.mlp", "dense_mlp", [x2], [f"{t}.mlp"], {"act": "swiglu"}, {r: f"{L}.mlp.{r}.weight" for r in ("gate", "up", "down")})
        h = add(f"{t}.res2", "add", [r1, f], [f"{t}.out"])
    inputs = ("tokens", "pos")
    if c["model_type"] == FAMILY_RS:                                  # head on the needed rows only: the graph declares the `head_rows` input
        h = add("head_rows", "row_select", [h, "head_rows"], ["hr"])
        inputs += ("head_rows",)
    h = add("final_norm", "rmsnorm", [h], ["hn"], {"eps": eps}, {"weight": "final_norm.weight"})
    add("head", "lm_head", [h], ["logits"], {"vocab": int(c["vocab_size"]), "softcap": 0.0}, {"weight": "head.weight"})
    return Graph(c["model_type"], dict(c), inputs, ("logits",), nodes, states)


# ------------------------------------------------------------------------------------------------ 3. the chat family (kyojin_core/chat/<family>.py + a registry row)
class _Text(ParserBase):
    def feed(self, text):
        return [("content", text)] if text else []

    def finish(self):
        return []


class ToyChat(FamilyBase):
    name = FAMILY
    vision = None

    def __init__(self, tokenizer=None, model_dir="", template=None, defaults=None, **extra):
        pass

    def render(self, body):
        prompt = "".join(f"{m['role']}:{m['content']}{END}" for m in body["messages"]) + "assistant:"
        return Rendered(prompt)

    def parser(self, rendered):
        return _Text()


def register_toy():
    """everything a new family adds; idempotent (the child process calls it too)"""
    for mt in (FAMILY, FAMILY_RS):
        builders.register(mt)(build_toyfam)
    registry.register_family(FAMILY, ToyChat, (FAMILY, FAMILY_RS), (), (END,), replace=True)


def unregister_toy():
    for mt in (FAMILY, FAMILY_RS):
        builders._BUILDERS.pop(mt, None)
        registry._MODEL_TYPES.pop(mt, None)
    registry._FACTORIES.pop(FAMILY, None)
    registry._STOPS.pop(FAMILY, None)


# ------------------------------------------------------------------------------------------------ 2. the pack on disk (config.json + tokenizer.json + weights)
def write_pack(path, model_type):
    from tokenizers import Tokenizer, decoders, models
    os.makedirs(path, exist_ok=True)
    vocab = {c: i for i, c in enumerate(CHARS)}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.decoder = decoders.Fuse()
    tk.add_special_tokens([END])
    tk.save(os.path.join(path, "tokenizer.json"))
    V = tk.get_vocab_size()
    cfg = {"model_type": model_type, "vocab_size": V, "num_hidden_layers": NL, "hidden_size": D, "rms_norm_eps": 1e-6, "max_position_embeddings": 512}
    json.dump(cfg, open(os.path.join(path, "config.json"), "w"))
    json.dump({"eos_token_id": [tk.token_to_id(END)]}, open(os.path.join(path, "generation_config.json"), "w"))
    g = torch.Generator().manual_seed(7)

    def r(*shape, s=0.3):
        return torch.randn(*shape, generator=g) * s
    w = {"embed.weight": r(V, D, s=1.0), "head.weight": r(V, D, s=1.0), "final_norm.weight": torch.ones(D)}
    for i in range(NL):
        L = f"layers.{i}"
        w.update({f"{L}.attn_norm.weight": torch.ones(D), f"{L}.ffn_norm.weight": torch.ones(D),
                  f"{L}.attn.q.weight": r(NH * HD, D), f"{L}.attn.k.weight": r(NKV * HD, D), f"{L}.attn.v.weight": r(NKV * HD, D), f"{L}.attn.o.weight": r(D, NH * HD),
                  f"{L}.mlp.gate.weight": r(FF, D), f"{L}.mlp.up.weight": r(FF, D), f"{L}.mlp.down.weight": r(D, FF)})
    st.save_file(w, os.path.join(path, "model.safetensors"))
    return path


@pytest.fixture(scope="module", params=[FAMILY, FAMILY_RS])
def pack(request, tmp_path_factory):
    os.makedirs(SCRATCH, exist_ok=True)
    root = os.path.join(SCRATCH, f"pack_{request.param}_{os.getpid()}")
    register_toy()
    yield write_pack(root, request.param)
    unregister_toy()
    import shutil
    shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ oracle: load_pack + SessionPool, greedy, one session
def oracle(pk, prompt, n):
    from kyojin_core.graph.sessions import SessionPool
    pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=512, max_sessions=1)
    sid = pool.open()
    ids = pk.tokenizer.encode(prompt)
    out = pool.generate({sid: ids}, n, lambda lg: int(lg.argmax()))[sid]
    cut = next((i for i, t in enumerate(out) if t in pk.eos), len(out))
    return pk.tokenizer.decode(out[:cut]), cut < len(out)


class Server:
    def __init__(self, pack, log_path, env=None, ctx=("-c", "512")):
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        code = ("import sys; sys.path.insert(0, %r); from tests.server.test_serve_generic import register_toy, slow_steps; register_toy(); slow_steps();"
                "from kyojin_core.server.__main__ import main; main(sys.argv[1:])") % REPO
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen([sys.executable, "-c", code, "--model", pack, "--device", "cpu", "--port", str(self.port), "--slots", "4", *ctx, "--reserve-ahead", "0"],
                                     stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}, cwd=REPO)
        self.url = f"http://127.0.0.1:{self.port}"
        t0 = time.time()
        while time.time() - t0 < 120:
            if self.proc.poll() is not None:
                raise RuntimeError("server exited:\n" + open(log_path).read()[-3000:])
            try:
                urllib.request.urlopen(self.url + "/health", timeout=1).read()
                return
            except Exception:                                           # noqa: BLE001
                time.sleep(0.3)
        raise RuntimeError("server did not start:\n" + open(log_path).read()[-3000:])

    def post(self, body, path="/v1/chat/completions"):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def stats(self):
        return json.loads(urllib.request.urlopen(self.url + "/health", timeout=5).read())

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def slow_steps():
    """child process only: a graph pass takes ~3 ms so concurrent requests really overlap on the CPU toy"""
    from kyojin_core.graph import exec as gx
    run = gx.Executor.run

    def slow(self, **kw):
        time.sleep(0.003)
        return run(self, **kw)
    gx.Executor.run = slow


@pytest.fixture(scope="module")
def srv(pack, tmp_path_factory):
    s = Server(pack, os.path.join(SCRATCH, f"server_{os.path.basename(pack)}.log"), env={"KYOJIN_PC_MIN": "4", "KYOJIN_SPEC": "1"})
    yield s
    s.close()


@pytest.fixture(scope="module")
def pk(pack):
    from kyojin_core.server.graph_engine import load_pack
    return load_pack(pack, "cpu")


def chat(srv, content_or_msgs, n=24, **kw):
    msgs = content_or_msgs if isinstance(content_or_msgs, list) else [{"role": "user", "content": content_or_msgs}]
    return srv.post({"messages": msgs, "max_tokens": n, "temperature": 0, **kw})


def prompt_of(msgs):
    return ToyChat().render({"messages": msgs}).prompt


# ------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("flags, served", [((), 512), (("-c", "384"), 384)])
def test_served_ctx_is_the_pack_s_own_and_c_wins(pack, tmp_path, flags, served):
    """without -c a pack that declares fewer positions than ctx_plan.PLAN_CTX is served at what it declares (no ceiling above it)"""
    s = Server(pack, str(tmp_path / "server.log"), ctx=flags)
    try:
        assert f"ctx {served}) on http" in (tmp_path / "server.log").read_text()
    finally:
        s.close()


def test_load_pack_wires_the_new_family(pack, pk):
    assert pk.model_type in (FAMILY, FAMILY_RS) and pk.family == FAMILY
    assert pk.eos == {pk.tokenizer.token_to_id(END)}                    # stop ids: registry stop strings + generation_config.json
    assert type(pk.backend).__name__ == "TorchRef"                      # no KERNEL_ROWS row: the generic backend of the device
    assert any(n.block == "row_select" for n in pk.graph.nodes) == (pk.model_type == FAMILY_RS)


def test_single_request_equals_oracle(srv, pk):
    msgs = [{"role": "user", "content": "hello there"}]
    c, js = chat(srv, msgs, 30)
    exp, stopped = oracle(pk, prompt_of(msgs), 30)
    assert c == 200 and js["choices"][0]["message"]["content"] == exp
    assert js["choices"][0]["finish_reason"] == ("stop" if stopped else "length")
    # the server is shared by the module and a rerun of the reds calls the other tests first: the template head of their prompts is then reused
    assert js["usage"]["prompt_tokens_details"]["cached_tokens"] <= len("user:")


def test_three_concurrent_requests_batched_equal_oracle(srv, pk):
    users = ["alpha beta", "one two three four", "z"]
    ns = [30, 22, 36]
    got = {}

    def one(i):
        got[i] = chat(srv, users[i], ns[i])
    ts = [threading.Thread(target=one, args=(i,)) for i in range(3)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    for i in range(3):
        exp, _ = oracle(pk, prompt_of([{"role": "user", "content": users[i]}]), ns[i])
        assert got[i][0] == 200 and got[i][1]["choices"][0]["message"]["content"] == exp, i
    s = srv.stats()
    assert s.get("handoff", 0) + s.get("mixed_steps", 0) >= 1                     # the requests really shared steps (hand-off from the solo path, or mixed prefill + decode)
    assert s["sessions"] == 0


def cancel_after_first_frame(srv, msgs):
    """streams a request and closes the client's socket once it decodes; returns when the server counted it as cancelled"""
    before = srv.stats().get("finished_cancelled", 0)
    body = json.dumps({"messages": msgs, "max_tokens": 400, "temperature": 0, "stream": True}).encode()
    sk = socket.create_connection(("127.0.0.1", srv.port), timeout=30)
    sk.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    buf = b""
    while b"data:" not in buf:                                           # first frame out: the request is decoding
        chunk = sk.recv(4096)
        assert chunk, "the stream ended before its first frame"
        buf += chunk
    sk.shutdown(socket.SHUT_RDWR)                                        # client gone
    sk.close()
    t0 = time.time()
    while time.time() - t0 < 20 and srv.stats().get("finished_cancelled", 0) <= before:
        time.sleep(0.1)
    assert srv.stats().get("finished_cancelled", 0) == before + 1


def test_cancel_frees_the_slot_and_the_server_goes_on(srv, pk):
    cancel_after_first_frame(srv, [{"role": "user", "content": "cancel me please"}])
    assert srv.stats()["sessions"] == 0
    msgs = [{"role": "user", "content": "still alive"}]
    c, js = chat(srv, msgs, 20)
    assert c == 200 and js["choices"][0]["message"]["content"] == oracle(pk, prompt_of(msgs), 20)[0]


def test_a_cancelled_turn_keeps_the_conversation(srv, pk):
    m1 = [{"role": "user", "content": "a long history " + "abcdefgh " * 12}]
    r1 = chat(srv, m1, 12)[1]["choices"][0]["message"]["content"]
    m2 = m1 + [{"role": "assistant", "content": r1}]
    cancel_after_first_frame(srv, m2 + [{"role": "user", "content": "second"}])
    m3 = m2 + [{"role": "user", "content": "another way please"}]
    c, js = chat(srv, m3, 16)
    assert c == 200 and js["usage"]["prompt_tokens_details"]["cached_tokens"] >= len(prompt_of(m1)), "the cancelled turn lost the conversation"
    assert js["choices"][0]["message"]["content"] == oracle(pk, prompt_of(m3), 16)[0]        # == a full prefill from scratch


def test_second_turn_reuses_the_kept_session(srv, pk):
    m1 = [{"role": "user", "content": "first question about nothing in particular"}]
    c, js1 = chat(srv, m1, 16)
    r1 = js1["choices"][0]["message"]["content"]
    c1 = js1["usage"]["prompt_tokens_details"]["cached_tokens"]            # fork learning may share the template head of earlier prompts: only a short head
    assert c == 200 and c1 <= 8
    m2 = m1 + [{"role": "assistant", "content": r1}, {"role": "user", "content": "and a second one"}]
    c, js2 = chat(srv, m2, 16)
    assert c == 200
    cached = js2["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached > c1, "the second turn did not reuse the kept session"
    assert cached <= js2["usage"]["prompt_tokens"] - 1
    assert js2["choices"][0]["message"]["content"] == oracle(pk, prompt_of(m2), 16)[0]       # == a full prefill from scratch
