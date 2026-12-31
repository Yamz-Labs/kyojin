"""The graph serve path on CPU: BatchGraphEngine at one slot (graph.sessions.SessionPool + the shared greedy decoder) behind the real HTTP server, toy executor.
Streamed == non-streamed == plain greedy, n-gram spec (eager GraphSpec) == plain, stop ids and max_tokens, a sampled request, an engine error is a clean HTTP error."""
import json
import threading
import urllib.error
import urllib.request

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backend import Backend  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server import App, make_server  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import graph_spec as gsm  # noqa: E402
from tests.server.fakes import ByteTok, FakeFamily  # noqa: E402

V = 256


class _Be:
    dev = "cpu"


class ToyEx:
    """next token of row t = 65 + (tok[t-1] + tok[t]) % 7 (letters A..G) over a token buffer written at the row positions (AppendKV-like state {k, n})"""

    def __init__(self, fail=False):
        self.be, self.fail = _Be(), fail
        self.state = {"s": {"spec": {"kind": "kv"}}}
        self.t_init = self.t_plan_weights = None                       # as graph.exec.Executor (admission trace)

    def run(self, tokens, pos, head_rows="last"):
        if self.fail:
            raise RuntimeError("CUDA out of memory. Tried to allocate 9.00 GiB")
        st = self.state["s"]
        need = int(pos[-1]) + 1
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(max(4096, need), dtype=torch.long), 0
        elif need > st["k"].numel():
            buf = torch.zeros(max(need, st["k"].numel() * 2), dtype=torch.long)
            buf[:st["k"].numel()] = st["k"]
            st["k"] = buf
        assert int(pos[0]) == st["n"]
        st["k"][pos] = tokens
        st["n"] = int(pos[-1]) + 1
        k = st["k"]
        prev = torch.where(pos > 0, k[(pos - 1).clamp(min=0)], torch.zeros_like(pos))
        nxt = 65 + (prev + tokens) % 7
        return {"logits": torch.nn.functional.one_hot(nxt, V).float() * 60}


class ToyPool(SessionPool):
    def __init__(self, fail=False):
        super().__init__(None, Backend(), None, None, max_ctx=512, max_sessions=1)
        self.fail = fail

    def open(self):
        self._n += 1
        self.sess[self._n] = dict(ex=ToyEx(self.fail), pos=0, logits=None)
        return self._n


@pytest.fixture
def serve():
    made = []

    def build(stop_ids=(1,), fail=False):
        eng = BatchGraphEngine(ToyPool(fail), slots=1, ctx=512, log=lambda *a: None)
        eng.start()
        app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids=set(stop_ids))
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append((s, eng))
        return eng, f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s, eng in made:
        s.shutdown()
        s.server_close()
        eng.stop()


def call(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def sse_text(raw):
    frames = [f[6:] for f in raw.decode().split("\n\n") if f.startswith("data: ")]
    assert frames[-1] == "[DONE]"
    js = [json.loads(f) for f in frames[:-1]]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in js if c.get("choices")), js


def ref_text(prompt, n, stop=()):
    ids = ByteTok().encode(prompt)
    out = gsm.PlainDecode(ToyEx(), graph=False).generate(ids, n, set(stop))
    out = out[:next((i for i, t in enumerate(out) if t in stop), len(out))]
    return bytes(out).decode()


BODY = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 40}
PROMPT = "go\nA:"


@pytest.mark.parametrize("spec", ["0", "1"])
def test_stream_and_plain_match_greedy(serve, monkeypatch, spec):
    monkeypatch.setenv("KYOJIN_SPEC", spec)                    # 1 = n-gram GraphSpec (eager on CPU), 0 = plain decode
    eng, url = serve()
    want = ref_text(PROMPT, 40)
    c, raw = call(url + "/v1/chat/completions", BODY)
    assert c == 200
    js = json.loads(raw)
    assert js["choices"][0]["message"]["content"] == want and js["usage"]["completion_tokens"] == 40
    assert js["choices"][0]["finish_reason"] == "length"
    c, raw = call(url + "/v1/chat/completions", {**BODY, "stream": True})
    text, frames = sse_text(raw)
    assert c == 200 and text == want
    assert frames[-1]["choices"][0]["finish_reason"] == "length"
    if spec == "1":
        assert isinstance(eng.decoder(), gsm.GraphSpec) and frames[-1]["timings"].get("spec_rounds", 0) > 0
    else:
        assert isinstance(eng.decoder(), gsm.PlainDecode)


def _drafts(url):
    c, raw = call(url + "/v1/chat/completions", {**BODY, "stream": True})
    text, frames = sse_text(raw)
    assert c == 200
    return text, frames[-1]["timings"].get("draft_n", 0)


def test_admin_flags_flip_speculation_live(serve, monkeypatch):
    """/admin/flags KYOJIN_SPEC on a running graph engine: the next request really runs plain (no drafts), then speculative again, same text"""
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    eng, url = serve()
    want = ref_text(PROMPT, 40)
    text, drafted = _drafts(url)
    assert text == want and drafted > 0
    c, raw = call(url + "/admin/flags", {"set": {"KYOJIN_SPEC": "0"}})
    assert c == 200 and json.loads(raw)["live"] == ["KYOJIN_SPEC"]
    text, drafted = _drafts(url)
    assert text == want and drafted == 0 and isinstance(eng.decoder(), gsm.PlainDecode)
    assert call(url + "/admin/flags", {"set": {"KYOJIN_SPEC": "1"}})[0] == 200
    text, drafted = _drafts(url)
    assert text == want and drafted > 0 and isinstance(eng.decoder(), gsm.GraphSpec)


def test_admin_flags_refuse_spec_on_when_loaded_off(serve, monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    monkeypatch.setenv("KYOJIN_ADMIN_FLAGS", "1")
    eng, url = serve()
    c, raw = call(url + "/admin/flags", {"set": {"KYOJIN_SPEC": "1"}})
    assert c == 409 and "loaded with speculation off" in json.loads(raw)["error"]["needs_restart"]["KYOJIN_SPEC"]
    import os
    assert os.environ["KYOJIN_SPEC"] == "0"
    text, drafted = _drafts(url)
    assert text == ref_text(PROMPT, 40) and drafted == 0


def test_stop_id_and_max_tokens(serve, monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    full = ref_text(PROMPT, 60)
    cut = next(i for i in range(5, 60) if full[i] not in full[:i])           # a letter first produced at i >= 5
    _, url = serve(stop_ids=(ord(full[cut]),))
    js = json.loads(call(url + "/v1/chat/completions", {**BODY, "max_tokens": 60})[1])
    assert js["choices"][0]["message"]["content"] == full[:cut] and js["choices"][0]["finish_reason"] == "stop"
    js = json.loads(call(url + "/v1/chat/completions", {**BODY, "max_tokens": 3})[1])
    assert js["usage"]["completion_tokens"] == 3 and js["choices"][0]["finish_reason"] == "length"


def test_sampled_request_and_too_long_prompt(serve, monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    eng, url = serve()
    c, raw = call(url + "/v1/chat/completions", {**BODY, "temperature": 0.8, "seed": 3})
    js = json.loads(raw)
    assert c == 200 and js["usage"]["completion_tokens"] == 40 and js["timings"].get("spec") == "sampled"
    assert set(js["choices"][0]["message"]["content"]) <= set("ABCDEFG")
    c, raw = call(url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x" * 600}]})
    assert c == 400 and b"context" in raw
    js = json.loads(call(url + "/v1/chat/completions", BODY)[1])          # the engine is still serving
    assert js["choices"][0]["message"]["content"] == ref_text(PROMPT, 40)


def test_oom_is_a_clean_error(serve):
    eng, url = serve(fail=True)
    c, raw = call(url + "/v1/chat/completions", BODY)
    assert c == 503 and b"memory" in raw
    c, raw = call(url + "/v1/chat/completions", {**BODY, "stream": True})
    assert c == 200 and b'"error"' in raw and raw.rstrip().endswith(b"[DONE]")
    assert eng.stats["oom"] == 2


def test_loader_registry_is_keyed_by_config_not_by_name_in_load_pack(monkeypatch):
    from kyojin_core.server import graph_engine as G
    assert G.loader_for("ernie5_5_moe", "cpu") is None                       # CPU torch_ref: generic path
    import torch
    monkeypatch.setattr(torch.version, "hip", "7.1", raising=False)           # a HIP build behind the cuda device
    assert G.loader_for("ernie5_5_moe", "cuda")[:2] == ("hc_hybrid_exl3", "hip")   # the ids table's `loader` trait, not a name key in LOADERS
    from kyojin_core.weights.ids import traits
    monkeypatch.setattr(traits, "SERVING", traits.SERVING + ((("toyhc",), {"loader": "hc_hybrid_exl3"}),))
    assert G.loader_for("toyhc", "cuda")[0] == "hc_hybrid_exl3"                     # any id the table maps to the mechanism takes it
    from kyojin_core.backends.torch_serve import HIP
    HIP.loaders.append(("toyfam", lambda *a: "L", ""))
    try:
        assert G.loader_for("toyfam_x", "cuda")[2](None, None, None, None) == "L" and G.loader_for("other", "cuda") is None
    finally:
        HIP.loaders.pop()


def test_gguf_dir_opens_first_shard_and_tokenizer_dir_error(tmp_path, monkeypatch):
    from kyojin_core.add import wire
    from kyojin_core.server import tok_dir
    (tmp_path / "m-00001-of-00002.gguf").write_bytes(b"x"); (tmp_path / "m-00002-of-00002.gguf").write_bytes(b"x")
    seen = {}
    monkeypatch.setattr("kyojin_core.weights.open_weights", lambda path, family=None, **k: seen.update(path=str(path), family=family) or object())
    wire.open_ws(str(tmp_path), {"format": "gguf", "model_type": "hy_v4_flash"})
    assert seen["path"].endswith("m-00001-of-00002.gguf") and seen["family"] is None
    monkeypatch.delenv("KYOJIN_TOKENIZER_DIR", raising=False)
    import pytest
    with pytest.raises(FileNotFoundError, match="KYOJIN_TOKENIZER_DIR"):
        tok_dir.tokenizer_dir(str(tmp_path))
    (tmp_path / "tk").mkdir(); (tmp_path / "tk" / "tokenizer.json").write_text("{}")
    monkeypatch.setenv("KYOJIN_TOKENIZER_DIR", str(tmp_path / "tk"))
    assert tok_dir.tokenizer_dir(str(tmp_path)) == str(tmp_path / "tk")


def test_gguf_pack_on_a_torch_backend_gets_gguf_common_weights():
    import inspect
    from kyojin_core.server import graph_engine as GE
    from kyojin_core.backends import torch_serve
    src = inspect.getsource(GE.load_pack)
    assert 'config["format"] == "gguf"' not in src and 'config["format"])' in src      # the server passes the pack's format; the backend picks
    assert "gguf_common.weights" in inspect.getsource(torch_serve)
