"""tools/mistral5_smoke.py against an in-process server: the real App + mistral5 family + tekken tokenizer over a fake engine whose reply depends on the prompt
(thinks, answers, forced / parallel calls, a round trip answer). The script's gates pass; a server that leaks a raw marker in the content fails `reasoning`."""
import json
import os
import sys
import threading

import pytest

pytest.importorskip("tokenizers")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import mistral5_smoke as S                                              # noqa: E402

from kyojin_core.chat import registry                                  # noqa: E402
from kyojin_core.server import App, make_server, sampling_defaults     # noqa: E402
from kyojin_core.server.graph_engine import Tok                        # noqa: E402
from kyojin_core.weights import tekken                                 # noqa: E402
from tests.server.fakes import FakeEngine, FakeHandle                  # noqa: E402
from tests.server.test_mistral5_requests import _tekken                # noqa: E402


class PromptEngine(FakeEngine):
    def __init__(self, tok, leak=False):
        super().__init__(ctx=1 << 16)
        self.tok, self.leak = tok, leak

    def answer(self, p: str) -> str:
        if p.endswith("[ARGS]"):
            return '{"city": "Paris"}'
        if p.endswith("[TOOL_CALLS]"):
            return 'get_weather[ARGS]{"city": "Paris"}'
        if "[TOOL_RESULTS]" in p:
            return "It is 12 degrees and cloudy."
        if "[AVAILABLE_TOOLS]" in p and "Call get_weather once" in p:
            return '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]get_weather[ARGS]{"city": "Tokyo"}'
        if self.leak:
            return "[THINK]hmm[/THINK]Hello [ARGS] there."
        return "[THINK]Short greeting.[/THINK]Hello there!"

    def submit(self, ids, *, max_new=None, **kw):
        h = FakeHandle(self)
        out = [i for i in self.tok.tj.encode(self.answer(self.tok.decode(ids)), add_special_tokens=False).ids]
        for i in out[:max_new]:
            h.events.put(("tok", i))
        h.events.put(("done", "stop", {"prompt_tokens": len(ids), "completion_tokens": len(out), "cached_tokens": 0, "queue_s": 0.0, "ttft_s": 0.001, "total_s": 0.002}))
        return h


def serve(tmp_path, leak=False):
    (tmp_path / "tekken.json").write_text(json.dumps(_tekken()))
    d = tekken.write_tokenizer_dir(str(tmp_path / "tekken.json"), str(tmp_path / "tok"))
    tok = Tok(d)
    samp, eff = sampling_defaults.for_pack(type("A", (), {"model": d, "default_temperature": None, "default_top_p": None, "default_top_k": None, "default_min_p": None})(), d, log=lambda m: None)
    app = App(PromptEngine(tok, leak), tok, registry.get_family("mistral5", tok, d), "nemo", defaults=samp, stop_ids={2})
    app.sampling_sources = {k: "pack" for k in samp}
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_address[1]}"


def test_smoke_passes_on_a_conforming_server(tmp_path, capsys):
    s, base = serve(tmp_path)
    try:
        out = tmp_path / "o.json"
        rc = S.main(["--base", base, "--no-image", "--json", str(out)])
        rows = json.loads(out.read_text())["rows"]
        assert rc == 0, capsys.readouterr().out
        assert {r["case"] for r in rows} >= {"chat", "effort", "reasoning", "parallel", "forced", "roundtrip", "none", "control", "sampling", "image", "alive"}
        assert [r["status"] for r in rows if r["case"] == "sampling"] == ["PASS"]
        assert [r["status"] for r in rows if r["case"] == "parallel"] == ["PASS"] and "2 call(s)" in [r["detail"] for r in rows if r["case"] == "parallel"][0]
    finally:
        s.shutdown()
        s.server_close()


def test_smoke_fails_on_a_leaked_marker(tmp_path):
    s, base = serve(tmp_path, leak=True)
    try:
        assert S.main(["--base", base, "--no-image"]) == 1
    finally:
        s.shutdown()
        s.server_close()


def test_png_data_url_is_a_valid_png():
    import base64
    import struct
    raw = base64.b64decode(S.png_data_url(8, 4).split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", raw[16:24]) == (8, 4)
