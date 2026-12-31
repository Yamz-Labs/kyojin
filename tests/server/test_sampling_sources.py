"""P1b sampling defaults = V1 parity, generic. Per key: the request's own key > --default-* > the pack's generation_config.json (any family, read by the
one reader server/pack_config.py) > greedy; /health and the load banner show each key's value and source. The served law (temperature, top_k with
ties, softmax, min_p, top_p) is ONE function: torch target_probs, numpy and MLX give the same distribution."""
import argparse
import json
import threading
import types
import urllib.request

import numpy as np
import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.server import App, make_server
from kyojin_core.server import http as H
from kyojin_core.server import pack_config as PC
from kyojin_core.server import sampling_defaults as SD
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

GC = {"eos_token_id": [7, 9], "do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "bos_token_id": 1}


def flags(*argv):
    ap = argparse.ArgumentParser()
    SD.add_args(ap)
    return ap.parse_args(list(argv))


def write_gc(d, gc):
    (d / "generation_config.json").write_text(json.dumps(gc))
    return str(d)


def test_the_one_reader(tmp_path):
    p = write_gc(tmp_path, GC)
    gc = PC.read(p)
    assert PC.eos(gc) == {7, 9} and PC.sampling(gc) == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    (tmp_path / "m.gguf").write_text("")
    assert PC.read(str(tmp_path / "m.gguf")) == gc                                    # a file path (bare GGUF) reads its directory
    assert PC.sampling({**GC, "do_sample": False}) == {}                             # the pack asks for greedy
    assert PC.read(str(tmp_path / "nope")) == {} and PC.eos({"eos_token_id": 3}) == {3}
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "generation_config.json").write_text("{oops")
    assert PC.read(str(tmp_path / "bad")) == {}


def test_precedence_flag_pack_greedy(tmp_path):
    p = write_gc(tmp_path, GC)
    logs = []
    d, eff = SD.for_pack(flags(), p, log=logs.append)
    assert d == {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
    assert {k: v["source"] for k, v in eff.items()} == {"temperature": "pack", "top_p": "pack", "top_k": "pack", "min_p": "greedy", "presence_penalty": "greedy", "frequency_penalty": "greedy", "repetition_penalty": "greedy", "repeat_last_n": "greedy"}
    assert "temperature=0.6 (pack)" in logs[-1] and "min_p=0.0 (greedy)" in logs[-1]
    d, eff = SD.for_pack(flags("--default-temperature", "0", "--default-min-p", "0.05"), p, log=logs.append)
    assert d == {"temperature": 0.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05}
    assert eff["temperature"] == {"value": 0.0, "source": "flag"} and eff["top_k"]["source"] == "pack"
    d, eff = SD.for_pack(flags(), str(tmp_path / "none"), log=logs.append)
    assert d == {"temperature": 0.0} and {v["source"] for v in eff.values()} == {"greedy"}
    bad = tmp_path / "badpack"
    bad.mkdir()
    d, eff = SD.for_pack(flags(), write_gc(bad, {"temperature": 0.7, "top_p": 1.5}), log=logs.append)
    assert d == {"temperature": 0.7} and "top_p=1.5 is ignored" in logs[-2]        # a bad pack key never stops the server, nor costs the others


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    made = []

    def start(defaults, sources=None):
        eng = FakeEngine(reply="ok")
        app = App(eng, ByteTok(), FakeFamily(), "m", defaults=defaults, stop_ids={0}, log=lambda *a: None)
        if sources:
            app.sampling_sources = sources
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return eng, f"http://127.0.0.1:{s.server_address[1]}"
    yield start
    for s in made:
        s.shutdown()
        s.server_close()


def test_request_wins_and_health_shows_sources(served, tmp_path):
    d, eff = SD.for_pack(flags("--default-min-p", "0.1"), write_gc(tmp_path, GC), log=lambda *a: None)
    eng, url = served(d, {k: v["source"] for k, v in eff.items()})
    h = json.loads(urllib.request.urlopen(url + "/health", timeout=5).read())
    assert h["sampling_defaults"] == {"temperature": {"value": 0.6, "source": "pack"}, "top_p": {"value": 0.95, "source": "pack"},
                                      "top_k": {"value": 20, "source": "pack"}, "min_p": {"value": 0.1, "source": "flag"},
                                      "presence_penalty": {"value": 0.0, "source": "greedy"}, "frequency_penalty": {"value": 0.0, "source": "greedy"},
                                      "repetition_penalty": {"value": 1.0, "source": "greedy"}, "repeat_last_n": {"value": 256, "source": "greedy"}}

    def post(body):
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps({"messages": [{"role": "user", "content": "x"}], "max_tokens": 2, **body}).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10).read()
        return eng.submitted[-1]["sampling"]
    s = post({})
    assert (s.temperature, s.top_p, s.top_k, s.min_p) == (0.6, 0.95, 20, 0.1)
    s = post({"temperature": 0.0, "top_k": 5})
    assert s.greedy and s.top_k == 5 and s.top_p == 0.95                            # the request's own keys win, the rest falls through


def test_health_of_a_hand_built_app(served):
    _, url = served({"temperature": 0.0})
    h = json.loads(urllib.request.urlopen(url + "/health", timeout=5).read())
    assert {v["source"] for v in h["sampling_defaults"].values()} == {"greedy"}


def test_main_applies_the_pack_layer(monkeypatch, tmp_path):
    """the MLX entry (no torch needed): the pack's generation_config reaches App.defaults and the sources"""
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    import kyojin_core.server as S
    pack = write_gc(tmp_path, GC)
    seen = {}

    class Meta(_MetaBase):
        family, tokenizer, tok_dir, cfg, eos, model_type = "glm", None, pack, {}, (), "x"

    class Eng:
        load_error = None
        ready = threading.Event()

        def start(self):
            self.ready.set()

    class Stop(Exception):
        pass

    class FakeApp:
        def __init__(self, *a, **kw):
            seen.update(kw)

        def __setattr__(self, k, v):
            seen[k] = v
            if k == "sampling_sources":
                raise Stop
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: Meta())
    monkeypatch.setattr(ME.MlxEngine, "from_pack", classmethod(lambda cls, *a, **k: Eng()))
    monkeypatch.setattr(S, "App", FakeApp)
    with pytest.raises(Stop):
        M.main(["--model", pack, "--device", "mlx", "--no-warmup", "--default-top-k", "40"])
    assert seen["defaults"] == {"temperature": 0.6, "top_p": 0.95, "top_k": 40}
    assert seen["sampling_sources"] == {"temperature": "pack", "top_p": "pack", "top_k": "flag", "min_p": "greedy", "presence_penalty": "greedy", "frequency_penalty": "greedy", "repetition_penalty": "greedy", "repeat_last_n": "greedy"}


# ---------------------------------------------------------------------------------------------------- one law on every backend
torch = pytest.importorskip("torch")

LOGITS = np.array([3.0, 2.9, 2.9, 2.5, 1.0, 0.7, 0.5, 0.2, -1.0, -3.0, 2.9, 0.0], dtype=np.float32)    # ties at the top_k edge
LAWS = [dict(temperature=0.8, top_k=3, top_p=1.0, min_p=0.0), dict(temperature=1.0, top_k=0, top_p=0.6, min_p=0.0),
        dict(temperature=1.3, top_k=0, top_p=1.0, min_p=0.3), dict(temperature=0.9, top_k=6, top_p=0.8, min_p=0.2),
        dict(temperature=2.0, top_k=0, top_p=0.5, min_p=0.25)]


def sp(**kw):
    return types.SimpleNamespace(greedy=False, **kw)


@pytest.mark.parametrize("law", LAWS)
def test_same_filtered_distribution_on_every_backend(law):
    from kyojin_core.spec.sampler import target_probs
    ref = target_probs(torch.from_numpy(LOGITS), sp(**law)).numpy()
    np.testing.assert_allclose(target_probs(LOGITS, sp(**law)), ref, atol=1e-6)
    try:
        import mlx.core as mx
    except ImportError:
        return
    from kyojin_core.spec.sampler import target_probs
    np.testing.assert_allclose(np.array(target_probs(mx.array(LOGITS), sp(**law))), ref, atol=1e-5)


def test_client_smoke_sends_explicit_sampling():
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
    import client_smoke as CS
    s = CS.Smoke(argparse.Namespace(base="http://x", model="m", max_tokens=8))
    b = s.body([{"role": "user", "content": "x"}])
    assert (b["temperature"], b["top_p"], b["seed"]) == (0, 1, 0)
    b = s.body([], temperature=0.7, top_p=0.95, seed=7)
    assert (b["temperature"], b["top_p"], b["seed"]) == (0.7, 0.95, 7)
