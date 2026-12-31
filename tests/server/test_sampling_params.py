"""F5 sampling parity (V1 --default-temperature / --default-top-p / --default-top-k / --default-min-p, request top_k / min_p):
a server default reaches the engine's Sampling and a request's own value still wins; a bad default stops the server by name before the pack
loads; a sampling knob the server does not implement is a 400 naming the V2 knobs unless its value is neutral; every served sampler (torch
make_pick, the numpy device of the wired / ERNIE lanes, the MLX numpy picker) draws only inside the top_k / min_p / top_p support."""
import argparse
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.chat import ChatError, registry
from kyojin_core.server import App, make_server
from kyojin_core.server import http as H
from kyojin_core.server import sampling_defaults as SD
from kyojin_core.server.api import Sampling
from kyojin_core.server.app import NEUTRAL_SAMPLING, parse_sampling
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

CHAT = {"messages": [{"role": "user", "content": "go"}], "max_tokens": 4}


def args(*argv):
    ap = argparse.ArgumentParser()
    SD.add_args(ap)
    return ap.parse_args(list(argv))


def call(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    made = []

    def build(defaults):
        eng = FakeEngine(reply="ok")
        app = App(eng, ByteTok(), FakeFamily(), "fake", defaults=defaults, stop_ids={0}, log=lambda *a: None)
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return f"http://127.0.0.1:{s.server_address[1]}", eng
    yield build
    for s in made:
        s.shutdown()
        s.server_close()


def test_from_args_keeps_greedy_without_flags():
    assert SD.from_args(args()) == {"temperature": 0.0}
    assert SD.from_args(args("--default-temperature", "0.7", "--default-top-p", "0.9", "--default-top-k", "40", "--default-min-p", "0.05")) == \
        {"temperature": 0.7, "top_p": 0.9, "top_k": 40, "min_p": 0.05}


def test_default_flags_reach_the_engine_and_the_request_wins(served):
    url, eng = served(SD.from_args(args("--default-temperature", "0.7", "--default-top-p", "0.9", "--default-top-k", "40", "--default-min-p", "0.05")))
    assert call(url, CHAT)[0] == 200
    assert eng.submitted[-1]["sampling"] == Sampling(temperature=0.7, top_p=0.9, top_k=40, min_p=0.05)
    assert call(url, {**CHAT, "temperature": 0.2, "top_p": 0.5, "top_k": 5, "min_p": 0.1, "seed": 3})[0] == 200
    assert eng.submitted[-1]["sampling"] == Sampling(temperature=0.2, top_p=0.5, top_k=5, min_p=0.1, seed=3)


@pytest.mark.parametrize("flag,value,key", [("--default-top-p", "1.5", "top_p"), ("--default-min-p", "-0.1", "min_p"),
                                            ("--default-temperature", "9", "temperature"), ("--default-top-k", "-1", "top_k")])
def test_bad_default_stops_the_server_before_the_pack_loads(monkeypatch, flag, value, key):
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta

    def never(*a, **k):
        raise AssertionError("the pack was loaded before the defaults were checked")
    monkeypatch.setattr(mlx_meta, "load_meta", never)
    with pytest.raises(SystemExit) as e:
        M.main(["--model", ".", "--device", "mlx", flag, value])
    assert key in str(e.value) and "out of range" in str(e.value)


def test_main_passes_the_sampling_defaults_to_the_app(monkeypatch):
    """the MLX path builds App with the CLI defaults (stopped at App, before any server socket)"""
    from kyojin_core import server as S
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    seen = {}

    class Stop(Exception):
        pass

    class Meta(_MetaBase):
        family, tokenizer, tok_dir, cfg, eos, model_type = "qwen", None, ".", {}, (), "qwen3"

    class Eng:
        load_error = None
        ready = threading.Event()

        def start(self):
            self.ready.set()

    def fake_app(*a, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: Meta())
    monkeypatch.setattr(registry, "get_family", lambda *a, **k: FakeFamily())
    monkeypatch.setattr(ME.MlxEngine, "from_pack", classmethod(lambda cls, *a, **k: Eng()))
    monkeypatch.setattr(S, "App", fake_app)
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx", "--no-warmup", "--default-temperature", "0.6", "--default-top-k", "20"])
    assert seen["defaults"] == {"temperature": 0.6, "top_k": 20}
    seen.clear()
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx", "--no-warmup"])
    assert seen["defaults"] == {"temperature": 0.0}


def test_main_torch_path_passes_the_sampling_defaults_to_the_app(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core import server as S
    from kyojin_core.server import __main__ as M
    from kyojin_core.server import fit
    import kyojin_core.server.graph_engine as GE
    import kyojin_core.server.batch_engine as BE
    seen = {}

    class Stop(Exception):
        pass

    class Pk(GE.Pack):
        family, tokenizer, tok_dir, config, backend, eos, model_type = "qwen", None, ".", {"raw": {}}, object(), (), "qwen"
        graph = type("G", (), {"states": {}})()

    class Eng:
        ctx, warm_report = 64, None
        ready = threading.Event()

        def start(self):
            self.ready.set()

    def fake_app(*a, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(GE, "load_pack", lambda *a, **k: Pk())
    monkeypatch.setattr(registry, "get_family", lambda *a, **k: FakeFamily())
    monkeypatch.setattr(BE.BatchGraphEngine, "from_pack", classmethod(lambda cls, *a, **k: Eng()))
    monkeypatch.setattr(fit, "startup_decision", lambda *a, **k: (True, ""))
    monkeypatch.setattr(S, "App", fake_app)
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "cpu", "--slots", "1", "--no-warmup", "--default-min-p", "0.1", "--default-top-p", "0.8"])
    assert seen["defaults"] == {"temperature": 0.0, "min_p": 0.1, "top_p": 0.8}


BAD = {"typical_p": 0.9, "tfs_z": 0.95,
       "mirostat": 2, "top_a": 0.1, "dry_multiplier": 0.8, "xtc_probability": 0.5, "logit_bias": {"42": 5}}


@pytest.mark.parametrize("key", sorted(NEUTRAL_SAMPLING))
def test_unsupported_knob_is_refused_by_name_unless_neutral(key):
    with pytest.raises(ChatError) as e:
        parse_sampling({key: BAD[key]})
    assert key in str(e.value) and "top_k" in str(e.value) and "min_p" in str(e.value)
    assert parse_sampling({key: NEUTRAL_SAMPLING[key]}) == parse_sampling({})          # the neutral value (sent by many clients) is accepted
    assert parse_sampling({key: None}) == parse_sampling({})


def test_unsupported_knob_is_a_400_over_http(served):
    url, eng = served({"temperature": 0.0})
    code, body = call(url, {**CHAT, "typical_p": 0.6})
    assert code == 400 and "typical_p" in json.dumps(body) and not eng.submitted
    assert call(url, {**CHAT, "typical_p": 1, "logit_bias": {}})[0] == 200
    assert call(url, {**CHAT, "presence_penalty": 0.6, "repetition_penalty": 1.1})[0] == 200
    assert eng.submitted[-1]["sampling"].presence_penalty == 0.6


def test_top_k_must_be_an_integer():
    with pytest.raises(ChatError, match="top_k must be an integer"):
        parse_sampling({"top_k": 2.5})
    assert parse_sampling({"top_k": 40.0}).top_k == 40
    for key in ("temperature", "top_p", "min_p", "top_k"):
        with pytest.raises(ChatError, match=key):
            parse_sampling({key: float("nan")})


# ---------------------------------------------------------------------------- each key changes the draw, on every served sampler
ROW = np.log(np.array([0.30, 0.25, 0.20, 0.10, 0.08, 0.04, 0.02, 0.01], dtype=np.float32))
CASES = {"top_k": (Sampling(temperature=1.0, top_k=2), {0, 1}),
         "min_p": (Sampling(temperature=1.0, min_p=0.5), {0, 1, 2}),
         "top_p": (Sampling(temperature=1.0, top_p=0.5), {0, 1})}
N = 400


def np_pick_draws(sp):
    from kyojin_core.spec.sampler import make_pick as np_pick
    return {np_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=s))(ROW[None]) for s in range(N)}


def torch_pick_draws(sp):
    torch = pytest.importorskip("torch")
    from kyojin_core.server.graph_engine import make_pick
    return {make_pick(Sampling(sp.temperature, sp.top_p, sp.top_k, sp.min_p, seed=s))(torch.from_numpy(ROW)) for s in range(N)}


@pytest.mark.parametrize("sampler", [np_pick_draws, torch_pick_draws], ids=["np_pick", "torch_make_pick"])
@pytest.mark.parametrize("key", sorted(CASES))
def test_each_key_changes_the_draw(sampler, key):
    sp, support = CASES[key]
    assert sampler(sp) == support                                                  # draws only (and all) of the filtered support
    assert len(sampler(Sampling(temperature=1.0))) > len(support)                  # without the key the draw reaches past it
