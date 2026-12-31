"""F15 server switch --ablation (server/ablation.py + graph/sessions.SessionPool.patches): off (the default) loads and patches nothing, the logits
are bit-identical to a server without the switch; armed, the folded writers and the runtime hook (quantised sites, no fold) give the
same logits, different from off; the real CLI (--slots 4, CPU torch_ref, batched) serves the ablated greedy oracle; auto without a shipped spec,
a spec for another model and the MLX device stop before serving. CPU, the toyfam pack of test_serve_generic."""
from __future__ import annotations

import argparse
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("safetensors.torch")

from kyojin_core import ablit  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server import ablation as AB  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402
from tests.server import test_serve_generic as TG  # noqa: E402


def _no_fold(path, graph, device, wfn):
    """test stand-in for the path of a quantised pack: no fold, the runtime hook on every session executor"""
    sp, R = ablit._read(path)
    ablit.check_spec(sp, graph, R.shape[-1])
    return wfn, ablit.make_patches(graph, R, sp["attn_w"], sp["mlp_w"], device), {"folded_sites": 0, "hook_sites": -1}

PROMPT = "user:Hello there, tell me a story about the sea." + TG.END + "assistant:"


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    TG.register_toy()
    root = TG.write_pack(str(tmp_path_factory.mktemp("abl") / "pack"), TG.FAMILY)
    pk = load_pack(root, "cpu")
    g = torch.Generator().manual_seed(3)
    os.makedirs(os.path.join(root, "decensor"))
    ablit.write_spec(os.path.join(root, "decensor", "ablit.json"), torch.randn(TG.D, generator=g), [3.0] * TG.NL, [3.0] * TG.NL, graph=pk.graph)
    yield root
    TG.unregister_toy()


def args(v):
    return argparse.Namespace(ablation=v)


def run(pk, n=12):
    """greedy ids + the first-step logits through a SessionPool, the way the served engines open sessions"""
    pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=512, max_sessions=2)
    pool.set_patches(getattr(pk, "ablit_patches", None) or {})
    sid = pool.open()
    ids = pk.tokenizer.encode(PROMPT)
    first = pool.run(pool.sess[sid]["ex"], ids, 0).clone()
    sid2 = pool.open()
    out = pool.generate({sid2: ids}, n, lambda lg: int(lg.argmax()))[sid2]
    return first, out, pool


def test_off_is_bit_identical(pack):
    base_first, base_out, _ = run(load_pack(pack, "cpu"))
    pk = load_pack(pack, "cpu")
    w0 = pk.weights
    assert AB.apply(pk, args("off"), pack) is None and AB.apply(pk, argparse.Namespace(), pack) is None
    assert pk.weights is w0 and getattr(pk, "ablit_patches", None) is None
    first, out, pool = run(pk)
    assert torch.equal(first, base_first) and out == base_out
    assert all(not s["ex"].patch for s in pool.sess.values())


def test_armed_fold_equals_hook_and_differs_from_off(pack, monkeypatch):
    off_first, off_out, _ = run(load_pack(pack, "cpu"))
    pk = load_pack(pack, "cpu")
    rep = AB.apply(pk, args("auto"), pack)
    assert rep["folded_sites"] == 2 * TG.NL and rep["hook_sites"] == 0 and not pk.ablit_patches
    fold_first, fold_out, _ = run(pk)
    monkeypatch.setattr(ablit, "load_spec_fold", _no_fold)          # the path of a quantised pack: no fold, runtime hook on every session executor
    pk2 = load_pack(pack, "cpu")
    AB.apply(pk2, args(os.path.join(pack, "decensor", "ablit.json")), pack)
    assert len(pk2.ablit_patches) == 2 * TG.NL
    hook_first, hook_out, pool = run(pk2)
    assert all(set(s["ex"].patch) == set(pk2.ablit_patches) for s in pool.sess.values())
    assert torch.allclose(fold_first, hook_first, atol=1e-4) and fold_out == hook_out
    assert (fold_first - off_first).abs().max() > 1e-2


def test_set_patches_reaches_open_sessions(pack):
    pk = load_pack(pack, "cpu")
    pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=64, max_sessions=2)
    sid = pool.open()
    pool.set_patches({"l0.o": lambda y: y})
    assert set(pool.sess[sid]["ex"].patch) == {"l0.o"} and set(pool.sess[pool.open()]["ex"].patch) == {"l0.o"}


def test_refusals(pack, tmp_path):
    pk = load_pack(pack, "cpu")
    with pytest.raises(SystemExit, match="ships no refusal-direction spec"):
        AB.apply(pk, args("auto"), str(tmp_path))
    with pytest.raises(SystemExit, match="no such spec file"):
        AB.apply(pk, args(str(tmp_path / "nope.json")), pack)
    bad = str(tmp_path / "bad.json")
    ablit.write_spec(bad, torch.randn(TG.D), [1.0] * (TG.NL + 1), [1.0] * (TG.NL + 1))
    with pytest.raises(SystemExit, match="does not fit this model"):
        AB.apply(pk, args(bad), pack)
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta

    def boom(*a, **k):
        raise AssertionError("the pack was loaded")
    mlx_meta.load_meta, keep = boom, mlx_meta.load_meta
    try:
        with pytest.raises(SystemExit, match="no such spec file"):          # MLX runs the hook now (tests/backends/test_ablit_mlx.py); a bad
            M.main(["--model", pack, "--device", "mlx", "--ablation", str(tmp_path / "nope.json")])   # switch still stops it before the pack loads
        with pytest.raises(SystemExit, match="ships no refusal-direction spec"):
            M.main(["--model", str(tmp_path), "--device", "mlx", "--ablation", "auto"])
    finally:
        mlx_meta.load_meta = keep


def test_cli_serves_the_ablated_oracle(pack, tmp_path, monkeypatch):
    pk = load_pack(pack, "cpu")
    plain, _ = TG.oracle(pk, PROMPT, 16)
    AB.apply(pk, args("auto"), pack)
    armed, _ = TG.oracle(pk, PROMPT, 16)
    assert armed != plain
    orig = TG.subprocess.Popen
    monkeypatch.setattr(TG.subprocess, "Popen", lambda cmd, **kw: orig(cmd + ["--ablation", "auto"], **kw))
    log = str(tmp_path / "srv.log")
    srv = TG.Server(pack, log)                                          # the real CLI, --slots 4 (BatchGraphEngine), CPU torch_ref, folded at load
    monkeypatch.setattr(TG.subprocess, "Popen", orig)
    try:
        code, r = srv.post({"messages": [{"role": "user", "content": "Hello there, tell me a story about the sea."}], "max_tokens": 16, "temperature": 0})
        assert code == 200 and r["choices"][0]["message"]["content"] == armed
        assert "ablation armed" in open(log).read() and "'hook_sites': 0" in open(log).read()
    finally:
        srv.close()


def test_apply_on_a_backend_whose_device_seam_raises(pack, monkeypatch):
    """RTX F15 run 16:15: CudaBackend inherits kyojin_core.backend.Backend.device, the engine Device seam, which RAISES RuntimeError ('no device
    installed') until an engine installs one; getattr(be, 'device', None) does not catch it. apply() reads the torch device from `dev`."""
    from kyojin_core import device as DEV
    from kyojin_core.backend import Backend
    monkeypatch.setattr(DEV, "_dev", None)
    pk = load_pack(pack, "cpu")

    class Seam(type(pk.backend)):
        device = Backend.device                                         # the very property CudaBackend inherits
    pk.backend.__class__ = Seam
    with pytest.raises(RuntimeError, match="no device installed"):
        pk.backend.device
    real_fold = ablit.load_spec_fold
    for fold in ("1", "0"):                                             # fold at load, and the runtime hook path (quantised writers)
        monkeypatch.setattr(ablit, "load_spec_fold", real_fold if fold == "1" else _no_fold)
        pk2 = load_pack(pack, "cpu")
        pk2.backend.__class__ = Seam
        rep = AB.apply(pk2, args("auto"), pack)
        assert rep["signature"] and (rep["folded_sites"] == 2 * TG.NL if fold == "1" else len(pk2.ablit_patches) == 2 * TG.NL)
    assert AB.backend_device(pk.backend) == "cpu"


def _serve_one(argv, monkeypatch):
    """kyojin serve in this process (server/__main__.main: load_pack, ablation.apply, engine, App, HTTP server), one chat request over HTTP,
    then stop: graceful.serve is the only piece replaced"""
    import json
    import threading
    import urllib.request
    from kyojin_core.server import __main__ as M
    from kyojin_core.server import graceful
    got = {}

    def serve(srv, app, eng):
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
            body = {"messages": [{"role": "user", "content": "Hello there, tell me a story about the sea."}], "max_tokens": 8, "temperature": 0}
            req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            got["reply"] = json.loads(urllib.request.urlopen(req, timeout=60).read())["choices"][0]["message"]["content"]
        finally:
            srv.shutdown()
            eng.stop()
    monkeypatch.setattr(graceful, "serve", serve)
    M.main(argv)
    return got["reply"]


@pytest.mark.parametrize("seam", [False, True], ids=["torch_ref", "torch_ref+Backend.device"])
def test_serve_with_ablation_serves_the_first_request(pack, monkeypatch, seam):
    """kyojin serve --ablation on torch, through the real load path. torch_ref has no `device` attribute (getattr's default caught it), so the bare
    case passed before the fix too; CudaBackend / HIP inherit kyojin_core.backend.Backend.device, the Device seam that RAISES until an engine
    installs one: the second case gives torch_ref that very property (old code: 'no device installed' before the first request)"""
    from kyojin_core import device as DEV
    from kyojin_core.backend import Backend
    from kyojin_core.backends.torch_ref import TorchRef
    monkeypatch.delenv(AB.SIG_ENV, raising=False)
    monkeypatch.setattr(DEV, "_dev", None)
    if seam:
        monkeypatch.setattr(TorchRef, "device", Backend.device, raising=False)
    base = ["--model", pack, "--device", "cpu", "--port", "0", "--host", "127.0.0.1"]
    off = _serve_one(base + ["--ablation", "off"], monkeypatch)
    on = _serve_one(base + ["--ablation", "auto"], monkeypatch)
    assert isinstance(on, str) and on and on != off                     # armed (weights 3.0 per site): the toy's greedy reply moves
    assert os.environ.get(AB.SIG_ENV)                                   # the disk namespace sees the spec


@pytest.mark.parametrize("fuses", [True, False], ids=["site fused away", "every site covered"])
def test_a_hook_site_the_executor_fuses_away_is_refused(tmp_path, monkeypatch, fuses):
    """a backend with stream_write_read runs `add` + stream write + read as one node: the hook on the add would never run, so the flag is refused
    instead of serving a preset applied in part (28 of 72 sites on a wide-stream model)"""
    from types import SimpleNamespace as NS

    from kyojin_core.graph.spec import Graph, Node
    monkeypatch.delenv(AB.SIG_ENV, raising=False)
    nodes = [Node("emb", "embed", ("tokens",), ("S",)), Node("a", "linear", ("x",), ("r",), weights={"weight": "a.w"}),
             Node("b", "linear", ("x",), ("s",), weights={"weight": "b.w"}), Node("sum", "add", ("r", "s"), ("u",)),
             Node("w", "stream_write", ("S", "u"), ("S1",)), Node("rd", "stream_read", ("S1",), ("y",))]
    be = NS(dev="cpu", **({"stream_write_read": lambda *a, **k: None} if fuses else {}))
    pk = NS(graph=Graph("toy", {}, ("tokens", "x"), ("S1", "y"), nodes), backend=be, weights=lambda name: None, ablit_patches=None)
    spec = str(tmp_path / "ablit.json")
    ablit.write_spec(spec, torch.ones(8), [1.0], [1.0])
    if fuses:
        with pytest.raises(SystemExit, match="1 of its 1 hook sites .* Start the server without --ablation"):
            AB.apply(pk, args(spec), str(tmp_path))
        assert pk.ablit_patches is None and AB.SIG_ENV not in os.environ
    else:
        assert AB.apply(pk, args(spec), str(tmp_path))["hook_sites"] == 1 and set(pk.ablit_patches) == {"sum"}
