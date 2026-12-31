"""F9 per-request memory guard (server/mem_admit.py + App.admit): with a budget, a request whose projected memory (held now + prompt tokens x
slope) is over it gets HTTP 413 naming the numbers before the engine sees it; the server stays up and serves the next request; with no budget
nothing changes. CPU, fake allocator readers (MemGuard is pure)."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.engine.memguard import GIB, MemGuard
from kyojin_core.server import App, make_server
from kyojin_core.server import http as H
from kyojin_core.server import mem_admit as MA
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily


class Alloc:
    """fake allocator: active bytes held now (the test moves it) and a reclaimable cache"""

    def __init__(self, active_gib, cache_gib=0.0):
        self.active, self.cache = int(active_gib * GIB), int(cache_gib * GIB)

    def guard(self, budget_gib, gib_per_1k):
        return MemGuard(int(budget_gib * GIB), gib_per_1k * GIB / 1000, lambda: self.active, lambda: self.cache)



@pytest.fixture
def serve(monkeypatch):
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    made = []

    def start(guard):
        eng = FakeEngine(reply="ok", ctx=65536)
        app = App(eng, ByteTok(), FakeFamily(), "m", defaults={"temperature": 0.0}, stop_ids={0}, log=lambda *a: None, memguard=guard)
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append(s)
        return app, eng, f"http://127.0.0.1:{s.server_address[1]}"
    yield start
    for s in made:
        s.shutdown()
        s.server_close()


def post(url, n_chars, stream=False):
    body = {"messages": [{"role": "user", "content": "x" * n_chars}], "max_tokens": 4, "stream": stream}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


@pytest.mark.parametrize("stream", [False, True])
def test_over_budget_is_413_and_the_server_keeps_serving(serve, stream):
    al = Alloc(3.0)                                        # 3 GiB held, budget 10 GiB, 1 GiB per 1K tokens: room for ~7000 prompt tokens
    app, eng, url = serve(al.guard(10.0, 1.0))
    code, body = post(url, 8000, stream)
    assert code == 413, body
    msg = json.loads(body)["error"]["message"]
    assert "prompt too long for the memory budget" in msg and "10 GiB" in msg and "KYOJIN_MEM_BUDGET_GIB" in msg
    assert eng.submitted == []                             # the engine never saw it
    code, _ = post(url, 2000, stream)
    assert code == 200 and len(eng.submitted) == 1
    st = app.stats()["mem_admit"]
    assert st["refused"] == 1 and st["budget_gb"] == 10.0 and st["base_gb"] == 3.0 and st["max_prompt_tokens"] == 7000
    al.active = int(8.5 * GIB)                             # the process grew: the same short prompt is now refused, the reading is live
    assert post(url, 2000, stream)[0] == 413


def test_no_budget_no_change(serve):
    app, eng, url = serve(None)
    assert post(url, 8000)[0] == 200 and "mem_admit" not in app.stats()


def test_cache_does_not_count_at_admission(serve):
    al = Alloc(3.0, cache_gib=5.0)                         # reclaimable buffer cache is left out of the admission reading
    _, _, url = serve(al.guard(10.0, 1.0))
    assert post(url, 5000)[0] == 200


def test_budget_sources(monkeypatch):
    assert MA.budget(None, {}) is None and MA.budget(None, {"KYOJIN_MEM_BUDGET_GIB": "0"}) is None
    assert MA.budget(None, {"KYOJIN_MEM_BUDGET_GIB": "64"}) == 64 * GIB
    assert MA.budget(32, {"KYOJIN_MEM_BUDGET_GIB": "64"}) == 32 * GIB and MA.budget(0, {"KYOJIN_MEM_BUDGET_GIB": "64"}) is None
    al = Alloc(1.0)
    monkeypatch.setitem(MA.READERS, "torch", lambda: (lambda: al.active, lambda: al.cache, None, None))
    assert MA.build("torch", None, {}) is None
    g = MA.build("torch", 4, {})
    assert g is not None and g.budget == 4 * GIB and g.max_tokens() == 8333


def test_cli_flag_reaches_the_app(monkeypatch):
    import argparse
    ap = argparse.ArgumentParser()
    MA.add_args(ap)
    assert ap.parse_args(["--mem-budget-gib", "96"]).mem_budget_gib == 96.0 and ap.parse_args([]).mem_budget_gib is None
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    import kyojin_core.server as S
    seen = {}

    class Meta(_MetaBase):
        family, tokenizer, tok_dir, cfg, eos, model_type = "glm", None, ".", {}, (), "x"

    class Eng:
        load_error = None
        ready = threading.Event()

        def start(self):
            self.ready.set()

    class Stop(Exception):
        pass

    def fake_app(*a, **kw):
        seen.update(kw)
        raise Stop
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: Meta())
    monkeypatch.setattr(ME.MlxEngine, "from_pack", classmethod(lambda cls, *a, **k: Eng()))
    monkeypatch.setattr(S, "App", fake_app)
    monkeypatch.setitem(MA.READERS, "mlx", lambda: (lambda: 0, lambda: 0, None, None))
    monkeypatch.delenv("KYOJIN_MEM_BUDGET_GIB", raising=False)
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx", "--no-warmup", "--mem-budget-gib", "96"])
    assert seen["memguard"].budget == 96 * GIB
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx", "--no-warmup"])
    assert seen["memguard"] is None
