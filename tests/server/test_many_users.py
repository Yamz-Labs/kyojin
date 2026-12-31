"""A few clients of every sort at once on the real HTTP server and the real scheduler (tests/server/many_users.py), and a stop while they are served."""
import threading
import time

import pytest

pytest.importorskip("torch")
from tests.server.many_users import Crowd, Server, sse  # noqa: E402

ENGINES = [("torch", False, "0"), ("torch", True, "0"), ("mlx", False, "0"), ("mlx", False, "64"), ("mlx", True, "0"), ("mlx", True, "64")]


@pytest.fixture(params=ENGINES, ids=lambda p: f"{p[0]}-{'spec' if p[1] else 'plain'}-rows{p[2]}")
def engine(request, monkeypatch):
    kind, spec, rows = request.param
    if kind == "mlx":
        pytest.importorskip("mlx.core")
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", rows)
    return kind, spec


def test_every_client_gets_the_answer_it_gets_alone(engine, monkeypatch):
    sv = Server(monkeypatch, engine[0], 3, engine[1])
    try:
        assert Crowd(sv, users=5, per_user=5, seed=3).run(60) == []
        assert not sv.eng.stats["errors"] and not [x for x in sv.logs if "Traceback" in x]
    finally:
        sv.close()


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
def test_a_stop_ends_running_and_queued_requests_with_a_clear_error(engine, monkeypatch, stream):
    sv = Server(monkeypatch, engine[0], 2, engine[1], delay=0.02)
    out = []

    def ask(i):
        c, r = sv.post({"prompt": [40 + i] * (30 + 40 * i), "max_tokens": 200, "stream": stream})
        out.append(sse(r)[2:] if stream else (r.status, r.read().decode()))
        c.close()
    ts = [threading.Thread(target=ask, args=(i,), daemon=True) for i in range(5)]
    try:
        [t.start() for t in ts]
        end = time.time() + 20
        while time.time() < end and not (len(sv.eng.q) == 3 and len(sv.eng._lanes()) == 2):
            time.sleep(0.005)
        assert len(sv.eng.q) == 3
        sv.eng.stop()
        [t.join(10) for t in ts]
        assert len(out) == 5
        for o in out:
            assert o == ("the server is stopping", True) if stream else (o[0] == 503 and "the server is stopping" in o[1]), out
    finally:
        sv.close()
