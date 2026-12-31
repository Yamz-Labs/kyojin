"""CI-sized soak (~25 s) of the batched server: tools/soak_server.py. Run with `-k soak` or the full suite (KYOJIN_SOAK_S sets the seconds)."""
import os
import sys

import pytest

pytest.importorskip("torch")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import soak_server  # noqa: E402


def test_soak_batched_server():
    dur = float(os.environ.get("KYOJIN_SOAK_S", "25"))
    eng, srv = soak_server.build_server(slots=8, delay=0.001)
    try:
        sk = soak_server.Soak(eng, srv.server_address[1], clients=8)
        rss, stuck = sk.run(dur, sample_every=1.0)
        bad = soak_server.check(sk, rss, stuck, rss_mb_bound=60.0)
    finally:
        srv.shutdown(); srv.server_close(); eng.stop()
    assert not bad, bad
    assert sum(sk.count.values()) > 100 and all(sk.count.get(k, 0) for k in ("plain", "stream", "cancel", "toolong", "timeout", "turn"))
    assert eng.stats["pc_hit"] > 0 and max(eng.pool.batches) > 1
