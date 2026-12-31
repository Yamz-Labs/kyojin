# SPDX-License-Identifier: MIT
"""/health names the decoder and drafter the server runs on, also while no session holds them (BatchGraphEngine._status_extra)."""
from types import SimpleNamespace

import pytest


class PackDraft:
    head = None


class GraphSpec:
    def disk_drafter(self):
        return PackDraft()


def test_names_stay_when_the_current_session_is_gone(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    monkeypatch.setattr(BE, "mem_snapshot", lambda rt: {})
    eng = SimpleNamespace(sid=1, pool=SimpleNamespace(sess={1: {"gspec": GraphSpec()}}), batch_spec_off_why=None, _bs_adapt={}, _bs_adapt_sampled={}, kept=[])
    eng._see_decoder = lambda gs: BE.BatchGraphEngine._see_decoder(eng, gs)
    eng._bound = BE.BatchGraphEngine._bound
    names = lambda: {k: BE.BatchGraphEngine._status_extra(eng)[k] for k in ("decoder", "drafter")}
    want = {"decoder": "GraphSpec", "drafter": "PackDraft"}
    assert names() == want
    eng.pool.sess = {1: {}}                                            # the session was reset: it holds no decoder yet
    assert names() == want
    eng.pool.sess = {}                                                 # ... or is gone
    assert names() == want


def test_the_warm_up_records_the_names():
    pytest.importorskip("torch")
    import inspect

    from kyojin_core.server.batch_engine import BatchGraphEngine
    assert "self._see_decoder(gs)" in inspect.getsource(BatchGraphEngine._warmup_body)
