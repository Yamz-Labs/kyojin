"""a prefix reuse that runs out of memory after it took a kept session (or opened one) leaves it to nobody: no lane holds it yet, so abandon() does
not see it, and it kept its KV and a pool slot for the life of the server ("session pool full" for every later request)"""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import lane_store_torch as LS  # noqa: E402


class _Pool:
    def __init__(self):
        self.sess, self.dev = {1: {}, 2: {}}, "cpu"

    def close(self, sid):
        del self.sess[sid]


@pytest.mark.parametrize("how", ["take", "open"])
def test_a_session_taken_or_opened_by_a_failed_reuse_is_closed(monkeypatch, how):
    pool = _Pool()
    host = types.SimpleNamespace(pool=pool, kept=[[2, [5, 6]]], act={}, sid=1, prefix=types.SimpleNamespace(forget=lambda sid: None),
                                 _company=lambda: True, _plan_ctx=0)

    def reuse(eng, ln, ids, **kw):
        if how == "take":
            host.kept.pop()
        else:
            pool.sess[3] = {}
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(LS, "reuse_prefix", reuse)
    monkeypatch.setattr(LS, "draft_room", lambda *a: True)
    s = types.SimpleNamespace(ids=[5, 6, 7], rope=None)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        LS.TorchLaneStore(host).reuse(LS.TorchLaneStore, s, None)
    assert sorted(pool.sess) == ([1] if how == "take" else [1, 2])
    assert [e[0] for e in host.kept] == ([] if how == "take" else [2])
