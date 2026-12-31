"""Disk KV tier + image prompts (M-RoPE), CPU: BatchGraphEngine (several slots and one) on the toy tower of tests/server/test_batch_vision.py. An image
request is served, its prompt mark is checkpointed, the engine stops; a NEW engine on the same directory restores it (cached tokens > 0) and
continues EXACTLY like the reference full run (HF mrope ids, tower rows overlaid). The delta is never read from the file: the request computes it
(Executor.rope_delta, Chef FINAL); the file carries it as a diagnostic only, so a matching request logs no mismatch. Then a text request on the
same engine restores nothing image-shaped and runs with delta 0. Skipped until the served image path (the owner batch image path) is present."""
import pytest

torch = pytest.importorskip("torch")
bv = pytest.importorskip("tests.server.test_batch_vision")
from kyojin_core.engine import kv_disk as K  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.vision import mrope as M  # noqa: E402

if not hasattr(BatchGraphEngine, "_vision_on"):
    pytest.skip("the BatchGraphEngine image path is not on this branch yet", allow_module_level=True)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")


def pool(w, sessions):
    """test_batch_vision's pool, with each slot holding its spec as the served new_state does (state_iface then knows a KV slot: the RopeTiny
    attention replaces its k / v tensors, so a by-reference snapshot is exact)"""
    from kyojin_core.graph.sessions import SessionPool
    from tests.vision.test_mrope import rope_graph
    return SessionPool(rope_graph(), bv.CpuTiny(), w.get, lambda slot, spec: {"spec": dict(spec)}, max_ctx=256, max_sessions=sessions)


def engine(kind, w, root, logs):
    e = (BatchGraphEngine(pool(w, 3), ctx=256, slots=2, log=logs.append) if kind == "batch"
         else BatchGraphEngine(pool(w, 1), slots=1, ctx=256, log=logs.append))
    e.vision_ok = True                                                  # __main__: vision.wire loaded the tower
    e.disk = K.KvDisk(str(root), {"backend": "torch", "model": "rope-tiny"}, min_tokens=1, log=logs.append)
    return e


def serve(e, ids, n, **kw):
    e.start()
    try:
        h = e.submit(ids, max_new=n, sampling=bv.greedy(), **kw)
        toks = bv.collect(h)
        cached = h.session.cached if hasattr(h, "session") else None
        st = e.status()
    finally:
        e.stop()
    return toks, cached, st


@pytest.mark.parametrize("kind", ["batch", "graph"])
def test_image_prompt_saved_restored_in_a_new_engine_same_continuation(tmp_path, kind):
    v, w = bv.tower(tmp_path), bv.W()
    ids, spans, real = bv.image_request(v, tail=(3, 4, 5, 6, 8, 9, 3, 4, 5, 6, 8, 9))
    want = bv.reference(w, v, real, spans, 6)
    delta = M.rope_index(len(ids), spans, 2)[1]
    assert delta != 0
    root, logs = tmp_path / "kv", []
    cold, c0, s0 = serve(engine(kind, w, root, logs), ids, 6, vl=spans, real_ids=real)
    assert cold == want and not c0
    files = list(root.rglob("*" + K.SUFFIX))
    assert len(files) == 1, logs
    warm, c1, s1 = serve(engine(kind, w, root, logs), ids, 6, vl=spans, real_ids=real)     # a restart: new pool, new engine, same directory
    assert s1["kv_disk_hit"] == 1 and c1 and c1 > spans[-1].end - 1, (c1, logs)          # the restored prefix holds the image rows
    assert warm == want
    assert not [m for m in logs if "rope delta mismatch" in m], logs   # the file's diagnostic delta == the one the request computes
    text = [5, 9, 2, 6, 1, 8, 4, 4, 2]
    t, _, _ = serve(engine(kind, w, root, logs), text, 4)               # a text prompt sharing the image prompt's head: no image state, delta 0
    assert t == bv.reference(w, v, text, (), 4)
