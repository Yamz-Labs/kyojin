"""A prompt pass that runs out of device memory runs again after the engine gives up what it only keeps: no request fails (real trunk bug: 2 users
then 4 on one 8-slot server, the second wave's prompts died on a 24 GiB card whose memory the first wave's kept sessions and graphs still held)."""
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server import batch_vram  # noqa: E402
from tests.server.test_batch_engine import BPool, body, serve, text  # noqa: E402,F401
from tests.server.test_graph_engine import call, ref_text  # noqa: E402

OOM = "CUDA out of memory. Tried to allocate 208.00 MiB"


def _ex(n):
    return SimpleNamespace(state={"s": {"spec": {"kind": "kv"}, "k": torch.zeros(64), "n": n}}, vision=None)


def test_pass_runs_again_from_the_same_state():
    ex, calls, freed = _ex(5), [], []

    def run():
        calls.append(ex.state["s"]["n"])
        ex.state["s"]["n"] += 7
        if len(calls) == 1:
            raise RuntimeError(OOM)
        return "ok"
    assert batch_vram.retry_on_oom(run, [(ex, 5, 7)], lambda: freed.append(1)) == "ok"
    assert calls == [5, 5] and freed == [1] and ex.state["s"]["n"] == 12


def test_an_image_prompt_runs_again_from_the_same_cursor():
    ex, seen = _ex(5), []
    ex.vision = SimpleNamespace(at=5)

    def run():
        seen.append(ex.vision.at)
        ex.vision.at += 7
        if len(seen) == 1:
            raise RuntimeError(OOM)
        return "ok"
    assert batch_vram.retry_on_oom(run, [(ex, 5, 7)], lambda: None) == "ok"
    assert seen == [5, 5] and ex.vision.at == 12


@pytest.mark.parametrize("state, error, runs", [
    (object(), OOM, 1),                                           # a state nothing can copy: never run twice
    ({"conv": torch.zeros(4), "rec": torch.zeros(4)}, OOM, 2),    # recurrent: written in place, so copied first and run again
    ({"k": torch.zeros(64), "n": 5}, "boom", 1),                  # not a memory failure
    ({"k": torch.zeros(64), "n": 5}, OOM, 2),                     # still no room: the error goes up after one retry
    ({"kk": torch.zeros(1, 30), "vv": torch.zeros(1, 30), "n": 5, "_ring": 30, "_ring_win": 20}, OOM, 2),     # ring: 5 + 7 rows stay clear of the window
    ({"kk": torch.zeros(1, 30), "vv": torch.zeros(1, 30), "n": 5, "_ring": 24, "_ring_win": 20}, OOM, 1),     # ring: the pass would write over it
])
def test_pass_errors_that_go_up(state, error, runs):
    ex, calls = _ex(5), []
    ex.state["s"] = state

    def run():
        calls.append(1)
        raise RuntimeError(error)
    with pytest.raises(RuntimeError):
        batch_vram.retry_on_oom(run, [(ex, 5, 7)], lambda: None)
    assert len(calls) == runs


def test_waves_of_2_then_4_users_survive_an_oom_in_a_prompt_pass(serve, monkeypatch):
    """the OOM strikes mid-pass, after the sessions already wrote their rows: every answer still equals the solo one"""
    eng, url = serve(8, delay=0.002)
    real, armed, hit = BPool.step_mixed, [], []

    def step_mixed(pool, items):
        if armed and any(len(ids) > 1 for _, ids, _ in items):
            armed.pop()
            ex = pool.sess[items[0][0]]["ex"]
            run = ex.run

            def dies(*a, **k):                                        # the first session wrote its rows, then no memory
                ex.run = run
                run(*a, **k)
                hit.append(1)
                raise RuntimeError(OOM)
            ex.run = dies
        return real(pool, items)
    monkeypatch.setattr(BPool, "step_mixed", step_mixed)

    def wave(prompts, n=20):
        got = {}

        def one(p):
            got[p] = text(call(url + "/v1/chat/completions", body(p, n))[1])
        ts = [threading.Thread(target=one, args=(p,)) for p in prompts]
        [t.start() for t in ts]
        [t.join(30) for t in ts]
        assert got == {p: ref_text(p + "\nA:", n) for p in prompts}

    wave(["go", "ab"])
    armed.append(1)
    wave(["xyz", "hello", "again", "more"])
    assert hit and eng.stats["oom_retry"] == 1 and not eng.stats.get("oom")


def test_a_decode_step_out_of_memory_runs_again_from_the_same_positions(serve, monkeypatch):
    """a full card at a decode step (not only at a prompt pass): kept state goes, the rows are read again, every answer equals the solo one"""
    eng, url = serve(4, delay=0.002)
    real, hit = BPool.decode_batch, []

    def decode_batch(pool, nxt, *a):
        out = real(pool, nxt, *a)
        if len(nxt) > 1 and not hit:                                  # the step wrote its rows and moved its sessions, then no memory
            hit.append(1)
            raise RuntimeError(OOM)
        return out
    monkeypatch.setattr(BPool, "decode_batch", decode_batch)
    got = {}
    ts = [threading.Thread(target=lambda p=p: got.update({p: text(call(url + "/v1/chat/completions", body(p, 20))[1])})) for p in ("go", "ab", "xyz")]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert got == {p: ref_text(p + "\nA:", 20) for p in ("go", "ab", "xyz")}
    assert hit and eng.stats["oom_retry"] == 1 and not eng.stats.get("oom")


def test_a_mixed_pass_that_never_fits_is_read_in_small_slices(serve, monkeypatch):
    """the retry of a mixed pass out of memory too: nobody's request ends, the prompts go on in MIN_SLICE rows, every answer equals the solo one"""
    from kyojin_core.engine.tick import MIN_SLICE
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    eng, url = serve(4, delay=0.01)
    real, refused = BPool.step_mixed, []

    def step_mixed(pool, items):
        if sum(len(ids) for _, ids, _ in items if len(ids) > 1) > MIN_SLICE and any(len(ids) == 1 for _, ids, _ in items):
            refused.append(1)
            raise RuntimeError(OOM)
        return real(pool, items)
    monkeypatch.setattr(BPool, "step_mixed", step_mixed)
    got, long = {}, "abcdefgh" * 12

    def ask(p, n):
        got[p] = text(call(url + "/v1/chat/completions", body(p, n))[1])
    first = threading.Thread(target=ask, args=("go", 60))
    first.start()
    time.sleep(0.15)                                                  # the first request decodes before the long prompt joins
    late = threading.Thread(target=ask, args=(long, 8))
    late.start()
    first.join(30)
    late.join(30)
    assert got == {"go": ref_text("go\nA:", 60), long: ref_text(long + "\nA:", 8)}
    assert refused and eng.stats["mix_deferred"] >= 1 and not eng.stats.get("oom")


@pytest.mark.parametrize("failures, ok", [(1, True), (2, False)])
def test_admission_out_of_memory_runs_once_more(serve, monkeypatch, failures, ok):
    """a prefix fork copies KV rows: out of device memory there, the kept state goes and the request is admitted again, once"""
    from kyojin_core.backends.lane_store_torch import TorchLaneStore
    eng, url = serve(4)
    real, calls = TorchLaneStore.reuse, []

    def reuse(store, ln, s, pick):
        cached = real(store, ln, s, pick)                             # the session is open when the memory runs out
        calls.append(1)
        if len(calls) <= failures:
            raise RuntimeError(OOM)
        return cached
    monkeypatch.setattr(TorchLaneStore, "reuse", reuse)
    code, res = call(url + "/v1/chat/completions", body("abc", 12))[:2]
    assert len(calls) == 2
    if ok:
        assert text(res) == ref_text("abc\nA:", 12) and eng.stats["oom"] == 0 and eng.stats["oom_retry"] == 1
    else:
        assert code != 200 and eng.stats["oom"] == 1
    monkeypatch.setattr(TorchLaneStore, "reuse", real)
    assert text(call(url + "/v1/chat/completions", body("de", 12))[1]) == ref_text("de\nA:", 12)     # no slot leaked


def test_prompts_the_card_cannot_hold_together_wait_instead_of_failing(serve, monkeypatch):
    """out of memory whenever two long prompts are in flight, however small the pass: the newer one waits for the other to end; nobody fails"""
    eng, url = serve(4, delay=0.002)
    real = BPool.step_mixed

    def step_mixed(pool, items):
        if len(eng.act) > 1 and any(len(ids) > 1 for _, ids, _ in items):
            raise RuntimeError(OOM)
        return real(pool, items)
    monkeypatch.setattr(BPool, "step_mixed", step_mixed)
    prompts, got = ["abcdefgh" * 12, "hgfedcba" * 12], {}

    def ask(p):
        got[p] = text(call(url + "/v1/chat/completions", body(p, 8))[1])
    ts = [threading.Thread(target=ask, args=(p,)) for p in prompts]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert got == {p: ref_text(p + "\nA:", 8) for p in prompts}
    assert not eng.stats.get("oom")
