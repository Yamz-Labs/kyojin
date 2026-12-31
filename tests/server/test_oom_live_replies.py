"""Out of device memory at each step of a pass while replies are being sent: every reply reaches its end, only a prompt with no token out may be
read again (real trunk bug: a 24 GiB card, 4 replies cut after ~140 tokens beside a long prompt whose ring could not be put back)."""
import threading

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server import batch_engine, batch_vram  # noqa: E402
from tests.server.test_batch_engine import BPool, body, serve, text  # noqa: E402,F401
from tests.server.test_graph_engine import call, ref_text  # noqa: E402

OOM = "CUDA out of memory. Tried to allocate 34.00 MiB"
LONG = "abcdefgh" * 12


def _ex(state):
    from types import SimpleNamespace
    return SimpleNamespace(state={"s": state}, vision=None)


def _ring(n):
    return {"kk": torch.zeros(1, 30), "vv": torch.zeros(1, 30), "n": n, "_ring": 30, "_ring_win": 20}


def test_a_pass_past_one_rings_slack_names_that_session_and_puts_the_others_back():
    decode, prompt = _ex(_ring(5)), _ex(_ring(5))
    calls, freed = [], []

    def run():
        calls.append(1)
        decode.state["s"]["n"] += 1
        prompt.state["s"]["n"] += 40
        raise RuntimeError(OOM)
    with pytest.raises(RuntimeError) as e:
        batch_vram.retry_on_oom(run, [(decode, 5, 1), (prompt, 5, 40)], lambda: freed.append(1))
    assert e.value.rewound and len(e.value.lost) == 1 and e.value.lost[0] is prompt and calls == [1] and freed == [1] and decode.state["s"]["n"] == 5


def test_a_state_written_in_place_is_copied_first_and_the_pass_runs_again():
    ex, seen = _ex({"spec": {"kind": "recurrent"}, "S": torch.arange(4.0), "hist": torch.zeros(2)}), []
    was = ex.state["s"]["S"].clone()

    def run():
        seen.append(ex.state["s"]["S"].clone())
        ex.state["s"]["S"] += 1                                        # in place, as a recurrent kernel does
        if len(seen) == 1:
            raise RuntimeError(OOM)
        return "ok"
    assert batch_vram.retry_on_oom(run, [(ex, 5, 1)], lambda: None) == "ok"
    assert torch.equal(seen[1], was) and torch.equal(ex.state["s"]["S"], was + 1)


def _ask(url, got, p, n):
    t = threading.Thread(target=lambda: got.__setitem__(p, text(call(url + "/v1/chat/completions", body(p, n))[1])))
    t.start()
    return t


def _beside_a_reply(eng, url, n_long=8):
    """a reply under way, then a long prompt joins it -> both texts"""
    import time
    got = {}
    first = _ask(url, got, "go", 60)
    time.sleep(0.15)
    late = _ask(url, got, LONG, n_long)
    first.join(30)
    late.join(30)
    assert got == {"go": ref_text("go\nA:", 60), LONG: ref_text(LONG + "\nA:", n_long)}
    assert not eng.stats.get("oom")


def _mixed(items):
    return any(len(ids) > 1 for _, ids, _ in items) and any(len(ids) == 1 for _, ids, _ in items)


def test_a_prompt_that_cannot_be_put_back_is_read_again_and_the_reply_goes_on(serve, monkeypatch):
    from kyojin_core.spec import state_iface
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    eng, url = serve(4, delay=0.01)
    real_rw, real_ring = state_iface.pass_rewinds, state_iface.ring_rewinds
    monkeypatch.setattr(state_iface, "pass_rewinds", lambda st, held, rows: rows == 1 and real_rw(st, held, rows))
    monkeypatch.setattr(state_iface, "ring_rewinds", lambda st, held, rows: rows == 1 and real_ring(st, held, rows))
    real, hit = BPool.step_mixed, []

    def step_mixed(pool, items):
        out = real(pool, items)
        if not hit and _mixed(items):
            hit.append(1)
            raise RuntimeError(OOM)
        return out
    monkeypatch.setattr(BPool, "step_mixed", step_mixed)
    _beside_a_reply(eng, url)
    assert hit and eng.stats["oom_preempt"] == 1


@pytest.mark.parametrize("where", ["forward", "pick", "first_token", "mark"])
def test_each_step_of_a_mixed_pass_may_run_out_of_memory(serve, monkeypatch, where):
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    eng, url = serve(4, delay=0.01)
    hit, armed = [], []
    real_step = BPool.step_mixed

    def die_once():
        if armed and not hit:
            hit.append(1)
            raise RuntimeError(OOM)

    def step_mixed(pool, items):
        out = real_step(pool, items)
        if _mixed(items):
            armed.append(1)                                            # what follows belongs to a mixed pass
            if where == "forward":
                die_once()
        return out
    monkeypatch.setattr(BPool, "step_mixed", step_mixed)
    if where == "pick":
        real_pick = batch_engine.pick_rows

        def pick_rows(*a):
            die_once()
            return real_pick(*a)
        monkeypatch.setattr(batch_engine, "pick_rows", pick_rows)
    elif where == "first_token":
        from kyojin_core.engine import tick
        real_argmax = tick.token_argmax

        def token_argmax(row):
            die_once()
            return real_argmax(row)
        monkeypatch.setattr(tick, "token_argmax", token_argmax)
    elif where == "mark":
        from kyojin_core.spec import state_iface
        real_mark = state_iface.mark_prefix

        def mark_prefix(*a, **k):
            die_once()
            return real_mark(*a, **k)
        monkeypatch.setattr(state_iface, "mark_prefix", mark_prefix)
    _beside_a_reply(eng, url)
    assert hit


@pytest.mark.parametrize("failures, ok", [(2, True), (99, False)])
def test_replies_alone_on_a_full_card_are_run_again_not_cut_and_never_forever(serve, monkeypatch, failures, ok):
    eng, url = serve(4, delay=0.01)
    real, hit = BPool.decode_batch, []

    def decode_batch(pool, nxt, *a):
        if len(nxt) > 1 and len(hit) < 2 * failures:                  # each step is tried twice before it goes up
            hit.append(1)
            raise RuntimeError(OOM)
        return real(pool, nxt, *a)
    monkeypatch.setattr(BPool, "decode_batch", decode_batch)
    got = {}
    for t in [_ask(url, got, p, 40) for p in ("go", "ab")]:
        t.join(30)
    if ok:
        assert got == {p: ref_text(p + "\nA:", 40) for p in ("go", "ab")} and eng.stats["oom_again"] == 2 and not eng.stats.get("oom")
    else:
        assert eng.stats["oom"] == 2 and eng.stats["oom_again"] == batch_engine.OOM_AGAIN
